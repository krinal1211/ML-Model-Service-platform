# Architecture

This document describes the platform as implemented through M2: the synchronous inference path from M1 and the asynchronous job pipeline from M2.

## 1. Components

| Component | Runs as | Responsibility |
|---|---|---|
| FastAPI app (`app/main.py`) | `python -m uvicorn app.main:app` | HTTP API: health, synchronous prediction, job submission and status |
| Inference worker (`app/workers/`) | `python -m app.workers.inference_worker` | Consumes job messages, runs MobileNetV2, stores results |
| Redis 7 | Docker Compose | Job records (status, attempts, lease, result) with TTL |
| RabbitMQ 4 | Docker Compose | Durable job queue with publisher confirms and manual ACK |
| `data/images/` | Local folder | Uploaded job images shared by API and worker |

The API and worker are separate OS processes, so CPU-bound inference in the worker never blocks the API's event loop and several workers can run in parallel (bypassing Python's GIL).

## 2. Startup and model lifetime

Uvicorn loads `app.main:app`. FastAPI's lifespan handler calls `create_inference_service()` once: it constructs one `MobileNetV2Classifier` (pretrained weights from the Torchvision cache) and stores the `InferenceService` on `app.state.inference_service`. If that fails, startup fails clearly.

Lifespan then calls `create_job_service()`, which builds `JobService` from `LocalImageStorage`, `JobStore` (Redis) and `JobPublisher` (RabbitMQ). This performs **no network I/O**: Redis connects on first command and the publisher connects on first publish, reconnecting after failures. The API therefore starts, and `/health` and `/v1/predict` keep working, while Redis or RabbitMQ are down. At shutdown lifespan closes both connections.

Routes obtain both services through dependency injection (`get_inference_service`, `get_job_service`); a missing service yields HTTP 503.

## 3. Synchronous prediction (M1)

```text
Client sends multipart/form-data with field "file"
  -> POST /v1/predict (UploadFile)
  -> route checks declared image media type
  -> InferenceService reads upload bytes and calls the existing classifier
  -> existing ImagePreprocessor decodes, validates, converts to RGB, transforms
  -> existing MobileNetV2Classifier performs CPU inference
  -> route maps labels and scores into PredictionResponse
  -> FastAPI validates and serializes JSON
```

The sync route runs in FastAPI's thread pool. Unsupported media type → 415, undecodable content → 400, inference failure → 500 (cause logged server-side). The MIME check only rejects unsupported formats early; Pillow performs the real validation.

## 4. Asynchronous jobs (M2)

### 4.1 Submission: `POST /v1/jobs`

```text
route: media type (415) -> size ≤ MAX_UPLOAD_BYTES (413) -> non-empty (400)
JobService.submit:
  Pillow verify (400 if not an image)
  job_id = uuid4()
  1. LocalImageStorage.save  -> data/images/<job_id>.<ext>   (temp file + fsync + rename)
  2. JobStore.create         -> HSET job:<job_id> ... + EXPIRE, in one MULTI/EXEC
  3. JobPublisher.publish    -> persistent message, mandatory routing, wait for broker confirm
  -> 202 {job_id, status: QUEUED, status_url} + Location header
```

Redis is written **before** publishing so a fast worker never receives a message for a job without a record.

**Failure handling.** Data is deleted only when the message was definitely not queued:

| Failure point | Cleanup | Response |
|---|---|---|
| Image save | nothing else exists | 503 |
| Redis create | delete image | 503 |
| Publish definitely failed (broker unreachable before sending, Nack, unroutable return) | delete record and image | 503 |
| Publish outcome unknown (confirm timeout, connection lost after sending) | **keep everything**, retry publish once (duplicates are safe) | 202 if the retry is confirmed, else 503 with `job_id` so the client checks status instead of resubmitting |

### 4.2 RabbitMQ topology and message

- Exchange `ml.jobs` (direct, durable) → queue `ml.jobs.image_classification` (classic, durable), routing key `image_classification`. Declared idempotently by both API and worker.
- Classic rather than quorum queue: quorum queues target multi-node clusters and can hold large Raft logs in memory, too much for a 512 MiB container on an 8 GB laptop.
- Message body (`JobMessage`, JSON, `delivery_mode=PERSISTENT`, `message_id=job_id`):

```json
{"schema_version": 1, "job_id": "<uuid>", "image_ref": "<uuid>.jpg",
 "content_type": "image/jpeg", "submitted_at": "2026-12-22T06:43:22.826563Z"}
```

Image bytes never travel through the broker. `JobMessage` forbids extra fields and requires `image_ref == "<job_id>.<ext>"` for a supported media type; `LocalImageStorage` additionally accepts only references of that exact form, so a message cannot point outside `data/images/`.

### 4.3 Redis job record

Key `job:<job_id>`, one hash:

| Field | Meaning |
|---|---|
| `job_id`, `image_ref`, `content_type`, `created_at` | Written at submission |
| `status` | QUEUED, PROCESSING, COMPLETED or FAILED |
| `attempts` | Number of claims so far (0 at submission) |
| `lease_token`, `lease_expires_at` | Present only while PROCESSING |
| `result` | JSON predictions, only when COMPLETED |
| `error` | Public error message, only when FAILED |
| `last_error` | Exception type of the last temporary failure (internal) |
| `updated_at` | Time of the last state change |

Every write sets the TTL (`JOB_TTL_SECONDS`, default 3600) in the same atomic step, and worker transitions never recreate an expired key. This matters because Redis runs with `maxmemory 128mb` and `noeviction`: a key without a TTL would never disappear.

### 4.4 Worker and ACK rules

The worker loads `InferenceService(MobileNetV2Classifier())` once (the same classes as the API), connects with `prefetch=1`, and passes each message body to `JobProcessor`, which returns ACK, REQUEUE (NACK after a delay) or REJECT.

Atomic state changes are Lua scripts in `JobStore`; Redis executes each as one uninterruptible step, and lease times use the Redis server clock (`TIME`), so workers never disagree about expiry.

**Claim** (`JobStore.claim`):

| Record state | Outcome | Worker action |
|---|---|---|
| missing (expired) | MISSING | delete image, ACK |
| COMPLETED / FAILED | FINISHED (duplicate) | delete image, ACK |
| PROCESSING, lease valid | BUSY | wait 5 s, requeue (never drop: the holder may have crashed) |
| `attempts ≥ 3` | EXHAUSTED; script marks FAILED | delete image, ACK |
| otherwise | CLAIMED: `attempts+1`, PROCESSING, 120 s lease, unique token | process |

**After processing** (complete / fail / release only succeed for the current lease holder):

| Result | Persisted first | Then |
|---|---|---|
| Success | COMPLETED + predictions | delete image, ACK |
| Image missing or undecodable | FAILED (permanent) | delete image, ACK |
| Other error, attempts 1–2 | back to QUEUED, `last_error` | wait 2 s × attempt, requeue |
| Other error, attempt 3 | FAILED ("maximum number of attempts") | delete image, ACK |
| Lease taken over by another delivery | nothing | ACK, keep image for the new owner |
| Redis error while persisting | nothing | wait 5 s, requeue (**never ACK**) |
| Malformed message | nothing | REJECT without requeue |
| Unexpected exception | nothing | wait, requeue (never ACK) |

An ACK is sent only after the final state is stored in Redis, or when Redis shows another delivery is responsible. If a worker dies before ACK, RabbitMQ returns the message to the queue; because the attempt was counted at claim time, a job that crashes workers repeatedly stops after three attempts.

### 4.5 Status: `GET /v1/jobs/{job_id}`

FastAPI parses `job_id` as a UUID (422 otherwise). `JobService.get_status` reads the hash with one atomic `HGETALL` and `build_status_response` maps it to `JobStatusResponse`: predictions only for COMPLETED, error only for FAILED, internal fields never exposed. Missing/expired → 404, Redis unavailable → 503, corrupt record → 500 with a generic detail.

## 5. Module responsibilities

- `app/main.py`: creates the app; lifespan owns the inference and job services.
- `app/api/routes/health.py`, `prediction.py`: unchanged M0/M1 endpoints.
- `app/api/routes/jobs.py`: job submission and status routes; HTTP error mapping.
- `app/core/config.py`: settings from environment and `.env`; passwords excluded from `repr`.
- `app/core/media_types.py`: supported media types and `<job_id>.<ext>` reference rule (standard library only).
- `app/schemas/job.py`: `JobStatus`, `JobSubmissionResponse`, `JobStatusResponse`, `JobMessage`.
- `app/services/image_storage.py`: atomic save, read, idempotent delete, safe references.
- `app/services/job_store.py`: Redis records, TTL and Lua transitions.
- `app/services/job_queue.py`: topology declaration and confirmed publishing with definite/uncertain failure classification.
- `app/services/job_service.py`: submission orchestration with safe cleanup; status lookup.
- `app/workers/job_processor.py`: per-message decisions (no RabbitMQ code, fully unit-tested).
- `app/workers/inference_worker.py`: consumer loop, prefetch, reconnects, entry point.
- `app/models/`, `app/services/image_preprocessing.py`, `app/services/inference_service.py`: M1 inference code, reused unchanged by the worker.

## 6. Infrastructure (`docker-compose.yml`)

- `redis:7-alpine`: password from `.env`, append-only persistence, `maxmemory 128mb`, `noeviction`, container limit 256 MiB, health check `redis-cli ping` (authenticated via `REDISCLI_AUTH`).
- `rabbitmq:4-management`: credentials from `.env`, fixed hostname so the data directory survives container recreation, container limit 512 MiB, absolute memory alarm 256 MiB (`rabbitmq.conf`, because RabbitMQ cannot reliably detect container limits), health check `rabbitmq-diagnostics check_port_connectivity`.
- All ports bound to `127.0.0.1`; data in named volumes.

## 7. Relation to the reference PDF

- The PDF's API Gateway, Message Queue, Fault Tolerance (ACK after persistence, redelivery) and Result Manager (Redis with TTL) modules are implemented in a single-node form.
- Endpoint names follow the project plan (`POST /v1/jobs`, `GET /v1/jobs/{job_id}`) rather than the PDF's `POST /v1/predict` + `GET /v1/result/{job_id}`, so the synchronous M1 endpoint stays unchanged.
- Images are passed by reference through shared storage instead of inside the message.
- States are QUEUED/PROCESSING/COMPLETED/FAILED (the PDF also mentions PENDING/RUNNING).
- Not yet implemented: rate limiter, job scheduler, gRPC, dynamic batching, worker registry and heartbeats, dead-letter queue and delayed retries, Prometheus metrics, autoscaling.

## 8. Known limitations

1. Recovery from a crashed worker waits for its 120 s lease to expire (measured ≈ 2 minutes in M2.5).
2. At-least-once processing: inference may run more than once after crashes or lease takeover; results are identical.
3. Retry and busy delays are implemented as sleeps inside the worker, which takes no other job meanwhile.
4. Redis outages do not consume attempts; messages cycle every 5 s until Redis returns.
5. Rare race: if a slow worker's lease expires and a duplicate delivery finds attempts exhausted, the job ends FAILED even though a result was computed.
6. Malformed messages are dropped (no dead-letter queue yet).
7. A job can remain QUEUED until its TTL if the API crashes between Redis and publish, or the publish outcome stays unknown; images can be orphaned after some crash sequences. No reconciliation or cleanup task exists yet.
8. A queue backlog longer than the TTL drops jobs (expired record → message discarded → 404).
9. Shared storage is a local folder, so API and workers must run on the same machine (a shared Docker volume is planned when they are containerized).
10. `/health` reports process liveness only, not Redis/RabbitMQ readiness.
