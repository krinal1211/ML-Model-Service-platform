# Architecture

This document describes the platform as implemented through M3.4: the synchronous inference path from M1, the asynchronous job pipeline from M2, dead-lettering of failed messages from M3.1, delayed retries through RabbitMQ delay queues from M3.2, lease renewal (heartbeats) for running jobs from M3.3, and recovery of stuck jobs by a separate maintenance process from M3.4. It also covers the gRPC contract added in M4.0 (section 9) and batch inference added in M4.1 (section 10), the dynamic batcher added in M4.2 (section 11), the gRPC inference worker server added in M4.3 (section 12), which uses the batcher, and the worker registry, WorkerManager process and worker heartbeats added in M4.4 (section 13). M4.5 (section 14) adds the remote inference path: `JobProcessor` can run a job on a registered gRPC inference worker through `RemoteClassifier`, which reserves the least-loaded worker before the job is claimed, and the separate, torch-free scheduler process (`python -m app.workers.scheduler`, M4.5e, section 14.9) runs that path for queued jobs. The local RabbitMQ worker (`python -m app.workers.inference_worker`) still runs inference itself; a deployment runs either it or the scheduler against a job queue. Each process can run from the local `.venv` or, from M4 containerization, as a Docker Compose service built from the root `Dockerfile` (the local RabbitMQ worker is not containerized; section 6). M4 monitoring adds Prometheus metrics to the gRPC inference workers and the scheduler (`app/core/metrics.py`), an optional Prometheus container (Compose profile `monitoring`) and an optional second inference worker (profile `multi-worker`); see sections 6 and 7 and [DOCKER.md](DOCKER.md).

## 1. Components

| Component | Runs as | Responsibility |
|---|---|---|
| FastAPI app (`app/main.py`) | `python -m uvicorn app.main:app --no-proxy-headers`, or Compose service `api` (`ml` image) | HTTP API: health, synchronous prediction, job submission and status. Loads its own MobileNetV2 for `POST /v1/predict`. Rate-limits both POST routes with a Redis token bucket (M3R, section 15) |
| Local inference worker (`app/workers/inference_worker.py`) | `python -m app.workers.inference_worker` (not containerized) | Option 1: consumes job messages, runs MobileNetV2 itself, stores results |
| Scheduler (M4.5e, `app/workers/scheduler.py`) | `python -m app.workers.scheduler`, or Compose service `scheduler` (`core` image) | Option 2: consumes job messages, reserves a registered worker, calls it over gRPC, stores results. Loads no torch (section 14.9) |
| gRPC inference worker (M4.3) | `python -m app.workers.inference_server`, or Compose service `inference-worker` (`ml` image) | Loads MobileNetV2 and serves `Predict`/`Health` over gRPC with dynamic batching; sends heartbeats to the WorkerManager (section 12) |
| Second gRPC inference worker (M4 monitoring) | Compose service `inference-worker-2` (`ml` image, profile `multi-worker`, only together with `app`) | Same as `inference-worker`, with its own advertised address `inference-worker-2:50051`, so it registers as a separate worker |
| WorkerManager (M4.4) | `python -m app.workers.worker_manager`, or Compose service `worker-manager` (`core` image) | Receives worker heartbeats over gRPC and stores them in the Redis worker registry (section 13) |
| Maintenance (M3.4) | `python -m app.workers.maintenance`, or Compose service `maintenance` (`core` image) | Optional recovery sweep that republishes stuck jobs (4.10) |
| Redis 7 | Compose service `redis` (`redis:7-alpine`) | Job records (status, attempts, lease, result) with TTL; worker registry (M4.4) |
| RabbitMQ 4 | Compose service `rabbitmq` (`rabbitmq:4-management`) | Durable job queue with publisher confirms and manual ACK; dead-letter queue for failed messages; delay queues for retries |
| Prometheus 3.13.7 (M4 monitoring) | Compose service `prometheus` (`prom/prometheus:v3.13.7`, pinned by digest, profile `monitoring`) | Scrapes the inference workers' and the scheduler replicas' metrics and RabbitMQ's queue metrics every 5 s; UI on `127.0.0.1:9090`; data in the volume `prometheus-data` (2 days or 256 MB) |
| Job images | Local folder `data/images/`, or named volume `image-data` at `/data/images` in containers | Uploaded job images, shared by the API and the process that consumes jobs (local worker or scheduler); gRPC inference workers receive the bytes and never read it |

`docker-compose.yml` defines nine services. Redis and RabbitMQ start with a plain `docker compose up -d`. The five application services sit under the Compose profile `app` (`docker compose --profile app up -d`), `inference-worker-2` under `multi-worker` (only together with `app`) and `prometheus` under `monitoring`; `--scale scheduler=2` runs two scheduler replicas on the same queue. The application services use the two images built from the root `Dockerfile` (section 6). The application processes can therefore run either from the local `.venv` or in containers, but not both against the same queue. Operating instructions are in [DOCKER.md](DOCKER.md).

The API and the job-consuming process are separate OS processes, so CPU-bound inference never blocks the API's event loop and several processes can run in parallel (bypassing Python's GIL).

**Option 1 or option 2, not both.** The local worker and the scheduler consume the same job queue with the same `JobProcessor` rules; they differ only in where inference runs (`LocalClassifier` in the consuming process, or `RemoteClassifier` on a gRPC worker). Running both against one queue would split its jobs between the two paths, so a deployment runs one of them.

## 2. Startup and model lifetime

Uvicorn loads `app.main:app`. FastAPI's lifespan handler calls `create_inference_service()` once: it constructs one `MobileNetV2Classifier` (pretrained weights from the Torchvision cache) and stores the `InferenceService` on `app.state.inference_service`. If that fails, startup fails clearly.

Lifespan then calls `create_job_service()`, which builds `JobService` from `LocalImageStorage`, `JobStore` (Redis) and `JobPublisher` (RabbitMQ). This performs **no network I/O**: Redis connects on first command and the publisher connects on first publish, reconnecting after failures. The API therefore starts, and `/health` keeps working, while Redis or RabbitMQ are down. `/v1/predict` needs no RabbitMQ, but while the rate limiter is on (the default) it answers 503 when Redis is unavailable, because the limiter fails closed (section 15.3); with `RATE_LIMIT_ENABLED=false` it does not use Redis. At shutdown lifespan closes both connections.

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

- Exchange `ml.jobs` (direct, durable) → queue `ml.jobs.image_classification` (classic, durable), routing key `image_classification`. Declared idempotently by both API and worker, together with the dead-letter path (4.6) and the delay queues (4.7).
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
| `lease_token`, `lease_expires_at` | Present only while PROCESSING: the owning worker's token and the lease expiry (Redis clock), extended by heartbeats (4.8) |
| `result` | JSON predictions, only when COMPLETED |
| `error` | Public error message, only when FAILED |
| `last_error` | Exception type of the last temporary failure (internal) |
| `updated_at` | Time of the last state change |
| `recovered_at`, `recovery_count` | Internal (M3.4, never returned by the API): Redis-clock time of the last recovery mark and how many times the job was marked (4.9) |

Every write sets the TTL (`JOB_TTL_SECONDS`, default 3600) in the same atomic step, and worker transitions never recreate an expired key. This matters because Redis runs with `maxmemory 128mb` and `noeviction`: a key without a TTL would never disappear.

**Redis client: one attempt per call.** `create_redis_client` (shared by the API, the RabbitMQ worker, the maintenance process and the WorkerManager) disables redis-py's client-side retries (`retry=Retry(NoBackoff(), 0)`). redis-py 8 would otherwise retry a failed connection or command 10 times with backoff, which took about 27 s to fail on Windows when Redis was down; now a call fails within about `REDIS_TIMEOUT_SECONDS`. It also prevents a Lua write whose reply timed out from being sent again and possibly applied twice. Every caller already retries at a higher level (worker requeue delay, lease heartbeat and sweep intervals, heartbeat interval, API 503). (Committed separately as `4f32dca`.)

### 4.4 Worker and ACK rules

The worker loads `InferenceService(MobileNetV2Classifier())` once (the same classes as the API), connects with `prefetch=1`, and passes each message body to `JobProcessor`, which returns one of four decisions. (Since M4.5e the consumer loop lives in `app/workers/job_consumer.py`, and the scheduler runs the same loop and rules with a remote classifier instead of the local model; section 14.)

- **ACK**: done, remove the message.
- **DELAY** (M3.2): publish a confirmed copy into a delay queue, then ACK the original (4.7).
- **REQUEUE**: wait, then NACK with requeue. Used only when Redis is unavailable or the state is unknown.
- **REJECT**: no requeue, so RabbitMQ moves the message to the dead-letter queue (4.6).

Atomic state changes are Lua scripts in `JobStore`; Redis executes each as one uninterruptible step, and lease times use the Redis server clock (`TIME`), so workers never disagree about expiry. While a claimed job runs, a heartbeat renews its lease (4.8).

**Claim** (`JobStore.claim`):

| Record state | Outcome | Worker action |
|---|---|---|
| missing (expired) | MISSING | delete image, ACK |
| COMPLETED / FAILED | FINISHED (duplicate) | delete image, ACK |
| PROCESSING, lease valid | BUSY | DELAY 5 s; Redis untouched, no attempt counted (never drop: the holder may have crashed) |
| `attempts ≥ 3` | EXHAUSTED; script marks FAILED | delete image, REJECT → DLQ |
| otherwise | CLAIMED: `attempts+1`, PROCESSING, 30 s lease, unique token | process (lease renewed every 10 s, 4.8) |

**After processing** (complete / fail / release only succeed for the current lease holder):

| Result | Persisted first | Then |
|---|---|---|
| Success | COMPLETED + predictions | delete image, ACK |
| Image missing or undecodable | FAILED (permanent) | delete image, REJECT → DLQ |
| Other error, attempt 1 | back to QUEUED, `last_error`, lease cleared | DELAY 5 s |
| Other error, attempt 2 | back to QUEUED, `last_error`, lease cleared | DELAY 15 s |
| Other error, attempt 3 | FAILED ("maximum number of attempts") | delete image, REJECT → DLQ |
| Lease taken over by another delivery | nothing | ACK, keep image for the new owner |
| FAILED/COMPLETED already stored by another delivery | nothing | delete image, ACK (never dead-lettered twice) |
| Redis error while persisting | nothing | wait 5 s, requeue (**never ACK**) |
| Malformed message | nothing | REJECT without requeue → DLQ |
| Unexpected exception | nothing | wait, requeue (never ACK) |

An ACK or REJECT is sent only after the final state is stored in Redis, or when Redis shows another delivery is responsible. If a worker dies before ACK, RabbitMQ returns the message to the queue; because the attempt was counted at claim time, a job that crashes workers repeatedly stops after three attempts.

### 4.6 Dead-lettering (M3.1)

A **dead-letter exchange (DLX)** is an ordinary exchange that RabbitMQ uses as the destination for messages a consumer gives up on. The **dead-letter queue (DLQ)** bound to it keeps those messages for inspection instead of dropping them or retrying them forever.

```text
API --publish (image_classification)--> ml.jobs --> ml.jobs.image_classification
                                                    (x-dead-letter-exchange = ml.jobs.dlx,
                                                     x-dead-letter-routing-key = image_classification.dead)
worker:
  COMPLETED stored          -> ACK      (message removed)
  duplicate / expired       -> ACK      (Redis shows nothing left to do)
  temporary error, attempt 1-2 -> QUEUED stored, delayed copy + ACK (4.7)
  BUSY (another lease holder) -> delayed copy + ACK (4.7)
  Redis error while saving  -> NACK requeue (never ACK or REJECT)
  FAILED stored             -> REJECT requeue=False --+
  malformed body            -> REJECT requeue=False --+
                                                       v
                           ml.jobs.dlx (direct, durable)
                              --image_classification.dead--> ml.jobs.dead
                                 (classic, durable, x-max-length 10000, x-overflow drop-head)
```

- **Order of operations.** For a permanent failure the worker first stores FAILED in Redis (Lua script, lease-holder only) and only then rejects. If Redis cannot be updated, the message is requeued instead, so a failure is never dead-lettered without its state being saved.
- **What is dead-lettered:** malformed messages; jobs FAILED because the image is missing or undecodable; jobs FAILED after the third attempt (temporary errors or repeated worker crashes, detected at claim time as EXHAUSTED). Temporary errors on attempts 1–2 are never dead-lettered.
- **What is not:** completed jobs, duplicate deliveries of finished jobs (each failed job reaches the DLQ at most once), deliveries whose record expired, and deliveries whose lease was taken over.
- **Inspection.** RabbitMQ adds an `x-death` header (source queue, reason `rejected`, time, count). The body is the original `JobMessage`, so `job_id` links a dead letter to its Redis record (while it exists) and the worker log. Dead letters can be viewed in the management UI (`http://127.0.0.1:15672`, queue `ml.jobs.dead`, "Get messages"). Nothing consumes the DLQ automatically; replay is a manual decision.
- **Bounded size.** `x-max-length=10000` with `drop-head` discards the oldest dead letters first, so the DLQ can never grow until it triggers RabbitMQ's 256 MiB memory alarm.
- **Declaration order.** `declare_job_topology` declares the DLX, the DLQ and its binding before the main queue, so a rejected message always has a destination.
- **Names** are configurable: `JOB_DEAD_LETTER_EXCHANGE`, `JOB_DEAD_LETTER_QUEUE`, `JOB_DEAD_LETTER_ROUTING_KEY`, `JOB_DEAD_LETTER_MAX_LENGTH`.

**Migrating a queue created by M2.** RabbitMQ cannot change a queue's arguments after creation; declaring the M2 queue with the new dead-letter arguments fails with `PRECONDITION_FAILED`. The application never deletes or recreates queues itself. Instead:

- `declare_job_topology` raises `JobTopologyMismatchError`, whose message names the queue and the migration command.
- The API logs that message at ERROR level and answers `POST /v1/jobs` with 503 (nothing was queued, so cleanup is safe). `/health`, `/v1/predict` and `GET /v1/jobs/{id}` keep working.
- The worker logs the same message and retries every 5 s, so it recovers without a restart once the queue is migrated.

One-time migration (stop the API and all workers first; `--if-empty` makes RabbitMQ refuse if any message is still in the queue):

```powershell
wsl.exe -e sh -c 'docker exec ml-serving-rabbitmq rabbitmqctl list_queues name messages_ready messages_unacknowledged'
wsl.exe -e sh -c 'docker exec ml-serving-rabbitmq rabbitmqctl delete_queue ml.jobs.image_classification --if-empty'
```

Then start the API and worker again; the first one to connect recreates the queue with the dead-letter arguments.

### 4.7 Delayed retries (M3.2)

Before M3.2 the worker waited by sleeping, then NACKed the message back to the main queue, and with `prefetch=1` it could do nothing else meanwhile. Now the wait happens inside RabbitMQ. A **delay queue** is a queue with no consumers and a fixed message TTL (`x-message-ttl`). When a message's TTL expires, the queue dead-letters it back to the main exchange, which puts it on the main job queue again. No RabbitMQ plugin is needed.

```text
worker: temporary error on attempt 1 or 2, or BUSY
  1. Redis: PROCESSING -> QUEUED   (temporary error only; BUSY leaves Redis untouched)
  2. publish fresh copy  --default exchange, key = queue name, mandatory, confirm-->
         ml.jobs.delay.5000ms   (x-message-ttl 5000)
         ml.jobs.delay.15000ms  (x-message-ttl 15000)
         both: classic, durable, no consumers,
               x-dead-letter-exchange = ml.jobs, x-dead-letter-routing-key = image_classification
  3. broker confirm received -> ACK the original
  ... TTL expires -> RabbitMQ moves the copy to ml.jobs -> ml.jobs.image_classification -> claim again
```

| Situation | Redis | Delay queue |
|---|---|---|
| Temporary error, attempt 1 | QUEUED (`release_for_retry`), attempts = 1 | `ml.jobs.delay.5000ms` |
| Temporary error, attempt 2 | QUEUED, attempts = 2 | `ml.jobs.delay.15000ms` |
| Temporary error, attempt 3 | FAILED stored | none: REJECT → DLQ (4.6) |
| BUSY (another worker's lease is valid) | **unchanged**: no attempt, lease kept | `ml.jobs.delay.5000ms` |
| Redis unavailable | unknown | none: sleep 5 s, NACK requeue |

- **Order of operations.** Redis is set to QUEUED first, then the copy is published and confirmed, and only then is the original ACKed. The original is never ACKed before a confirmed copy exists, so a worker crash cannot lose a job. A crash after QUEUED and before the confirm only means the original is redelivered at once and retried without the backoff.
- **BUSY never writes to Redis.** Setting QUEUED would let the copy start a second inference while the real lease holder is still running.
- **Publishing.** The worker publishes copies on a **separate channel** with `publisher_confirms=True` and `on_return_raises=True`. That way a copy that cannot be routed (for example, a delay queue that is missing) raises an error instead of looking successful. The copy goes through RabbitMQ's **default exchange**, which routes by queue name, so delay queues need no bindings. ACKs stay on the consuming channel.
- **Fresh copies.** A copy has the same body and `message_id`, is persistent and has content type JSON. It has **no headers**, so the `x-death` header of an earlier round is never copied. Each returning copy therefore carries one fresh `x-death` entry (reason `expired`).
- **Fallback.** If the copy is rejected, unroutable, unconfirmed (timeout or connection loss) or fails unexpectedly, the original is **never ACKed**. The worker falls back to the M2 behaviour: it sleeps for the intended delay (5 s or 15 s), then NACKs with requeue. Redis is already QUEUED, so the requeued message is claimed normally.
- **No head-of-line blocking.** Each delay queue has a single fixed TTL, so its oldest message is always the next to expire. Per-message TTLs in one shared queue would block, because classic queues expire messages only from the head.
- **Declaration.** `declare_job_topology` declares the delay queues last, after the main exchange they expire into. A delay's queue name contains the delay, so changing a delay creates a new queue instead of a `PRECONDITION_FAILED` conflict. The old, empty queue has to be removed by hand. No migration of the main queue or DLQ is needed; their arguments are unchanged from M3.1.
- **Settings:** `JOB_RETRY_DELAYS_MS` (default `5000,15000`; attempt 1 uses the first delay, attempt 2 the second, and later attempts reuse the last), `JOB_BUSY_DELAY_MS` (default `5000`) and `JOB_DELAY_QUEUE_PREFIX` (default `ml.jobs.delay`). One queue is declared per distinct delay.

### 4.8 Leases and heartbeats (M3.3)

**Lease and ownership token.** When a worker claims a job, the claim script stores a random `lease_token` (unique per attempt) and `lease_expires_at` (Redis `TIME` + `JOB_LEASE_SECONDS`, default **30 s**). The token is the proof of ownership. `complete`, `fail`, `release_for_retry` and `renew_lease` all run the same guard first: the job must exist, must not be COMPLETED or FAILED, must be PROCESSING, and must carry the caller's token. Otherwise they write nothing and return MISSING, ALREADY_FINISHED or LEASE_LOST. The expiry only matters to *other* deliveries: a claim on a PROCESSING job whose lease is still valid gets BUSY, and a claim after expiry takes the job over with a new token. From then on the old worker cannot write anything.

**Why renewal is needed.** Without renewal there is a trade-off. A short lease recovers quickly from a crashed worker, but a slow inference could outlive it, and a duplicate delivery would then take the job over and run inference a second time. A long lease (120 s before M3.3) avoided that but made crash recovery slow. With a heartbeat, a running worker keeps renewing its lease, so the lease can be short (fast crash recovery) without risking takeover of a live job.

```text
claim (CLAIMED, lease = now + 30 s)
  async with LeaseHeartbeat:                 every 10 s: renew_lease -> lease = Redis TIME + 30 s
      read image + run inference (worker threads; the event loop stays free)
  heartbeat fully stopped here
complete / fail / release_for_retry          (never overlaps a renewal)
```

- **Atomic renewal.** `_RENEW_SCRIPT` reuses the transition guard and then sets *only* `lease_expires_at` to Redis `TIME` + 30 s. Status, attempts, `updated_at` and the key's TTL are not changed. A finished, QUEUED or missing job is never revived or recreated. If the lease had already expired but no other worker had claimed the job (the token still matches), the renewal is accepted and logged as a "late" WARNING.
- **Timing.** The heartbeat renews every `JOB_LEASE_RENEW_INTERVAL_SECONDS` (default **10 s**), so two renewals can be missed before the 30 s lease expires. The worker checks the settings at startup, before the model loads: the interval and lease must be positive, `2 × interval < lease`, and `JOB_MAX_PROCESSING_SECONDS > lease`. Otherwise it exits with a clear `ValueError`.
- **Start and stop.** The heartbeat starts only after a successful claim (never for BUSY, finished, exhausted, missing or malformed deliveries). It covers only image reading and inference, and it is **fully stopped before** `complete`, `fail` or `release_for_retry` runs. Stopping sets an `asyncio.Event` and then waits for the heartbeat task. A renewal that is already running is allowed to finish, because cancelling a Redis call in the middle could leave its connection in an unknown state.
- **Redis unavailable.** A failed renewal is logged as a WARNING and retried at the next interval. Inference continues. If the outage lasts longer than the remaining lease, another delivery may take the job over. The old worker's final write is then refused (LEASE_LOST) and its message is just ACKed.
- **Ownership lost** (LEASE_LOST, ALREADY_FINISHED or MISSING). Renewal stops for good, with a WARNING. Inference is not interrupted, but its result is refused by the guard, so it can never overwrite the new owner's state. The image is kept for the new owner.
- **Processing cap.** After `JOB_MAX_PROCESSING_SECONDS` (default **300 s**) the heartbeat stops renewing and logs an ERROR, and the lease expires within 30 s. **This alone does not guarantee that another worker receives the job.** The job becomes *claimable*, but its only RabbitMQ message is still held, unacknowledged, by the stuck worker (prefetch=1). RabbitMQ redelivers it only when that worker's code returns (its late write is then refused if someone else took over), when the worker process dies, or when RabbitMQ closes the worker's channel after its `consumer_timeout`. On this setup that timeout is the RabbitMQ default of **30 minutes** (verified read-only on the running broker; it is not set in `rabbitmq.conf`). Python cannot forcibly terminate the running inference thread, so the stuck worker itself stays busy. The M3.4 maintenance process provides an earlier recovery path when another worker is available: it republishes a job whose lease has been expired for 60 s (4.10), so the job is taken over about 60–120 s after the lease expired.
- **Worker crash.** The heartbeat dies with the process, and RabbitMQ requeues the unacknowledged message. The redelivery is delayed as BUSY (5 s cycles) until the lease expires, then claimed as the next attempt. Recovery takes about 30–35 s, instead of about 2 minutes with the old 120 s lease.
- **Cancellation and shutdown.** Cancelling the worker during inference stops the heartbeat, writes nothing to Redis and sends no ACK or NACK, so RabbitMQ redelivers the message and the lease expires normally. **Python cannot forcibly terminate a thread that is already running**, so the inference thread itself keeps running until it finishes. On shutdown, `asyncio.run` waits for it before the process exits. Normal inference takes well under a second, but a truly hung thread needs the process to be killed. That is safe: the job is recovered as above.

### 4.9 Recovery marking (M3.4)

Some failures leave a job whose Redis record says QUEUED or PROCESSING while **no RabbitMQ message for it exists anymore**: the API dying between creating the record and the confirmed publish, two uncertain publishes that both failed, a delayed copy lost by the broker (limitation 3a), or the processing-cap case above where the only message is held by a stuck worker. Without recovery such jobs wait for their TTL. M3.4 adds a recovery sweep that republishes them (duplicates are harmless, because the atomic claim resolves them), run by a separate maintenance process (4.10). Below is its Redis-side safety step.

`JobStore.mark_for_recovery` runs one new Lua script (`_MARK_RECOVERY_SCRIPT`; the existing scripts are unchanged). The caller says which state it saw and passes what it read:

| Kind | `observed` | Marks only if (all checked atomically, times from Redis `TIME`) |
|---|---|---|
| QUEUED | the `updated_at` it read | still QUEUED, `updated_at` byte-identical, and written at least `threshold_seconds` ago |
| PROCESSING | the `lease_token` it read | still PROCESSING under that token, and the lease expired at least `threshold_seconds` (grace) ago |

For both kinds the job must not have been marked within `remark_interval_seconds`: marking does not change `updated_at` or the lease, so without this the same job would be marked on every sweep. A successful mark sets `recovered_at` (Redis time) and increments `recovery_count`, and extends the TTL to at least the configured TTL with `EXPIRE ... GT` (never shortening it, and leaving a key without TTL alone). It never changes status, attempts, the lease fields or `updated_at`, and never recreates a missing record. Every other case returns a reason: MISSING, FINISHED, STATE_CHANGED, NOT_STALE, LEASE_ACTIVE, RECENTLY_RECOVERED or INVALID_RECORD (an unreadable timestamp, for example one without a UTC offset).

Because the check and the write are one Lua script, a worker's claim or transition can never slip in between, and several sweeps can run at once without a lock: only one mark succeeds. `updated_at` is written with the API/worker clock and compared with the Redis clock; on one machine the difference is far below the thresholds, across hosts it would need synchronised clocks.

### 4.10 Recovery sweep and maintenance process (M3.4)

`python -m app.workers.maintenance` is a separate process, like the worker, but it loads no model, torch or FastAPI: only the Redis client, a `JobStore` and the same `JobPublisher` the API uses (`create_redis_client`, `create_job_publisher`; publisher confirms, mandatory, persistent). Neither connects until first used, so it starts while a service is down.

```
startup: sweep ─▶ wait JOB_RECOVERY_INTERVAL_SECONDS ─▶ sweep ─▶ wait ─▶ …   (until SIGINT/SIGTERM)

one sweep (JobRecoverySweep):
  SCAN job:* COUNT 100, page by page until cursor 0
    for each job ID:  HMGET status, updated_at, lease_token, image_ref, content_type, created_at
      gone → skip · COMPLETED/FAILED → skip
      QUEUED      → mark_for_recovery(QUEUED, observed=updated_at, 300 s)
      PROCESSING  → mark_for_recovery(PROCESSING, observed=lease_token, grace 60 s)
      (message rebuilt from the record *before* marking; invalid record → never marked)
      MARKED → publish the original message again (confirmed) → worker claims it normally
      refused (NOT_STALE, LEASE_ACTIVE, STATE_CHANGED, RECENTLY_RECOVERED, …) → skip
  stop after 100 successful marks; next sweep continues
```

- **The Lua mark is the only judge.** The sweep does no staleness check of its own, so it cannot disagree with Redis or race a worker; every decision uses Redis `TIME` inside one atomic script (4.9).
- **What it changes.** Only `recovered_at` and `recovery_count`, plus a longer TTL. Never status, attempts, the lease, `updated_at`, or any RabbitMQ message (it only publishes new ones).
- **Failures.** Redis unavailable at any step: the sweep is abandoned and the next one starts afresh. A record that cannot be read or rebuilt: logged, counted, skipped. A failed or unconfirmed publish: the record keeps its marker, **the sweep stops** (RabbitMQ is probably down, and marking more jobs would only delay them), and a later sweep retries after the 300 s re-mark interval. An unexpected error never ends the process.
- **Shutdown.** SIGINT/SIGTERM set a stop event. A running sweep is cancelled (safe: marks are atomic, and an interrupted publish behaves like a failed one), then the RabbitMQ connection and the Redis client are closed. On Windows, Ctrl+C delivers SIGINT; `taskkill /F` or `Stop-Process` kill the process without a handler, which is equally safe.
- **Several instances.** No leader lock: the atomic mark lets exactly one instance republish a job; the others get RECENTLY_RECOVERED.
- **Timing.** A QUEUED job without a message is republished 300–360 s after its last state change; a PROCESSING job whose lease expired 60–120 s after expiry. A job that fails to publish is retried every 300 s.
- **Not implemented yet.** Giving up on a job: `recovery_count` is recorded but not acted on, because it is incremented before publishing and a RabbitMQ outage must not use up a job's allowance. Exhaustion and dead-lettering of unrecoverable jobs, orphaned-image cleanup and metrics for the maintenance process are future work (M4 monitoring instruments only the gRPC inference workers and the scheduler, section 6).

| Setting | Default | Meaning |
|---|---|---|
| `JOB_RECOVERY_INTERVAL_SECONDS` | 60 | Pause between the end of one sweep and the start of the next |
| `JOB_RECOVERY_QUEUED_STALE_SECONDS` | 300 | Minimum age of a QUEUED job's `updated_at` |
| `JOB_RECOVERY_PROCESSING_GRACE_SECONDS` | 60 | Minimum time since a PROCESSING job's lease expired |
| `JOB_RECOVERY_REMARK_INTERVAL_SECONDS` | 300 | Minimum time before the same job is republished again |
| `JOB_RECOVERY_MAX_MARKS_PER_SWEEP` | 100 | Successful marks after which a sweep stops |
| `JOB_RECOVERY_SCAN_COUNT` | 100 | SCAN COUNT hint per page |

All must be positive integers; an invalid value stops the process at startup with the variable's name.

### 4.5 Status: `GET /v1/jobs/{job_id}`

FastAPI parses `job_id` as a UUID (422 otherwise). `JobService.get_status` reads the hash with one atomic `HGETALL` and `build_status_response` maps it to `JobStatusResponse`: predictions only for COMPLETED, error only for FAILED, internal fields never exposed. Missing/expired → 404, Redis unavailable → 503, corrupt record → 500 with a generic detail.

## 5. Module responsibilities

- `app/main.py`: creates the app; lifespan owns the inference and job services.
- `app/api/routes/health.py`, `prediction.py`: unchanged M0/M1 endpoints.
- `app/api/routes/jobs.py`: job submission and status routes; HTTP error mapping.
- `app/core/config.py`: settings from environment and `.env`; passwords excluded from `repr`.
- `app/core/media_types.py`: supported media types and `<job_id>.<ext>` reference rule (standard library only).
- `app/core/clock.py`: `utc_now`, the default clock of `JobService` and `JobProcessor` (standard library only; still importable from `job_service`, M4.5a).
- `app/core/metrics.py`: the shared, torch-free Prometheus metric definitions (default `prometheus_client` registry) and the metrics HTTP server (`start_metrics_server`, `stop_metrics_server`, `validate_metrics_address`; port 0 = off) (M4 monitoring). The `DynamicBatcher` records `ml_batch_size`, `ml_batch_wait_seconds` and `ml_batch_inference_seconds{outcome}`; the gRPC servicer `ml_inference_requests_total{code}`, `ml_inference_request_seconds{code}` and `ml_inference_in_flight`; `job_consumer` `ml_job_deliveries_total{action}` and `ml_job_processing_seconds{action}`; `JobProcessor` `ml_job_end_to_end_seconds`. The inference worker serves them on `METRICS_PORT`, the scheduler on `SCHEDULER_METRICS_PORT`. Because every process imports the module, each exports the unlabelled metrics, including zero-valued ones it never records (section 6).
- `app/schemas/job.py`: `JobStatus`, `JobSubmissionResponse`, `JobStatusResponse`, `JobMessage`.
- `app/services/image_storage.py`: atomic save, read, idempotent delete, safe references.
- `app/services/image_errors.py`: `InvalidImageError` (standard library only; re-exported unchanged by `image_preprocessing`, M4.5a).
- `app/services/classifier.py`: the torch-free `Classifier` protocol (`classify(image_bytes, *, job_id)`), `LabeledScore`, `SyncPredictor` and `LocalClassifier`, which runs a blocking predictor in a worker thread (M4.5a).
- `app/services/inference_client.py`: `InferenceClient`, the torch-free async gRPC client for one worker's `Predict` RPC: lazy channel with the worker's message limits and a 5 s connection timeout (T2), 30 s default deadline, empty/oversize images rejected before sending, response checks, and status mapping (INVALID_ARGUMENT → `InvalidImageError`; UNAVAILABLE/CANCELLED/closed → `WorkerUnavailableError` and RESOURCE_EXHAUSTED → `WorkerOverloadedError`, both `retry_elsewhere`; DEADLINE_EXCEEDED → `InferenceTimeoutError`; others → `RemoteInferenceError`). Used by `RemoteClassifier` through `InferenceClientPool` (M4.5b; section 14.4).
- `app/services/worker_selector.py`: `WorkerSelector`, the torch-free choice of the next inference worker from the M4.4 registry: only HEALTHY workers, minus excluded and full ones (load `max(reported active_jobs, this scheduler's in-flight)` against `min(capacity, per_worker_limit=8)`), least loaded first, random among workers that tie for the lowest load (M5B1); registry read at most once per second; `Reservation`s count in-flight calls and release idempotently; no eligible worker gives None, a registry outage raises `WorkerRegistryUnavailableError`. Used by `RemoteClassifier` (M4.5c; section 14.3).
- `app/services/remote_classifier.py`: `RemoteClassifier`, the torch-free `Classifier` that runs inference on registry workers over gRPC: `acquire()` reserves the least-loaded worker through `WorkerSelector` and returns a `RemoteSlot` (or None when no worker is eligible); `RemoteSlot.classify` calls it through `InferenceClientPool` (one reused `InferenceClient` per address, all closed together at shutdown) and fails over once on `WorkerUnavailableError`/`WorkerOverloadedError` to another worker, excluding those already tried (at most 2 worker calls per job attempt, no Redis writes); timeouts, INTERNAL errors and invalid images are raised without failover; each reservation is released as its call ends and `release()` is idempotent, including on cancellation (M4.5d1). Used by `JobProcessor` through the `PreClaimClassifier` protocol (M4.5d2); built by `create_scheduler` in the scheduler process (M4.5e; section 14).
- `app/services/job_store.py`: Redis records, TTL and Lua transitions, including lease renewal (`renew_lease`) and recovery marking (`mark_for_recovery`).
- `app/services/job_queue.py`: `JobTopology` (main, dead-letter and delay queue names), topology declaration with clear `JobTopologyMismatchError` reporting, confirmed publishing with definite/uncertain failure classification (`publish_confirmed`), the API's `JobPublisher` and the worker's `DelayedCopyPublisher`.
- `app/services/job_service.py`: submission orchestration with safe cleanup; status lookup.
- `app/workers/job_processor.py`: per-message decisions (no RabbitMQ code, fully unit-tested); runs the lease heartbeat around inference. Inference goes through a `Classifier`: the RabbitMQ worker still passes its `InferenceService` (wrapped in `LocalClassifier`), and the module imports no torch, torchvision, PIL or FastAPI (M4.5a). A `PreClaimClassifier` (the `RemoteClassifier`, detected on each message) reserves a worker *before* the claim: no free worker gives DELAY `busy_delay_ms` (5000 ms) and a worker-registry outage gives REQUEUE, both without claiming or counting an attempt; otherwise the job is claimed and classified on the reserved slot, which is released on every outcome, including cancellation (M4.5d2). The local worker uses the local path and the scheduler process the remote path (section 14). Known effect: while no worker is available, every message (including duplicates of finished jobs) cycles through the 5 s delay queue unclaimed until a worker returns.
- `app/workers/lease_heartbeat.py`: `HeartbeatTiming` (validated lease, interval and cap) and `LeaseHeartbeat` (periodic lease renewal, 4.8).
- `app/workers/job_consumer.py`: the torch-free consumer loop shared by the local worker and the scheduler (M4.5e): prefetch 1, carrying out ACK/DELAY/REQUEUE/REJECT (including the DELAY fallback and the confirmed delayed copy), and, when given a stop event, stopping between messages (`consume_until_stopped`: a message that arrives as shutdown begins is NACKed with requeue, unprocessed).
- `app/workers/inference_worker.py`: the local worker: builds `JobProcessor` with its own `InferenceService`, reconnects, entry point; re-exports the consumer names moved to `job_consumer` (M4.5e), so existing imports still work.
- `app/workers/scheduler.py`: the scheduler process (M4.5e, section 14.9): `create_scheduler` (builds `JobStore`, the Redis `WorkerRegistry`, `WorkerSelector`, `InferenceClientPool`, `RemoteClassifier` and `JobProcessor` from settings), `run_scheduler` (consume, reconnect, graceful drain, ordered cleanup), `validate_shutdown_grace`, entry point. Imports no torch, torchvision, PIL or FastAPI.
- `app/services/job_recovery.py`: `JobRecoverySweep` (SCAN, atomic mark, confirmed republish, sweep limits) and `RecoverySettings` (4.10).
- `app/workers/maintenance.py`: maintenance entry point: builds store, publisher and sweep from settings, sweeps periodically, graceful shutdown (4.10).
- `proto/inference.proto`, `app/generated/`: the M4 gRPC contract and the code generated from it (section 9); the `Inference` service is served by the M4.3 worker, `WorkerManager` by the M4.4 WorkerManager process.
- `app/models/`, `app/services/image_preprocessing.py`, `app/services/inference_service.py`: M1 inference code, reused unchanged by the worker; M4.1 adds `predict_batch`, `BatchItemResult` and `configure_torch_threads` (section 10).
- `app/workers/batcher.py`: `DynamicBatcher` and `BatcherSettings`, the time-windowed request collector for batch inference (section 11); used by the gRPC worker server.
- `app/workers/inference_server.py`: the gRPC inference worker (section 12): `InferenceGrpcServicer` (`Predict`, `Health`), `GrpcServerSettings`, server construction, startup and graceful shutdown, entry point.
- `app/core/grpc_options.py`: `grpc_message_options`, the matching send/receive message limits for the worker and its clients, without importing torch (section 12); `grpc_connect_timeout_options`, the client-only connection timeout option (T2, section 14.4).
- `scripts/grpc_predict_smoke.py`: manual smoke-test client for a running worker (section 12).
- `app/services/worker_registry.py`: `WorkerRegistry` (atomic heartbeat script, listing and lookup), `RegistrySettings`, `classify` and the heartbeat validation rules (section 13).
- `app/workers/worker_manager.py`: the WorkerManager process (section 13): `WorkerManagerServicer` (`Heartbeat`), `ManagerServerSettings`, server construction, startup and graceful shutdown, entry point.
- `app/workers/worker_heartbeat.py`: `WorkerHeartbeatSender` and `HeartbeatSenderSettings`, worker ID generation and the advertised address; runs inside the gRPC inference worker (section 13).

## 6. Infrastructure (`Dockerfile`, `docker-compose.yml`)

**Backing services** (started by a plain `docker compose up -d`):

- `redis:7-alpine`: password from `.env`, append-only persistence, `maxmemory 128mb`, `noeviction`, container limit 256 MiB, health check `redis-cli ping` (authenticated via `REDISCLI_AUTH`).
- `rabbitmq:4-management`: credentials from `.env`, fixed hostname so the data directory survives container recreation, container limit 512 MiB, absolute memory alarm 256 MiB (`rabbitmq.conf`, because RabbitMQ cannot reliably detect container limits), health check `rabbitmq-diagnostics check_port_connectivity`.

**Images** (one multi-stage `Dockerfile`, both based on `python:3.11-slim-bookworm`):

- `ml-serving-core:m4` (target `core`): `requirements-core.txt` only, with no torch, torchvision, Pillow, numpy or FastAPI. It runs the scheduler, WorkerManager and maintenance, whose entry modules import no torch (sections 14.8–14.9); the image build was checked to contain none of these packages.
- `ml-serving-ml:m4` (target `ml`): adds `requirements-ml.txt` and the CPU-only `torch==2.14.1+cpu` / `torchvision==0.29.1+cpu` pair, installed from the PyTorch CPU index. A constraints file pins the `+cpu` builds, and a build-time check fails the build if any CUDA package is present. The MobileNetV2 weights are downloaded during the build into `TORCH_HOME=/opt/torch-cache`, and their SHA-256 is checked, so the API and the inference worker load them without network access.
- Both images:
  - run as the non-root user `app` (UID/GID 10001) in `/app`;
  - contain only `app/` from the project (no `.env`, `data/` or tests; see `.dockerignore`);
  - set `IMAGE_STORAGE_DIR=/data/images`;
  - use exec-form commands, so each process receives SIGTERM directly.
- Compose uses these local tags with `pull_policy: never`. The images must be rebuilt after code changes.
- History: C5 verified the same two targets tagged `:c3`, before the metrics code existed. The current `:m4` images add `prometheus-client` and the M4 monitoring code; they were built and checked in P6B (Python 3.11.18, `core` torch-free, `ml` CPU-only, weights' SHA-256 matching). The `:c3` images are kept locally for rollback.

**Application services** (profile `app`):

| Service | Image | Depends on (healthy) | Health check | `stop_grace_period` | Limits |
|---|---|---|---|---|---|
| `api` | `ml` | redis, rabbitmq | HTTP `GET /health` | 15 s | 768 MiB, 1 CPU |
| `worker-manager` | `core` | redis | gRPC connection handshake on 50052 | 10 s | 128 MiB, 0.25 CPU |
| `inference-worker` | `ml` | worker-manager | `Inference.Health` = `SERVING` | 20 s | 1 GiB, 2 CPUs |
| `scheduler` | `core` | redis, rabbitmq | none (no port) | 45 s (35 s drain + 5 s cleanup window + close) | 256 MiB, 0.5 CPU |
| `maintenance` | `core` | redis, rabbitmq | none (no port) | 10 s | 128 MiB, 0.25 CPU |

**Second worker and monitoring** (profiles `multi-worker` and `monitoring`, M4 monitoring):

| Service | Image | Depends on (healthy) | Health check | `stop_grace_period` | Limits |
|---|---|---|---|---|---|
| `inference-worker-2` | `ml` | worker-manager | `Inference.Health` = `SERVING` | 20 s | 1 GiB, 2 CPUs |
| `prometheus` | `prom/prometheus:v3.13.7` (pinned by digest, `pull_policy: missing`) | none | `wget -q --spider http://127.0.0.1:9090/-/ready` (verified in P6) | 15 s | 256 MiB, 0.5 CPU |

- `inference-worker-2` is a copy of `inference-worker` (YAML merge) with its own `WORKER_ADVERTISE_HOST`, so it registers as a separate worker. `multi-worker` needs `app`: on its own, Compose refuses because `worker-manager` is undefined. The inference worker is not scaled with `--scale`, because every replica would advertise the same address.
- The scheduler can be scaled: `--scale scheduler=2` runs two replicas on the same queue (it has no fixed container name and publishes no port). Prometheus finds every replica through DNS.
- Prometheus reads `prometheus.yml` (mounted read-only) and runs as `nobody`. It scrapes every 5 s: `inference-worker:9100`, `inference-worker-2:9100`, each scheduler replica on `:9101`, RabbitMQ's aggregated and per-queue metrics on `rabbitmq:15692`, and itself. Retention is 2 days or 256 MB.
- With every profile and two schedulers the memory limits total 4,608 MiB, more than the Docker VM of about 3,850 MiB; limits are caps, not reservations. P6D observed about 1,437.6 MiB in total (DOCKER.md section 6).

- **Networking:** the services use the default Compose network and reach each other by service name. Redis and RabbitMQ are `redis` and `rabbitmq`.
  - The worker binds `0.0.0.0:50051` and registers the address `inference-worker:50051` (`WORKER_ADVERTISE_HOST`).
  - It sends heartbeats to `worker-manager:50052`, where the manager binds `0.0.0.0`.
  - The scheduler dials the registered address.
  - The gRPC ports are only `expose`d, never published.
  - The metrics endpoints are also only `expose`d inside the Compose network: the inference workers on `0.0.0.0:9100` (`METRICS_PORT`), the scheduler on `0.0.0.0:9101` (`SCHEDULER_METRICS_PORT`). They have no authentication. Outside Compose both ports default to 0 (off) and the host to `127.0.0.1`.
- **Configuration:** each container receives only the variables set under its `environment:`. These are the hosts, the bind and advertised addresses, `IMAGE_STORAGE_DIR`, `TORCH_NUM_THREADS` (1 for the API, 2 for the worker, matching their CPU limits), and only the credentials each one needs from `.env`: `REDIS_PASSWORD`, `RABBITMQ_USER` and `RABBITMQ_PASSWORD` for the API, scheduler and maintenance; `REDIS_PASSWORD` only for the WorkerManager; none for the inference worker. All other settings use the code defaults.
- **Shared image storage:** `api` and `scheduler` mount the named volume `image-data` at `/data/images`. The API writes each upload there; the scheduler reads it and deletes it after storing the result (section 14). The inference worker receives the bytes over gRPC and has no image volume and no Redis or RabbitMQ credentials.
- **Restart:** every application service has `restart: unless-stopped`.
- All published ports are bound to `127.0.0.1`: the API on 8000, Redis on 6379, RabbitMQ on 5672 and 15672, and the Prometheus UI on 9090 (no login). Data is in the named volumes `redis-data`, `rabbitmq-data`, `image-data` and `prometheus-data`.
- **Verification (C5, isolated Redis DB 15 and a dedicated RabbitMQ vhost):**
  - the full stack started healthy;
  - a real job completed on attempt 1 with MobileNetV2 predictions identical to `POST /v1/predict`;
  - each service shut down gracefully with exit code 0;
  - the scheduler and API recovered from a broker-side connection loss.
  - A real RabbitMQ container restart and maintenance's publish-after-reconnect were not verified. Measured figures and operating details are in [DOCKER.md](DOCKER.md).
- **Verification of the monitored stack (P6, Redis DB 0 and vhost `/`, not isolated):** all nine services with two scheduler replicas started healthy without recreating Redis or RabbitMQ; Prometheus reported all 7 targets UP, including two distinct scheduler targets; 8 real jobs completed on attempt 1 with one ACK each, no retries or duplicates, and the existing DLQ message untouched. Worker 1 processed all 8 jobs and worker 2 none (section 14.11). These are functional checks, not a performance benchmark; details in [DOCKER.md](DOCKER.md#9-verification-of-the-monitored-stack-with-two-workers-p6).

## 7. Relation to the reference PDF

- The PDF's API Gateway, Message Queue, Fault Tolerance (ACK after persistence, redelivery) and Result Manager (Redis with TTL) modules are implemented in a single-node form.
- Endpoint names follow the project plan (`POST /v1/jobs`, `GET /v1/jobs/{job_id}`) rather than the PDF's `POST /v1/predict` + `GET /v1/result/{job_id}`, so the synchronous M1 endpoint stays unchanged.
- Images are passed by reference through shared storage instead of inside the message.
- States are QUEUED/PROCESSING/COMPLETED/FAILED (the PDF also mentions PENDING/RUNNING).
- The PDF's dead-letter queue is implemented (M3.1); it receives malformed messages and jobs that failed permanently or exhausted their attempts.
- Retries with increasing delays use RabbitMQ delay queues (M3.2: 5 s, then 15 s), without plugins.
- Job-level heartbeats are implemented as Redis lease renewal (M3.3).
- Stuck-job recovery is implemented as a periodic recovery sweep in a separate maintenance process (M3.4, 4.10); recovery exhaustion is not.
- The gRPC contract for scheduler-to-worker communication is defined (M4.0, section 9).
- Batch inference on a stacked tensor, the model half of the PDF's dynamic batching, is implemented (M4.1, section 10), and so is the time-windowed collector (M4.2, section 11). Both run inside the gRPC inference worker (M4.3, section 12), which the scheduler calls for queued jobs (M4.5e).
- The PDF's worker registry and worker heartbeats are implemented as a Redis registry fed by a separate WorkerManager process (M4.4, section 13); least-loaded worker selection is implemented by `WorkerSelector` (M4.5c, section 14.3).
- The PDF's job scheduler is implemented as a separate, torch-free process (M4.5e) that consumes RabbitMQ jobs, reserves the least-loaded worker, calls it over gRPC, fails over and stores the result (section 14). It is verified by live in-process integration tests and by a separate-process run with the real model (section 14.10).
- As in the PDF's request flow, the scheduler consumes each RabbitMQ message without ACK and dispatches the inference over gRPC. The PDF's Fault Tolerance and MTTR text conflicts with that flow: it describes workers acknowledging RabbitMQ messages, the broker re-queuing a crashed worker's jobs, and MTTR depending on the consumer acknowledgement timeout. Here, RabbitMQ redelivery recovers scheduler crashes, gRPC failover inside the scheduler recovers inference-worker crashes, and `consumer_timeout` does not determine worker-crash recovery time (section 14.12). The PDF's `docker kill` drill passed on a GitHub-hosted runner, first before T2 (run `52096571124`, workflow commit `08fc5f0`, application commit tested `8492793`) and then with T2 (run `52106235593`, workflow commit `7e2e43a`, application commit tested `0fb9d7e`): no job was lost when an inference worker or a scheduler was killed (section 14.12).
- The PDF's M4 "Multi-Worker Scaling & Observability" is **partly** implemented.
  - **Done:**
    - containerization of the gateway, scheduler and worker with slim multi-stage Dockerfiles. One `Dockerfile` builds the torch-free `core` image and the CPU-only `ml` image, and the WorkerManager and maintenance are containerized as well (section 6). It was verified as a containerized stack with the real model (C5);
    - instrumentation with `prometheus_client` (`app/core/metrics.py`): batch-size, batch-wait and batch-inference histograms and `Predict` request metrics in the gRPC inference workers; delivery outcomes, processing time and end-to-end job latency in the scheduler. Queue depth comes from RabbitMQ's built-in Prometheus plugin;
    - a Prometheus container (profile `monitoring`), a second inference worker (profile `multi-worker`, a separately named service with its own advertised host) and two scheduler replicas (`--scale scheduler=2`), verified on the real stack (P6, section 6).
  - **Outstanding:**
    - live time-series graphs (dashboards) of queue depth and inference latency across concurrent workers; Prometheus collects the series, but no dashboard exists and none was evaluated under load;
    - a third worker container (each one needs its own named service);
    - checking on the real stack that the random tie-break (M5B1) spreads jobs across workers (the hosted M5 run used both of two workers, 8/12, but did not isolate the tie-break), and load balancing that accounts for other schedulers' live calls (section 14.11);
    - metrics for the API, the WorkerManager and maintenance, and alerting.
- The PDF's M5 queue-depth autoscaling is **implemented for the inference workers only, and demonstrated 1 → 2 → 1 on a GitHub-hosted Kind cluster** (M5B4, Kind only, `k8s/autoscaling/`):
  - **How it fits together:** KEDA v2.21.2 (core) runs in its own namespace `keda`. Its operator connects to RabbitMQ over AMQP, with the credentials from the existing Secret `ml-serving-secrets` (TriggerAuthentication `rabbitmq-auth`), and reads the number of **ready** messages in `ml.jobs.image_classification`; messages already taken by a scheduler (unacknowledged) are not counted. KEDA's metrics server publishes that number as an external metric, and the HPA `keda-hpa-inference-worker`, which KEDA creates for the ScaledObject `inference-worker`, sets the `inference-worker` Deployment to `ceil(ready / 5)` replicas, between 1 and 2 (polling every 5 s; a 60 s scale-down stabilization window, which is a minimum wait, not an exact removal time: the actual removal also depends on the HPA's periodic reconciliation and the worker's graceful shutdown). New workers join through their usual heartbeats and the Redis registry, so the scheduler, `WorkerSelector` and the application code are unchanged; KEDA never talks to the workers or Redis.
  - **Verified in the laptop's cluster (M5B4a–c):** KEDA installed; the ScaledObject applied paused, then activated with an empty queue: KEDA connected to RabbitMQ, the HPA read the metric 0 and kept 1 worker.
  - **Verified on a GitHub-hosted runner (M5B4d):** the backlog test could not run on this 8 GB laptop, because its free memory stayed below the 1,100 MB the test needs (a second worker took about 410 MB in M5B3f); KEDA changes the replica count, it cannot add host memory. The manual workflow `.github/workflows/m5-kind-autoscaling-demo.yml` ran the same test in a throwaway Kind cluster (Kind v0.33.0, Kubernetes v1.36.4, 4 CPUs, 15 GiB). Run `52141151242` (workflow commit `8e35066`, application commit tested `ab43fe4`) passed all 12 checks:
    - with the schedulers held at 0, 20 ready messages made the HPA scale the workers from 1 to 2;
    - all 20 jobs completed on attempt 1, with 0 failed and an empty DLQ, and both workers processed jobs (8 and 12);
    - the HPA scaled back to 1 without a manual step, the removed worker drained gracefully, and the registry returned to 1 record;
    - one more job completed with 1 worker, and the ScaledObject was paused again at 1, matching the committed files.
  - **Limits of that result:** 2 is the tested maximum, not the PDF's 1 → 3; it is a functional check on one hosted runner, not a load test or benchmark; and the laptop's own cluster did not run it. The full results are in the README section "Verified end-to-end behaviour (M5 hosted Kind autoscaling demo)".
  - The committed ScaledObject is paused at 1 worker by default (`autoscaling.keda.sh/paused-replicas: "1"`); unpausing is a separate command (`k8s/README.md`, step 8). The schedulers are not autoscaled.
- The PDF's rate limiter is implemented as M3R (section 15): unit, live Redis and API wiring tests pass, and a local uvicorn process was verified against Redis DB 15 (200 for `/health` and a valid prediction, 429 with `Retry-After`, 503 with Redis unreachable, forged `X-Forwarded-For` ignored, clean shutdown). A manual check of the Compose API container on a rebuilt `ml` image (2026-12-27, section 15.7) showed 429, 503 fail-closed and recovery; `Retry-After` and forged `X-Forwarded-For` were not verified in the container. The laptop's Kind cluster still holds only the `ml` image loaded before M3R. The hosted M5 autoscaling run ran the M3R API in Kind with the limiter on, but its paced submissions got no 429, so 429 and 503 are not verified in Kubernetes.
- Not yet implemented: recovery exhaustion, orphaned-image cleanup, dashboards and alerting, autoscaling of the schedulers, multi-node Kubernetes, production deployment. A single-node Kind deployment of all services exists since M5B3 and was verified end to end there (`k8s/README.md`).

## 8. Known limitations

1. Recovery from a crashed worker waits for its lease to expire: up to 30 s plus the 5 s BUSY delay (4.8). Meanwhile the redelivered message cycles through the 5 s delay queue as BUSY.
1a. Python cannot forcibly stop an inference thread that is already running. When the worker is cancelled, or the processing cap is reached, the thread keeps running until it finishes, that worker stays busy, and on shutdown the process waits for the thread before exiting. A truly hung thread therefore needs the process to be killed (4.8). After the cap the lease expires, but the job's message stays with the stuck worker, so another worker only gets the job when the maintenance process republishes it (about 60–120 s after the lease expired, 4.10), when the stuck worker dies, or when RabbitMQ's 30-minute consumer timeout closes its channel.
2. At-least-once processing: inference may run more than once after crashes or lease takeover; results are identical.
3. Only Redis outages, unexpected errors and the DELAY fallback (a copy that could not be confirmed) still sleep inside the worker, which takes no other job meanwhile. The fallback can block for up to 15 s.
3a. A delayed copy can be lost if RabbitMQ crashes at the moment it moves an expired copy from a delay queue back to the main queue, because dead-lettering from classic queues is at-most-once. The job then stays QUEUED; the maintenance process republishes it after 300–360 s (4.10), or, if it is not running, the job waits for its TTL.
3b. After a worker crash between a confirmed copy and its ACK, both the original and the copy exist. The atomic claim prevents double results, but a stale copy can skip a backoff and use an attempt early. Exactly three attempts still run, and the job reaches the DLQ at most once.
4. Redis outages do not consume attempts; messages cycle every 5 s until Redis returns.
5. Rare race: if a slow worker's lease expires and a duplicate delivery finds attempts exhausted, the job ends FAILED even though a result was computed. Heartbeats make this much rarer, because a live worker keeps its lease. It can still happen after a Redis outage longer than the lease, or after the processing cap.
6. The DLQ is for inspection only: nothing replays dead letters automatically, and the oldest are dropped beyond 10,000 messages.
7. A job whose message is lost (API crash between Redis and publish, an unknown publish outcome, a lost delayed copy) is recovered only while the maintenance process runs, 300–360 s after its last state change (4.10); otherwise it waits for its TTL. Images can be orphaned after some crash sequences; no cleanup task exists yet.
7a. Recovery never gives up: a job that is republished but never processed is republished again every 300 s until its TTL. `recovery_count` is recorded but deliberately not used yet (it is incremented before publishing, so a RabbitMQ outage would use it up); exhaustion and dead-lettering are future work.
7b. Each sweep runs one Lua script per QUEUED/PROCESSING job found by SCAN (no index), and SCAN may miss keys created during a sweep (the next sweep finds them). Fine at this scale; a large deployment would need an index.
8. A queue backlog longer than the TTL drops jobs (expired record → message discarded → 404).
9. Shared image storage is local to one machine, so the API and the job-consuming process (local worker or scheduler) must run on the same host. From the `.venv` this is the `data/images` folder. In containers it is the named Docker volume `image-data`, mounted by `api` and `scheduler` (section 6), so both containers must run on the same Docker host. gRPC inference workers receive the image bytes and do not need it.
10. `/health` reports process liveness only, not Redis/RabbitMQ readiness.
11. The gRPC inference worker (section 12) and the WorkerManager (section 13) use plaintext gRPC without authentication. Run locally, both bind `127.0.0.1` by default. Docker Compose overrides their bind addresses (`WORKER_GRPC_HOST`, `WORKER_MANAGER_HOST`) to `0.0.0.0`, so other containers can reach them on the Compose network. Their ports (50051, 50052) are only `expose`d inside that network and are not published to the host (section 6).
12. Worker discovery depends on the WorkerManager: while it is down, registry records expire although workers keep serving. The other worker-registry limitations are in section 13.7.
13. One job at a time per scheduler (prefetch 1, sequential handling), as for the local worker. Several scheduler processes can run in parallel, but nothing scales them automatically. The selector and client have no environment settings (code defaults, section 14.9).
14. While no inference worker is available, every message on the remote path (including duplicates of finished jobs) cycles unclaimed through the 5 s delay queue until a worker returns (section 14.6).
15. Worker reservations are counted per process: several scheduler processes would not see each other's in-flight calls except through the workers' reported `active_jobs` (section 14.11).
16. The scheduler's shutdown (section 14.9): a second Ctrl+C does not force an immediate stop, and with an unresponsive broker shutdown can take up to about 7 s longer than `SCHEDULER_SHUTDOWN_GRACE_SECONDS`.
17. The API still loads MobileNetV2 for `POST /v1/predict`, even when jobs are processed remotely.

## 9. gRPC contract (M4.0)

`proto/inference.proto` (package `mlserving.inference.v1`, proto3) defines the interface M4 will use between the job scheduler and the inference workers. M4.0 itself added only the contract and its generated code; later steps use it: the gRPC inference worker serves `Inference` (M4.3, section 12), the WorkerManager serves `WorkerManager` (M4.4, section 13), and `InferenceClient` calls `Predict` (M4.5, section 14).

| Service | Method | Request → response | Purpose |
|---|---|---|---|
| `Inference` (worker) | `Predict` | `PredictRequest{job_id, image}` → `PredictResponse{job_id, predictions[label, score]}` | Classify one image; the worker's dynamic batcher (M4.2, section 11) groups concurrent calls |
| `Inference` (worker) | `Health` | `HealthRequest{}` → `HealthResponse{status}` | `SERVING` / `NOT_SERVING`; the default value 0 (`SERVING_STATUS_UNSPECIFIED`) means not serving |
| `WorkerManager` (WorkerManager process, M4.4) | `Heartbeat` | `HeartbeatRequest{worker_id, active_jobs, capacity, address}` → `HeartbeatResponse{accepted}` (`address` = field 4, added in M4.4) | Worker liveness and load reports for least-loaded selection |

All methods are unary. Types: `job_id` and `worker_id` are strings (the job UUID in canonical form), `image` holds the raw uploaded bytes, `score` is a `double`, and the load counts are `uint32`, so negative values cannot be sent.

This worker heartbeat (worker liveness, `WorkerManager.Heartbeat`) is separate from the M3.3 job-lease heartbeat (`LeaseHeartbeat`, section 4.8), which renews one job's Redis lease.

`app/generated/inference_pb2.py` (messages) and `inference_pb2_grpc.py` (stubs, servicer bases, `add_*Servicer_to_server`) are produced by `grpc_tools.protoc` with the virtual path `app/generated=proto`, so they use package imports. They are never edited by hand; `tests/test_grpc_contract.py` checks the contract and fails if they differ from a fresh generation. Dependencies: `grpcio` and `protobuf` at run time, `grpcio-tools` for generation.

Both open points from M4.0 have since been resolved: the 10 MB upload limit is above gRPC's default 4 MB message limit, so the M4.3 server and its clients raise their message size limits (section 12.3); and M4.4 added the worker's gRPC address to `HeartbeatRequest` as the new field `address = 4`, which keeps the contract backward compatible (section 13).

## 10. Batch inference (M4.1)

Batch inference and dynamic batching are different layers. **Batch inference** (implemented) means `MobileNetV2Classifier.predict_batch` takes a list of images and runs them through the model in one forward pass. **Dynamic batching** (M4.2, section 11) is the worker component that waits a short time window for separate requests and hands them to `predict_batch` together. Both are used by the gRPC inference worker (M4.3, section 12); `/v1/predict` and the RabbitMQ worker still classify one image at a time.

```text
images[0..n-1] ──preprocess each (ImagePreprocessor)──▶ [3,224,224] each, or InvalidImageError for that position
valid tensors ──torch.stack──▶ [N,3,224,224] ──one forward pass (inference_mode)──▶ logits [N,1000]
softmax(dim=1), topk(5, dim=1) ──▶ row i ──_rank──▶ list[ClassPrediction] at the input position of row i
result: list[BatchItemResult] in input order (predictions | error)
```

- **Error isolation.** Decode and preprocessing errors are per image (`BatchItemResult.error`, permanent for that item). Errors with no single culprit (forward pass, wrong output shape, unexpected exceptions) fail the whole batch; `InferenceService.predict_batch` raises them as `InferenceServiceError`, the temporary-error type the worker already retries.
- **Shared ranking.** `predict` and `predict_batch` both use the private `_rank` helper (top-k scores and class ids → labelled `ClassPrediction`s), so ranking and label checks exist once. `predict` keeps its signature, its `(1, classes)` output check, and its errors; `/v1/predict` and the current worker are unchanged.
- **Equivalence.** A batch of one, and each item of a larger batch, gives the same classes as `predict`; scores may differ in the last decimal places because batched kernels sum in a different order (tests allow 1e-5).
- **Threads.** `configure_torch_threads(settings.torch_num_threads)` runs once at process startup (`app.main.create_inference_service`, `app.workers.inference_worker.create_job_processor`), before the model loads, and only changes the process-wide setting when it differs. Default `TORCH_NUM_THREADS=4` keeps the previous behaviour on the development laptop (torch's default there is 4).
- **Limits.** `predict_batch` has no maximum batch size of its own; the dynamic batcher bounds it (`DYNAMIC_BATCH_MAX_SIZE`, section 11). All of a batch's decoded images and the stacked tensor (about 0.6 MB per image) are in memory at once.

## 11. Dynamic batching (M4.2)

`app/workers/batcher.py` implements the PDF's time-windowed batch collector as `DynamicBatcher`. The gRPC inference worker (M4.3, section 12) calls it from `Predict`; the RabbitMQ worker and `/v1/predict` do not use it. It logs one INFO line per batch with its size (`Running batch of N image(s).`), never image data.

| Piece | Role |
|---|---|
| `BatcherSettings` | `max_batch_size` (1–64, default 4) and `max_wait_ms` (1–1000, default 10); `from_settings` reads `DYNAMIC_BATCH_MAX_SIZE` / `DYNAMIC_BATCH_MAX_WAIT_MS` |
| `DynamicBatcher.submit(image)` | Appends `(image, future, arrival time)` to the pending list, wakes the loop, awaits its future |
| `_flush_loop` | The only consumer: waits for work, collects until full or until the oldest request is `max_wait_ms` old, takes up to `max_batch_size` in arrival order, runs the batch, repeats |
| `_run_batch` | Skips callers that were cancelled, runs `predict_batch` with `asyncio.to_thread`, resolves each future |
| `close(timeout)` | Stops intake, flushes waiting requests at once, waits for the loop (forced stop after `timeout`) |

Design points:

- **No lost requests.** Requests live in a plain list that only the event loop thread touches; an `asyncio.Event` merely signals that something changed. A wait that times out therefore cannot drop a request (unlike timing out a `Queue.get`). One timer is used per collection window, not per request.
- **Bounded wait.** The window is measured from the oldest waiting request's arrival, so requests that queued up behind a running batch are sent as soon as it finishes.
- **No overlapping inference.** One background task runs batches sequentially (one batch inference at a time, as planned for now).
- **Every future is resolved.** Outcomes: predictions; the image's own `InvalidImageError`; a separate `InferenceServiceError` per caller when the whole batch fails (exception or wrong result count); or `BatcherClosedError` when the batcher is closed, is stopped by a close timeout, or its loop ends for any reason (`finally` fails everything still waiting).
- **Shutdown.** `close()` rejects new requests, flushes queued ones immediately in batches of at most `max_batch_size`, then ends the loop. After a close timeout the loop is cancelled: callers of the running batch and of queued batches get `BatcherClosedError`, while the already-running inference thread finishes in the background (Python cannot stop it).
- **Caller cancellation.** A caller cancelled before its batch starts is left out of the batch; one cancelled during inference simply ignores the result.

## 12. gRPC inference worker server (M4.3)

**Status: complete.** Unit tests and in-process gRPC tests (fake model) pass. A manual run with the real MobileNetV2 model on `127.0.0.1:50051` passed all 5 smoke checks (section 12.5), the worker log showed dynamic batches of 2 and 4 images as well as single-image batches, and graceful shutdown was verified separately. No performance figures were recorded.

`app/workers/inference_server.py` turns the batcher into a separate worker process, `python -m app.workers.inference_server`, serving the `Inference` service of section 9. The worker owns the model and its `DynamicBatcher`. It never reads or writes Redis or RabbitMQ: it classifies the image it is sent and echoes the `job_id`. Job state, leases and results stay with the caller: on the M4.5 remote path that is `JobProcessor` in the scheduler process, which calls this worker through `RemoteClassifier` (section 14); the smoke-test client can also call it directly. Since M4.4 the worker reports itself to the WorkerManager with heartbeats (section 13).

```text
client ──Predict(job_id, image)──▶ InferenceGrpcServicer.Predict
                                      │ validate (UUID, non-empty, ≤ MAX_UPLOAD_BYTES) ──✗──▶ INVALID_ARGUMENT
                                      ▼
                                   DynamicBatcher.submit ──▶ predict_batch([…]) in a thread
                                      │
client ◀──PredictResponse(job_id, [Prediction(label, score)] best first) or gRPC status
```

### 12.1 RPCs and message mapping

- `Predict(PredictRequest{job_id, image}) → PredictResponse{job_id, predictions}`: validation happens before the batcher, so invalid requests never use the model. Each `ClassPrediction(class_id, label, score)` becomes `Prediction(label, score)`, in the model's order (five for MobileNetV2); `class_id` is internal and not sent.
- `Health(HealthRequest) → HealthResponse{status}`: `SERVING` while the servicer accepts calls; `NOT_SERVING` once shutdown has begun or the batcher is closed. This is process state only; a hung inference thread does not change it.

### 12.2 Status codes

| Outcome | Status | Detail sent to the client |
|---|---|---|
| bad `job_id`, empty image, image > `MAX_UPLOAD_BYTES` | `INVALID_ARGUMENT` | fixed message per case |
| `InvalidImageError` (this image only) | `INVALID_ARGUMENT` | "Image could not be decoded." |
| `InferenceServiceError` (whole batch) | `INTERNAL` | "Inference failed on this worker." |
| shutting down / `BatcherClosedError` | `UNAVAILABLE` | "Worker is shutting down." |
| unexpected exception | `INTERNAL` | "Internal worker error." (full traceback only in the log) |
| over `WORKER_MAX_CONCURRENT_RPCS`, or message over the size limit | `RESOURCE_EXHAUSTED` | set by gRPC |

`grpc.aio`'s `context.abort()` works by raising an exception that is itself an `Exception`. The handler therefore decides the status inside its `except` blocks and calls `abort` only after the `try`, so a broad `except Exception` can never swallow or re-map an abort.

How the M4.5 remote path uses these codes (implemented, section 14.4): `INVALID_ARGUMENT` is a permanent failure of that job, `INTERNAL` (and `DEADLINE_EXCEEDED` on the client side) a temporary failure that uses an attempt (so a poison batch still reaches the DLQ), and `UNAVAILABLE`/`RESOURCE_EXHAUSTED` mean "try another worker" within the same attempt.

### 12.3 Configuration and message size

`GrpcServerSettings.from_settings` validates `WORKER_GRPC_HOST` (`127.0.0.1`), `WORKER_GRPC_PORT` (`50051`; 0 = any free port, used by tests), `WORKER_MAX_CONCURRENT_RPCS` (`16`) and `WORKER_SHUTDOWN_GRACE_SECONDS` (`10`); the batcher uses `DYNAMIC_BATCH_MAX_SIZE`/`DYNAMIC_BATCH_MAX_WAIT_MS` (section 11) and the model `TORCH_NUM_THREADS` (section 10).

gRPC's default 4 MB receive limit is below the 10 MB upload limit, so both send and receive limits are set to `Settings.grpc_max_message_bytes = MAX_UPLOAD_BYTES + 1 MiB` (11,534,336 bytes by default). The margin covers the `job_id` and protobuf framing; the image itself is still checked against `MAX_UPLOAD_BYTES`. `app/core/grpc_options.py` provides the options to the server and to clients without importing torch.

### 12.4 Lifecycle

Startup (`run_inference_server`, `start_worker_server`): validate settings (an invalid value exits with one error line before the model loads) → set torch threads and load MobileNetV2 in a thread → start the batcher → build the server (message limits, `maximum_concurrent_rpcs`), register the servicer, bind (`ServerBindError` on failure) → start → log the actual address. A failure at any step stops what was already started, and `main` exits with code 1. If a stop signal arrives while the model loads, the server is never started.

Graceful shutdown (`stop_worker_server`, on SIGINT/SIGTERM through the maintenance process's `install_stop_handlers`):

1. `begin_shutdown`: `Health` → `NOT_SERVING`, new `Predict` → `UNAVAILABLE`. The gRPC server keeps running so those answers are sent at once. Since M4.4 the heartbeat sender's `drain()` then stops periodic heartbeats and sends one final heartbeat with capacity 0 (section 13.5).
2. **Drain**: wait up to `WORKER_SHUTDOWN_GRACE_SECONDS` for in-flight calls to finish, with the batcher still running them. (A probe showed that during gRPC's own `stop(grace)` new calls are neither accepted nor rejected and hang until their deadline, which is why the worker drains before stopping gRPC.)
3. `server.stop(1 s)`: calls still running are cancelled.
4. `batcher.close(timeout=grace)`: waiting requests are flushed; any left after the timeout get `BatcherClosedError`. The heartbeat channel is then closed.

Shutdown therefore takes at most about 2 × grace + 1 s (about 21 s by default) when calls hang, plus up to the 2 s heartbeat deadline if the WorkerManager is slow to answer the final heartbeat.

### 12.5 Smoke-test client

`scripts/grpc_predict_smoke.py` checks a running worker over gRPC: `Health` is `SERVING`; one generated JPEG gets five valid predictions for its own `job_id`; eight concurrent calls each get their own `job_id` and the same top-1 label as a one-at-a-time call for the same image (scores within 0.001); corrupt bytes get `INVALID_ARGUMENT`; `Health` is still `SERVING`. It imports only `grpc`, Pillow, the generated code, the settings and `grpc_options` (a test checks that torch is not imported), always closes its channel, and exits 0 (all passed), 1 (a check failed) or 2 (worker unreachable). Its tests run it against in-process servers, including deliberately broken ones.

### 12.6 Limitations

- Plaintext gRPC without authentication or TLS; the default `127.0.0.1` binding keeps it local. It must not be exposed on a network.
- Python cannot forcibly terminate an inference thread that is already running. After a forced shutdown its result is discarded, but the process exits only when the thread ends; a hung inference requires killing the process.
- One batch runs at a time per worker. Several worker processes can run side by side on different ports (`WORKER_GRPC_PORT`), each with its own model. M4.4 registered several worker processes at once (one real, the others fakes), and M4.5 selects among them, but two real-model workers have not been run together yet.
- The worker imports `app.workers.maintenance` to reuse its signal handling, which also imports the Redis and RabbitMQ client libraries; it never connects to them.
- Connected to the job pipeline through the scheduler process: its `RemoteClassifier` calls this worker (section 14; verified with the real model in M4.5e, section 14.10). The worker registry and `WorkerManager.Heartbeat` were added in M4.4 (section 13).

## 13. Worker registry and heartbeats (M4.4)

**Status: implemented and verified on the real stack** (README, "Verified end-to-end behaviour (M4.4)"). Since M4.5, `WorkerSelector` reads it through `list_healthy` to choose a worker (section 14.3).

```text
gRPC inference worker (inference_server.py)
  WorkerHeartbeatSender ──Heartbeat{worker_id, address, active_jobs, capacity} every 3 s──▶ WorkerManager (worker_manager.py, 127.0.0.1:50052)
                                                                                              │ validate ──✗──▶ INVALID_ARGUMENT
                                                                                              ▼
                                                                                         WorkerRegistry.record_heartbeat ──one Lua script──▶ Redis
```

The worker never writes Redis itself: only the manager does, through `WorkerRegistry`. This keeps the worker free of Redis settings and leaves one writer per heartbeat.

### 13.1 Redis layout and timing

| Key | Type | Contents |
|---|---|---|
| `worker:{worker_id}` | hash, TTL | `worker_id`, `address`, `active_jobs`, `capacity`, `state` (`active` / `draining`), `registered_at_ms`, `last_heartbeat_ms` |
| `workers:index` | sorted set, TTL | member `worker_id`, score `last_heartbeat_ms`; lists workers without SCAN |
| `worker_address:{address}` | string, TTL | the `worker_id` that currently owns that `host:port` |

| Setting | Default | Source |
|---|---|---|
| Heartbeat interval | 3 s | `WORKER_HEARTBEAT_INTERVAL_SECONDS` (measured from the start of one heartbeat to the next) |
| Heartbeat RPC deadline | 2 s | derived: 80 % of the interval, at most 2 s |
| Healthy timeout | 10 s | `WORKER_HEARTBEAT_TIMEOUT_SECONDS`; must be more than 2 × the interval, so one lost heartbeat does not make a worker UNRESPONSIVE |
| Record TTL | 30 s | derived: 3 × the healthy timeout; refreshed on all three keys by every heartbeat |

All timestamps come from Redis `TIME` inside the scripts, so the manager, the registry readers and any number of hosts agree on how old a heartbeat is. Index entries older than the TTL are removed by later heartbeats, and readers skip index entries whose hash has already expired.

### 13.2 Health classification

`classify` uses the record and the Redis time of the read:

| Health | Rule |
|---|---|
| `UNRESPONSIVE` | `now − last_heartbeat_ms > healthy timeout` (checked first) |
| `DRAINING` | fresh, and `capacity = 0` or `state = draining` |
| `HEALTHY` | fresh, and `capacity > 0` |

`list_healthy` returns only HEALTHY workers. A heartbeat with `active_jobs > capacity` is refused as invalid, except when capacity is 0: a draining worker can still be finishing more calls than its (now zero) capacity.

### 13.3 One atomic heartbeat script

`_HEARTBEAT_SCRIPT` runs the whole update as one Lua call, so concurrent heartbeats, two manager instances or a takeover can never leave half-written state:

1. **Duplicate worker ID.** If `worker:{id}` exists with a *different* address and its last heartbeat is at most the healthy timeout old, the heartbeat is refused (`DUPLICATE_ID`; the manager answers `accepted=False` and logs a warning). Worker IDs are unique per process start, so this means a misconfiguration. If that old record is stale, it is replaced: its old address key is released (only if this ID still owns it) and the record starts afresh.
2. **Address takeover.** If `worker_address:{address}` belongs to another ID whose record still has this address (or no longer exists), that record and its index entry are deleted. Only one process can bind a port, so the newer ID is the live one (typically a worker restarted on the same port). The manager logs `Worker <new> took over address <address> from <old>.`
3. **Write.** The hash is written (keeping `registered_at_ms` for an existing ID), and all three keys get the record TTL; the index is pruned.

The result is `REGISTERED`, `UPDATED` or `DUPLICATE_ID`. Reading (`list_workers`, `list_healthy`, `get`) uses separate read-only scripts that also return the Redis time.

### 13.4 WorkerManager

`python -m app.workers.worker_manager` serves only `WorkerManager.Heartbeat`. It imports no PyTorch, torchvision or FastAPI and opens no RabbitMQ connection.

- **Validation** (before Redis): `worker_id` 1–128 characters from `[A-Za-z0-9._:-]`; `address` a `host:port` with a port 1–65535, no spaces, no wildcard host (`0.0.0.0`, `::`) and IPv6 in brackets; `active_jobs` and `capacity` as in 13.2. Invalid → `INVALID_ARGUMENT` with the registry's fixed message.
- **Status mapping:** stored → `accepted=True`; duplicate ID → `accepted=False`; Redis unreachable or failing → `UNAVAILABLE`; shutting down → `UNAVAILABLE`; anything else → `INTERNAL` with a generic message (traceback only in the log). Messages are limited to 64 KiB and concurrent RPCs to 64.
- **Startup:** validate `ManagerServerSettings` and `RegistrySettings` (an invalid value exits with code 1 before anything starts) → create the registry on the shared Redis client, which connects lazily, so the manager starts even while Redis is down and answers `UNAVAILABLE` until it is back → build, bind (a bind failure exits with code 1) and start the gRPC server → log `Worker manager serving on …`.
- **Graceful shutdown** (SIGINT/SIGTERM, through the same `install_stop_handlers` as the maintenance process): new heartbeats get `UNAVAILABLE` → heartbeats in progress get up to `WORKER_MANAGER_SHUTDOWN_GRACE_SECONDS` (5 s) → gRPC stops with a 1 s grace → the Redis client is closed.

### 13.5 Heartbeat sender inside the inference worker

`run_inference_server` validates `HeartbeatSenderSettings` before the model loads (a wildcard bind host without `WORKER_ADVERTISE_HOST` stops startup with a clear message). After the gRPC server is serving and its real port is known, it creates and starts a `WorkerHeartbeatSender` with:

- `worker_id` = `<hostname>-<pid>-<8 random hex digits>` (the hostname is reduced to `[A-Za-z0-9._-]`, at most 64 characters), new for every process start;
- `address` = `WORKER_ADVERTISE_HOST` (or `WORKER_GRPC_HOST`) plus the real port;
- `active_jobs` read from the servicer's in-flight `Predict` count at each heartbeat;
- `capacity` = `WORKER_MAX_CONCURRENT_RPCS`.

The first heartbeat is sent at once, then one every interval. A lock prevents overlapping calls, and each call has the 2 s deadline. Failures never raise into the worker: they are counted and logged as one warning per 30 s with a suppressed count, with a reason from `describe_rpc_failure` (`gRPC UNAVAILABLE (manager unreachable or not serving)`, `gRPC DEADLINE_EXCEEDED (no reply within the 2.0 s RPC deadline)`, or `gRPC <code>`). A refused duplicate and an exception from the `active_jobs` callback are reported the same way; in the latter case that heartbeat is skipped rather than sent with a guessed load. Recovery is logged once. `WORKER_HEARTBEAT_ENABLED=false` creates no sender.

**Graceful draining sequence** (`stop_worker_server`):

1. `begin_shutdown`: `Health` → `NOT_SERVING`, new `Predict` → `UNAVAILABLE`.
2. `heartbeat.drain()`: the periodic loop is cancelled and one final heartbeat is sent with capacity 0 and the current `active_jobs`; the registry then shows DRAINING, so `WorkerSelector` (section 14.3) no longer chooses it for new work. Best effort, bounded by the deadline.
3. In-flight `Predict` calls drain (up to `WORKER_SHUTDOWN_GRACE_SECONDS`), gRPC stops, the batcher closes (section 12.4).
4. `heartbeat.close()` closes the channel (also on every error path).

No further heartbeats follow the DRAINING one, so the record goes UNRESPONSIVE 10 s later and expires 30 s after it.

### 13.6 Failures

| Situation | Worker | Registry |
|---|---|---|
| WorkerManager down or unreachable | keeps starting and serving; heartbeats fail, are retried every 3 s and logged with throttling | records go UNRESPONSIVE after 10 s and expire after 30 s; nothing is discoverable until the manager is back, then each worker re-registers within one heartbeat |
| Redis down (manager running) | same as above (the manager answers `UNAVAILABLE` within about `REDIS_TIMEOUT_SECONDS`) | no writes; existing records age out the same way |
| Worker crashes | — | no DRAINING stage: HEALTHY → UNRESPONSIVE 10 s after the last heartbeat → gone after 30 s |
| Worker restarts on the same port | new worker ID | the new ID's first heartbeat replaces the old record at once (takeover) |
| Worker shuts down gracefully | final heartbeat with capacity 0 | DRAINING → UNRESPONSIVE → gone |
| Manager shuts down gracefully | as "manager down" | heartbeats in progress are completed or answered `UNAVAILABLE` |

On Windows, a connection to a closed local port takes about 2 s to be refused, about the same as the heartbeat deadline, so a stopped manager can appear in worker logs as either `UNAVAILABLE` or `DEADLINE_EXCEEDED`.

### 13.7 Limitations

- **Single point of failure:** discovery depends on the WorkerManager. It is stateless (a restart restores the registry within one heartbeat), and a second instance is safe because the heartbeat script is atomic, but only one runs. Outside Compose and Kubernetes, which restart a crashed container, nothing starts or monitors it automatically. What the scheduler does during an outage is described in 14.12.
- **No authentication:** plaintext gRPC; anything that can reach the manager port can register, update or replace workers. It listens on `127.0.0.1` by default.
- **Takeover trusts the reported address.** Two misconfigured live workers reporting the same address replace each other's record on every heartbeat (each takeover is logged).
- **No Redis Cluster:** the heartbeat script derives other workers' key names inside Lua, which Redis Cluster does not allow; fine for the single Redis used here.
- **Long drains show UNRESPONSIVE:** with the default 10 s shutdown grace equal to the 10 s healthy timeout, a worker still finishing calls after 10 s appears UNRESPONSIVE until it exits. Either way `WorkerSelector` does not choose it.
- **A slow manager delays worker shutdown** by up to the 2 s deadline, because the DRAINING heartbeat precedes the drain.
- **Timing is not cross-checked:** the manager validates its interval and timeout, and the worker its interval and deadline, but neither checks that the worker's interval suits the manager's timeout. Both normally read the same `.env`.
- **Wildcard manager binding is not supported:** workers dial `WORKER_MANAGER_HOST` as given, so binding the manager to `0.0.0.0` would make workers dial `0.0.0.0`.
- **A hung inference thread is not detected:** the event loop keeps sending heartbeats, so the worker stays HEALTHY; only `active_jobs` staying high shows it.
- **Heartbeats are 3 s snapshots:** short bursts between two heartbeats are not visible in `active_jobs`.
- The manager and the inference worker import `app.workers.maintenance` for `install_stop_handlers`, which also imports the Redis and RabbitMQ client libraries; the inference worker never connects to them, and the manager connects only to Redis.

## 14. Remote inference path (M4.5)

### 14.1 Status

**Implemented and running in the separate scheduler process (M4.5e).**

- Implemented (M4.5a–d: commits `d052f19`, `a15c3a8`, `1e4691d`, `3a460d9`, `f158d29`): the torch-free `Classifier` protocol and `JobProcessor` (M4.5a), the async gRPC `InferenceClient` (M4.5b), `WorkerSelector` (M4.5c), `InferenceClientPool`, `RemoteClassifier` and `RemoteSlot` with failover (M4.5d1), and reserving a worker before claiming a job (M4.5d2). Each has unit tests with fakes.
- Implemented (M4.5e): the torch-free consumer module `app/workers/job_consumer.py`, and the scheduler process `python -m app.workers.scheduler` with `create_scheduler`, reconnects, graceful shutdown (`SCHEDULER_SHUTDOWN_GRACE_SECONDS`) and ordered cleanup (section 14.9), with unit tests in `tests/test_job_consumer.py` and `tests/test_scheduler.py`.
- Verified with live in-process integration tests (M4.5d3 and M4.5e, `tests/test_remote_pipeline_integration.py`, sections 14.7 and 14.10): real Redis, real RabbitMQ, real gRPC servers and clients, the real consumer loop and the real WorkerManager, with fake predictors instead of MobileNetV2, all inside one test process; two of the tests go through `run_scheduler` and the real `create_scheduler()` factory.
- Verified as separate processes with the real model (M4.5e, section 14.10): API, scheduler, WorkerManager and a real MobileNetV2 gRPC worker as four OS processes, in an isolated RabbitMQ vhost and Redis DB 15.
- `python -m app.workers.inference_worker` still builds the local path (`LocalClassifier` around its own model); run either it or the scheduler against a job queue.
- Monitoring is partial (M4): the gRPC inference workers and the scheduler export Prometheus metrics, scraped by the optional Prometheus container (section 6); there is no alerting or dashboard, and the API, WorkerManager and maintenance have no metrics.
- Not implemented: environment settings for the selector and the client (code defaults), automatic scaling of the schedulers, production deployment. Since M5B3 the scheduler also runs as three replicas in a single-node Kind cluster (`k8s/README.md`). Since M5B4, KEDA is configured there to scale the inference workers between 1 and 2 on queue depth (section 7); a live 1 → 2 → 1 scale-up and scale-down was demonstrated on a GitHub-hosted Kind cluster (run `52141151242`, section 7), not in the laptop's cluster.

### 14.2 Request-to-result flow

```text
POST /v1/jobs ─▶ save image ─▶ Redis QUEUED ─▶ publish + confirm ─▶ RabbitMQ main queue
                                                                          │
scheduler: job_consumer.consume (prefetch 1) ◀────────────────────────────┘
  └─▶ JobProcessor.process
        1. validate the message
        2. RemoteClassifier.acquire() ── WorkerSelector ── registry (list_healthy)
              None ─▶ DELAY (no claim)          registry down ─▶ REQUEUE (no claim)
        3. JobStore.claim (attempt +1, 30 s lease) + LeaseHeartbeat
        4. read image
        5. RemoteSlot.classify ─▶ InferenceClient ─ gRPC Predict ─▶ worker
                                                     (InferenceGrpcServicer ─▶ DynamicBatcher ─▶ predict_batch)
           the worker's reservation is released as soon as the call returns
        6. JobStore.complete (COMPLETED + predictions) ─▶ delete image
        7. slot.release() in finally (idempotent safety cleanup, usually a no-op) ─▶ ACK
GET /v1/jobs/{job_id} ─▶ Redis ─▶ COMPLETED + predictions
```

The gRPC worker never reads or writes Redis or RabbitMQ. All job state (claim, lease, attempts, result, failure) stays with `JobProcessor`, exactly as on the local path; only the place where inference runs changes.

### 14.3 Protocols and worker selection

- `Classifier` (`app/services/classifier.py`): `async classify(image_bytes, *, job_id) -> Sequence[LabeledScore]`. `JobProcessor` depends only on this protocol, so `app/workers/job_processor.py` imports no torch, torchvision, PIL or FastAPI. `LocalClassifier` wraps a blocking predictor (the RabbitMQ worker's `InferenceService`) and runs it with `asyncio.to_thread`; it is the path the RabbitMQ worker still uses.
- `ClassifierSlot` (`classify`, `release`) and `PreClaimClassifier` (adds `async acquire() -> ClassifierSlot | None`), a `runtime_checkable` protocol that `JobProcessor` checks on each message. `RemoteClassifier` implements it; `LocalClassifier` does not, so the local path is unchanged.
- `WorkerSelector` (`app/services/worker_selector.py`) chooses among HEALTHY workers only (fresh heartbeat, capacity above 0), skips excluded workers and full ones, and estimates each worker's load as `max(reported active_jobs, this process's in-flight calls)` against `limit = min(capacity, per_worker_limit)` (default 8). It picks the lowest `load / limit`, then the lowest load; among workers that tie on both it chooses at random (M5B1). A single least-loaded worker is chosen without a draw, and a more loaded worker is never chosen over a less loaded one. Each `WorkerSelector` has its own `random.Random`, seeded by the operating system, so scheduler processes draw independently; the tied workers are sorted by ID before the draw, so with a given random source the result does not depend on the registry's order. Before M5B1 ties went to the lowest worker ID. `max` instead of a sum avoids counting this process's calls twice (they are already in the reported value). The registry is read at most once per `registry_cache_seconds` (default 1.0 s). `reserve()` returns a `Reservation` that counts one in-flight call until released (idempotent); `total_in_flight` is the sum of open reservations. No eligible worker gives None; a registry outage raises `WorkerRegistryUnavailableError`.

### 14.4 gRPC client and error mapping

`InferenceClient` (`app/services/inference_client.py`) calls one worker's `Predict`. It opens its channel lazily with the worker's message limits, uses a 30 s deadline by default, rejects empty or oversized images before sending, and checks the reply (same `job_id`, at least one prediction, non-empty labels, scores within 0..1).

| Outcome | Raised | `retry_elsewhere` | What `JobProcessor` does |
|---|---|---|---|
| `INVALID_ARGUMENT`, empty or oversized image | `InvalidImageError` | – | permanent failure: FAILED, message to the DLQ |
| `UNAVAILABLE`, `CANCELLED`, client closed | `WorkerUnavailableError` | yes | `RemoteSlot` fails over to another worker within the same attempt |
| `RESOURCE_EXHAUSTED` | `WorkerOverloadedError` | yes | same as above |
| `DEADLINE_EXCEEDED` | `InferenceTimeoutError` | no | temporary failure: attempt counted, retried after the delay (FAILED after the last attempt) |
| `INTERNAL`, other codes, malformed reply | `RemoteInferenceError` | no | same as above |

`retry_elsewhere` means the worker most likely never ran the inference, so trying another worker at once is cheap. A whole-batch failure on the worker is reported as `INTERNAL`, so it uses an attempt and a batch that always fails still reaches the DLQ.

**Connection timeout (T2).** Opening the connection is limited separately from the call. Each connection attempt (TCP connect plus the worker's HTTP/2 SETTINGS frame) may take at most `connect_timeout_ms`, by default `DEFAULT_CONNECT_TIMEOUT_MS = 5000` (5 s). The client passes it to its channel as `grpc.min_reconnect_backoff_ms`, the option gRPC core uses as its minimum connect timeout despite its name (`grpc_connect_timeout_options` in `app/core/grpc_options.py`). The reconnect backoff options stay at gRPC's defaults. Without the option gRPC waits 20 s; measured with grpcio 1.86.1, a call to an address that never answers failed after 20.02 s by default and after 3.02 s with the option set to 3000.

- **Separate from the 30 s deadline:** the connection timeout only limits setting up the connection. A call on a connected worker still has the full 30 s for the inference, and the deadline's handling is unchanged (`DEADLINE_EXCEEDED` → `InferenceTimeoutError`, no failover).
- **Fails over, without duplicates:** a connection attempt that runs out of time fails with `UNAVAILABLE` → `WorkerUnavailableError`, so `RemoteSlot` fails over within the same attempt. The request never reached a worker, so nothing was computed twice, and the claim, lease and ACK rules are unchanged.
- **Configuration:** a constructor argument of `InferenceClient` (a whole number of milliseconds, 1 to 2³¹−1; zero, negative, boolean, float and other values raise `ValueError`). `InferenceClient.from_settings` and `InferenceClientPool.from_settings`, which the scheduler uses, take the default. There is no environment variable.
- **Verified locally:** tests use a local TCP server that accepts connections but never answers.
  - `test_unanswered_connection_fails_over_after_the_default_connect_timeout`: `WorkerUnavailableError` after about 5 s (measured 5.0 s), and a second call on the failed connection fails at once.
  - `test_custom_connect_timeout_is_applied_by_grpc`: a 2000 ms setting fails after about 2 s.
  - `test_job_on_an_unanswered_worker_address_fails_over_and_completes_on_attempt_one`: a real `JobProcessor`, `RemoteClassifier` and `WorkerSelector` with the scheduler's client pool; the job on the silent worker completes on attempt 1 on the other worker after about 5.1 s.
  - Further tests check the channel options and the validation.
- **Verified in containers:** M3 Compose fault drill run #5 (`52106235593`, application commit `0fb9d7e`, 14.12) confirmed that a killed Docker worker container behaves like the silent test server. The one call that opened a new connection to the dead worker failed over after 5.003 s (20.003 s in run #4, before T2); the other 41 after-kill calls failed over within about 1 ms.

### 14.5 Client pool, slots and failover

- `InferenceClientPool` keeps one reused `InferenceClient` per worker address. Clients are never pruned while the process runs; `close()` closes them all together at shutdown, after in-flight work has finished.
- `RemoteClassifier.acquire()` reserves the least-loaded worker and returns a `RemoteSlot` (or None). `RemoteSlot.classify` calls that worker. On `WorkerUnavailableError`/`WorkerOverloadedError` it releases that worker, reserves another one excluding every worker already tried, and calls it: at most 2 worker calls per job attempt. If no other worker is free, or the registry is down, the last worker error is raised. Any other error is raised at once, without failover.
- Failover writes nothing to Redis, so the job's attempt count does not change.
- Each reservation is released as its call ends, on success, error or cancellation; `release()` is idempotent, and a slot released while a failover was reserving a new worker releases that one too.

### 14.6 Reserving a worker before claiming the job

For a `PreClaimClassifier`, `JobProcessor.process` reserves a worker *before* calling `JobStore.claim`:

- No eligible worker: DELAY `busy_delay_ms` (production default 5000 ms, `JOB_BUSY_DELAY_MS`). The job is not claimed and no attempt is counted; the confirmed copy waits in the delay queue and is processed again afterwards.
- Worker registry unavailable: REQUEUE "worker registry unavailable" after the 5 s store-unavailable delay, also without claiming.
- A slot was reserved: the job is claimed as before. If the claim is not CLAIMED (BUSY, FINISHED, MISSING, EXHAUSTED) the existing decision is returned. Otherwise the lease heartbeat runs, the image is read, and the slot classifies it. The slot is released in a `finally` on every outcome, including cancellation.

The claim, lease, heartbeat, retry delays (production defaults 5 s, then 15 s), three attempts, DLQ and ACK-after-persistence rules are the ones of section 4; nothing in them changed. Reserving first means a job is never claimed (and never uses an attempt) when no worker could run it.

### 14.7 Live in-process integration tests (M4.5d3)

`tests/test_remote_pipeline_integration.py` runs the remote path against real infrastructure: real Redis, real RabbitMQ, real gRPC inference worker servers (`InferenceGrpcServicer` + `DynamicBatcher`) and the real gRPC client, the real `consume()` loop, and, in the main test, the real WorkerManager and heartbeat senders. Predictors are fakes, so no model weights are loaded, and everything runs inside the test process. These are therefore not real-model or separate-process verification.

Isolation and safety (test-only settings, not production defaults):

- Redis DB 15, a unique registry key prefix per test, and a unique RabbitMQ topology (`ml.jobs.test.pipeline.<hex>`) that is deleted afterwards; nothing is flushed.
- Shortened delays for the test topology only: retries after 300 ms and 900 ms, and a 300 ms no-worker delay (production defaults: 5000/15000 ms and 5000 ms).
- Two more test-only overrides: the selector uses `registry_cache_seconds=0`, so every selection reads the registry (production default 1.0 s), and the client pool uses a 10 s timeout (production default 30 s).
- One shared event loop for all gRPC objects (avoids a grpcio problem on Windows with many short-lived loops).
- A separate 10 s Redis client for the test's own checks and cleanup; the pipeline's clients keep the production 2 s timeout, which the tests assert.
- Job IDs chosen before the POST, so cleanup can delete the exact key even if the submission fails; failure-safe cleanup that never hides a test failure; a 60 s stack dump if a test hangs; automatic skip when Redis or RabbitMQ is unreachable.

| Test | What it proves |
|---|---|
| `test_scaffolding_builds_an_isolated_pipeline_and_cleans_up` | The environment uses DB 15 and its own topology, a reservation is released, the real `consume()` declares the test topology, and no registry key, main queue or open worker port is left afterwards. |
| `test_api_job_is_classified_by_a_registered_remote_worker` | `POST /v1/jobs` → RabbitMQ → `consume()` → a worker registered through the real WorkerManager by its real heartbeat sender → gRPC → Redis → `GET`: COMPLETED on attempt 1 with the worker's predictions, message ACKed, no reservations left, image deleted, queues empty. |
| `test_remote_worker_failure_fails_over_without_retrying_job` | A worker whose server is stopped but whose registry record is still HEALTHY fails with `WorkerUnavailableError`; the job fails over to the second worker and completes on attempt 1. |
| `test_job_waits_unclaimed_without_workers_then_completes_on_attempt_one` | With no worker, the job cycles through the real delay queue unclaimed (QUEUED, 0 attempts, `claim` never called); once a worker registers, it completes on attempt 1 with exactly one claim. |
| `test_remote_internal_error_is_retried_as_a_new_attempt_not_failed_over` | A whole-batch failure (gRPC `INTERNAL`) is counted as attempt 1, the job goes back to QUEUED and through the retry delay queue, it is not failed over although a second healthy worker exists, and it completes on attempt 2. |

Recorded results: each of the four scenario tests passed 5 consecutive runs on its own, the five-test file passed its last 5 consecutive runs, and the full suite passed with 849 tests. Earlier runs, before the test-only reliability fixes above, failed when a Redis call took longer than the 2 s client timeout (the local Redis container showed stalls of about 2 s); one earlier solo run also hung without output, and its cause was not found. These runs check correctness against real Redis, RabbitMQ and gRPC; they make no performance claims.

### 14.8 Torch-free consumer (M4.5e)

The consumer loop (`consume`, `handle_delivery`, `publish_delayed_copy`, the `Delivery`/`MessageProcessor`/`DelayedPublisher` protocols, `PREFETCH_COUNT`, `RECONNECT_DELAY_SECONDS`) moved without changes from `inference_worker.py` to `app/workers/job_consumer.py`. That module imports aio-pika, the settings, the queue helpers and `JobProcessor`'s `Action`/`Decision`, but no torch, torchvision, PIL, numpy or FastAPI (a subprocess test checks this). `inference_worker` re-exports the moved names (`inference_worker.consume is job_consumer.consume`), and its `run_worker` still calls `consume(config, processor)` without a stop event, so the local worker behaves exactly as before.

The only addition is an optional keyword-only `stop` event. Without it the loop is the plain `async for` of M2–M4.4. With it, `consume_until_stopped` waits for either the next message or the stop event, never cancels a message that is being handled, and checks the stop event only between messages: a message that arrives as the stop event is set is NACKed with requeue, unprocessed, and messages buffered by the prefetch are returned by aio-pika when the iterator closes.

### 14.9 Scheduler process (M4.5e)

**Responsibilities.** `python -m app.workers.scheduler` consumes the job queue, reserves a registered worker for each job, claims and classifies it on that worker over gRPC, stores the result and acknowledges the message, with all the rules of section 4 (claim, lease and heartbeat, three attempts, delays, DLQ, ACK after persistence). It never loads the model: its process imports no torch, torchvision, PIL or FastAPI, which a subprocess test checks and which the separate-process run confirmed by Windows process-module inspection (section 14.10).

**Construction.** `create_scheduler(config)` first validates the lease timing (`HeartbeatTiming`) and the registry timing (`RegistrySettings.from_settings`), then builds `JobStore` (Redis), `WorkerRegistry` (the same Redis keys the WorkerManager writes, no prefix), `WorkerSelector` (code defaults: at most 8 calls per worker, registry read at most once per second), `InferenceClientPool` (30 s call deadline), `RemoteClassifier` (at most 2 worker calls per attempt) and `JobProcessor` with the job settings. Nothing connects until first use. Tests pass a `registry_factory` to use a key prefix.

**Run loop.** `run_scheduler` runs the shared consumer with the scheduler's stop event. If the RabbitMQ connection fails or ends, it logs the reason and reconnects after 5 s; a queue whose arguments do not match (`JobTopologyMismatchError`) is logged as an error and retried the same way. Invalid lease, registry or shutdown settings stop startup with `Scheduler failed to start: …` and exit code 1.

**Graceful shutdown.** SIGINT (Ctrl+C) or SIGTERM sets the stop event (`install_stop_handlers` from the maintenance process; on Windows a plain `signal.signal` handler). Then:

1. The consumer takes no new message (14.8).
2. A job already being handled may finish for up to `SCHEDULER_SHUTDOWN_GRACE_SECONDS` (default 35 s: the 30 s gRPC call deadline plus a margin). A job that finishes in time is stored and then ACKed as usual.
3. If the grace period expires, the consumer is cancelled. The unfinished job is **never ACKed** (the ACK is sent only after the result is stored), so RabbitMQ redelivers it when the connection closes; the next delivery sees the job's lease as BUSY until it expires (30 s) and then claims it as a new attempt.
4. Closing the RabbitMQ consumer sends `basic.cancel` and waits for the broker's reply. If the broker keeps the connection open but stops answering, that wait would otherwise last until aiormq's heartbeat detection (about 3 minutes). The scheduler therefore gives a cancelled consumer a fixed 5 s cleanup window (`CANCEL_CLEANUP_SECONDS`, a code constant) and then cancels it a second time; the connection close then waits at most about 2 s for its reader. Shutdown thus ends at most about 7 s after the grace period.
5. Only after the consumer has fully stopped, the gRPC client pool, the registry's Redis client and the job store's Redis client are closed, in that order; a failing close is logged and the others still run. Then the scheduler logs `Scheduler stopped.` and the signal handlers are restored.

An idle scheduler stops at once (no grace wait). A second Ctrl+C has no effect; there is no forced stop. Cancelling the scheduler task from outside still stops the consumer and closes everything.

**Startup** (after Redis, RabbitMQ and the API; each in its own terminal; not together with `app.workers.inference_worker`):

```cmd
python -m app.workers.worker_manager
python -m app.workers.inference_server
python -m app.workers.scheduler
```

The scheduler must use the same `REDIS_HOST`/`REDIS_DB` as the WorkerManager (it reads the registry from Redis) and the API's `IMAGE_STORAGE_DIR` (it reads the job images). Further gRPC workers can be started on other ports (`WORKER_GRPC_PORT`).

### 14.10 Verification of the scheduler (M4.5e)

Two kinds of evidence, kept separate:

**Live in-process integration (e4, fake predictors).** Two tests in `tests/test_remote_pipeline_integration.py` run `run_scheduler` with the components from the real `create_scheduler()` factory; only the registry factory differs (same client and settings, plus the test's key prefix). Real Redis DB 15, a unique RabbitMQ test topology, real gRPC workers with the real `DynamicBatcher`, and fake predictors, so **no real-model inference**. A spy on `aio_pika.IncomingMessage.ack` records the job's Redis status at the moment of each ACK.

| Test | What it proves |
|---|---|
| `test_api_job_completes_through_the_real_scheduler_factory` | With a worker registered through the real WorkerManager: COMPLETED on attempt 1 with the worker's predictions; the scheduler runs on the factory's `WorkerSelector`, `RemoteClassifier` and `InferenceClientPool` with production defaults (selector settings, 30 s deadline, 2 tries, 2 s Redis timeouts); the only ACK happened while Redis said COMPLETED; image deleted; no reservation or call left; on shutdown the consumer ended before the pool, registry and store closed, in that order; no queue, consumer, registry key or job key left. |
| `test_scheduler_stop_during_a_remote_call_lets_the_job_finish_and_ack_before_closing` | Stop while the worker holds the call: the drain is logged, the job is still PROCESSING and un-ACKed; once the call is released it completes on attempt 1, is ACKed after it is stored, and only then are the resources closed. |

Both passed 5 consecutive runs on their own and the seven-test file 5 consecutive runs; the full suite passed with 922 tests. Failover, no worker and `INTERNAL` retries are covered by the M4.5d3 tests (14.7), which use the same classes the factory builds (with `registry_cache_seconds=0`).

**Separate-process verification (e5, real model).** On 2026-12-24 the API, the scheduler, the WorkerManager and one real MobileNetV2 gRPC inference worker ran as four separate OS processes (`app.workers.inference_worker` not running), against a temporary RabbitMQ vhost with its own user, Redis DB 15, an isolated image folder and separate ports, with production retry, lease and timeout settings.

- The worker registered HEALTHY through the WorkerManager; the scheduler was the only consumer of the isolated queue.
- A job submitted through `POST /v1/jobs` was COMPLETED on attempt 1 and its image deleted; its five predictions were identical (labels and scores) to `POST /v1/predict` on the same bytes, which runs the API's own model.
- RabbitMQ counted one publish, one delivery, no redelivery and one ACK, with nothing ready or unacknowledged; the stored-then-ACK moment itself was checked by the e4 ACK spy, not across processes.
- Windows process-module inspection: no torch DLL among the scheduler's 50 loaded modules (and none in the WorkerManager); the inference worker, as positive control, had `torch_cpu.dll`, `c10.dll`, `torch_python.dll` and other torch modules loaded. A one-off working-set snapshot of the scheduler was about 50 MB; no comparison was made.
- Ctrl+C on the idle scheduler: `Scheduler stopped.` within about 1.2 s, exit code 0, no consumer left. Ctrl+C while a second job was PROCESSING: drain logged, the job completed on attempt 1, then the scheduler stopped (exit code 0); no redelivery.
- The test launcher had to clear Windows' inherited "ignore Ctrl+C" setting for its child processes; the first scheduler, started before that, ignored Ctrl+C. A process started from a normal terminal is not affected.
- Afterwards the temporary vhost and user were deleted, the test job keys deleted by name and the registry keys expired (DB 15 empty, nothing flushed); the development vhost and its existing DLQ message were untouched.

These are functional checks; no latency, throughput or memory comparison was measured.

### 14.11 Limitations

- One job at a time per scheduler (prefetch 1, sequential handling). Several scheduler processes can run in parallel against one queue, but nothing starts or stops them automatically.
- Run either the local worker or the scheduler against a job queue, not both.
- The scheduler and the API must share `IMAGE_STORAGE_DIR` (same machine); gRPC workers do not need it.
- The selector, client deadline and failover bound have no environment settings (code defaults, 14.9).
- No forced stop on a second Ctrl+C; with an unresponsive broker, shutdown can take up to about 7 s longer than the grace period (14.9).
- Automated Windows launchers must clear the inherited "ignore Ctrl+C" setting for child processes, or Ctrl+C is ignored.
- The live Redis test `test_live_heartbeat_keeps_lease_through_inference_longer_than_the_lease` has failed intermittently in some runs (for example its `redis_now < renewed_expiry` check) and passed in others; the cause is not known and is under observation.
- While no worker is available, every message (including duplicates of already finished jobs) cycles unclaimed through the 5 s delay queue until a worker returns. This was accepted for M4.5; no extra Redis script was added to avoid it.
- Reservations are counted per process. Several scheduler processes would see each other's load only through the workers' reported `active_jobs` (up to one heartbeat interval plus the 1 s cache old), so together they could briefly exceed a worker's `per_worker_limit`; the worker's own `max_concurrent_rpcs` limit (`RESOURCE_EXHAUSTED`, then failover) still applies.
- Equally loaded workers are spread at random, not balanced (M5B1). Ranking by load is unchanged; only workers that tie for the lowest load are drawn at random. Before M5B1 the deterministic worker-ID tie-break sent every tied job to the worker whose ID sorts first: in the P6 run with two workers and two schedulers, worker 1 processed all 8 jobs and worker 2 none. The most likely reason, inferred from the code and the outcome (the registry values at each choice were not captured), is that each scheduler has `prefetch=1`, so its own in-flight count is 0 when it chooses, and the workers' reported `active_jobs` come from 3 s heartbeats, slower than these sub-second jobs. The random draw should let every idle worker receive jobs, but the split is random (short runs on one worker can happen) and schedulers still see each other's calls only through heartbeats, so it is not live-load balancing. It is verified by unit tests only; the P6 run has not been repeated with it.
- A worker that died still looks HEALTHY for 7–10 s, until its heartbeat times out (10 s), and a scheduler can choose it for up to about 11 s because of the 1 s registry cache; calls to it fail over (14.5, 14.12).
- At-least-once delivery is unchanged: a duplicate message or a takeover after lease expiry can run inference again on some worker; the atomic claim and lease token still prevent a second result.
- A remote call is bounded by the 30 s client deadline, inside the lease that the heartbeat keeps renewing.
- gRPC is plaintext without authentication (sections 12.6 and 13.7).

### 14.12 Fault tolerance on the remote path (M3)

**Relation to the reference PDF.** The PDF's request flow matches this implementation: its Job Scheduler consumes the message from RabbitMQ without acknowledging it yet, selects a healthy worker from the Worker Manager registry and sends the payload over gRPC. Its Fault Tolerance module and MTTR definition, however, describe a different model, which conflicts with that flow:

- RabbitMQ holds unacknowledged messages until the *worker* confirms result persistence;
- if a worker crashes, the broker re-queues its jobs to surviving workers;
- MTTR is controlled by the heartbeat timeout and the RabbitMQ consumer acknowledgement timeout.

Here, as in the PDF's request flow, the **scheduler** consumes the RabbitMQ message (prefetch 1) and holds it unacknowledged while it calls an inference worker over gRPC. The inference workers never connect to RabbitMQ or Redis. So an inference-worker crash does not make RabbitMQ requeue anything, and RabbitMQ's `consumer_timeout` does not determine how quickly such a crash is recovered. Recovery is split across two mechanisms:

- **RabbitMQ redelivery** recovers scheduler crashes;
- **gRPC failover** inside the scheduler recovers inference-worker crashes.

| Failure | What recovers the job | Effect on the job |
|---|---|---|
| Scheduler process crashes or is killed while it holds a message | RabbitMQ: the connection closes, so the unacknowledged message is requeued and delivered to another scheduler. The new delivery is BUSY while the dead scheduler's 30 s Redis lease is still valid (5 s delays), then claims the job as the next attempt (4.8). | next attempt, about 30–35 s later |
| Inference worker dies during a call (its connections close) | gRPC failover inside the scheduler: the call fails with `UNAVAILABLE` → `WorkerUnavailableError`, and `RemoteSlot` calls one other HEALTHY worker within the **same attempt** (at most 2 calls, 14.5). RabbitMQ is not involved: the scheduler still holds the message and ACKs it after the result is stored. | same attempt, no redelivery |
| Inference worker hangs or its host stops answering without closing the connection | The call ends at the 30 s client deadline (no gRPC keepalive is configured) → `InferenceTimeoutError`, which does **not** fail over. It is a temporary error: attempt counted, retried after 5 s, then 15 s. | next attempt |

**Heartbeat detection window.** Workers send a heartbeat every 3 s (`WORKER_HEARTBEAT_INTERVAL_SECONDS`), and a worker is UNRESPONSIVE once its last heartbeat is more than 10 s old (`WORKER_HEARTBEAT_TIMEOUT_SECONDS`, 13.1). A worker that dies just after a heartbeat therefore still appears HEALTHY for 7–10 s after its death. A scheduler reads the registry at most once per second (`registry_cache_seconds`), so it can choose the dead worker for up to about 11 s. Its record disappears 30 s after the last heartbeat. In the M4.4 real-stack check, a force-killed fake worker became UNRESPONSIVE 8.2 s after the kill. During that window:

- if the dead worker's port is closed, a call to it fails at once with `UNAVAILABLE` and fails over to another HEALTHY worker in the same attempt. On Windows, refusing a connection to a closed local port takes about 2 s (13.6);
- if the dead worker's address does not answer at all, a new call to it does not fail at once: it waits until the client's connection attempt runs out of time, then fails with `UNAVAILABLE` and fails over. Since T2 the client gives up after 5 s (14.4); before T2, gRPC's default of 20 s applied. In Compose fault drill run #4 (below, before T2), calls that chose a just-killed worker waited 20 s before they failed over, and both schedulers processed nothing meanwhile. The 20 s matches gRPC's default connect timeout. Why the killed container's address did not answer at all, rather than refusing the connection, has not been confirmed. The 5 s limit is verified with a local server that never answers and, against a killed container, in drill run #5 (below): that run's one new connection attempt to the dead worker failed over after 5.003 s;
- if no other eligible worker exists, or the second call also fails, the last error is raised: the attempt is counted and retried after 5 s, then 15 s. A job can end FAILED only if all 3 attempts fail. Once the worker is UNRESPONSIVE it is no longer chosen, and with no worker left the message is delayed **without** claiming (no attempt used, 14.6);
- a hung inference thread is not detected at all: the worker's event loop keeps sending heartbeats, so it stays HEALTHY (13.7).

**WorkerManager: a single point of failure.** Only the WorkerManager writes worker records (13.4), and only one instance runs: one Compose service, a one-replica Kubernetes Deployment. While it is down or unreachable:

1. The workers keep running and finish their calls. Their heartbeats fail, are retried every 3 s and are logged with throttling (13.5).
2. 10 s after each worker's last heartbeat, the selector no longer sees it as HEALTHY; after 30 s its record expires.
3. Once no HEALTHY worker is left, every new delivery is delayed by 5 s **without** claiming the job (no attempt used), again and again, so the backlog waits in RabbitMQ. Calls already running are unaffected, because the scheduler dials the worker address directly; but failover finds no other worker.
4. When the manager is back, each worker re-registers with its next heartbeat (within 3 s). Dispatch resumes up to about 5 s after that, because waiting messages come back from the delay queue only after their 5 s delay, plus up to 1 s for the selector cache.

A Redis outage looks different: the registry read itself fails, so the message is requeued after 5 s, also without claiming (14.6). The manager keeps no state of its own, and a second instance would be safe because the heartbeat script is atomic (13.3), but none is configured. Compose (`restart: unless-stopped`) and Kubernetes (kubelet, liveness probe) restart a crashed manager container. Discovery is still interrupted until it is back, and that restart path has not been tested.

**RabbitMQ consumer timeout.** RabbitMQ closes a consumer's channel when a delivery stays unacknowledged longer than `consumer_timeout`. The project does not set it: `rabbitmq.conf` (and its copy in `k8s/rabbitmq.yaml`) contains only the memory watermark, and no queue sets `x-consumer-timeout`. Checked read-only on the running Compose broker (RabbitMQ 4.4.2) on 2026-12-26:

- the effective value is **1,800,000 ms (30 minutes)**, RabbitMQ's built-in default;
- `/etc/rabbitmq/` contains no `consumer_timeout` line;
- the vhost `/` has no policies or operator policies.

The Kind broker uses the same image version and the same configuration file, so it should have the same value, but it was not checked live. Implications:

- **Normal operation never reaches it.** A scheduler holds a message for one job only. That is bounded by the 30 s gRPC deadline per call (at most 2 calls), short Redis operations and at most a 15 s fallback sleep: minutes at most, not 30.
- **It applies only to a scheduler that keeps its connection alive but never finishes a delivery.** RabbitMQ then closes the channel and requeues the message for another consumer. The stuck scheduler's late ACK cannot be delivered on the closed channel, and its Redis writes are still checked against the lease token. The scheduler's consume loop ends with the channel and reconnects after 5 s (14.9). This path is not tested.
- **The local worker's processing cap (4.8) depends on it.** A local worker stuck in inference keeps its message until it returns, dies or reaches this 30-minute timeout, unless the maintenance process republishes the job first (4.10).
- **A crashed or killed process does not wait for it:** its connection closes, and RabbitMQ requeues the message at once.

**Verification status.** The live in-process tests in `tests/test_remote_pipeline_integration.py` use real Redis, RabbitMQ and gRPC servers with fake predictors. They cover:

- a worker stopped abruptly during an active `Predict`: failover in the same attempt, and the dead worker's late result ignored;
- a consumer stopped while holding a job: redelivery to a second consumer, BUSY until the 30 s lease expires, then completed on attempt 2;
- a malformed message and a missing image: each dead-lettered once.

**Container fault drill (the PDF's `docker kill` check).** The manual GitHub Actions workflow `.github/workflows/m3-compose-fault-drill.yml` runs the real Docker Compose stack: real MobileNetV2 workers, two inference workers and two schedulers. It ran on a GitHub-hosted `ubuntu-24.04` runner (4 vCPUs) because the 8 GB laptop cannot run it. It has passed twice. Run #4, `52096571124` (2026-12-27), tested the code from before T2 and **passed** every check; its results follow and are kept as recorded. Run #5, which tested T2, is described after them.

- **Commits:** the workflow commit was `08fc5f0` (`08fc5f08298268bea8a93a7f859798aea00c7a77`). The application commit tested was `8492793` (`84927932bf9ac5b4552871d5fcb01be5f7741b44`): the workflow checks out and verifies that exact commit and builds both images from it.
- **Before the drill:** the 11 live integration tests above passed in the runner (0 failed, 0 skipped).
- **Inference worker killed during active inference:**
  - 120 of 120 jobs COMPLETED on attempt 1; 0 FAILED; DLQ 0; the killed container exited with 137 and was not restarted.
  - 2 calls running at the moment of death failed over in the same attempt. A failover counts as running at the moment of death when its job started before Docker's recorded exit time and it failed over at or after the kill command.
  - 2 later calls chose the dead worker and waited about 20 s (20.003 s) before failing over (see the heartbeat detection window above). This was before T2.
- **Scheduler killed while holding a claimed job:**
  - Both workers were paused for 1.74 s so that the job stayed claimed. The drill then proved that scheduler 2 held exactly one unacknowledged message and that the job was PROCESSING on attempt 1 with a lease, and killed scheduler 2 (exit 137, not restarted).
  - RabbitMQ redelivered the message to scheduler 1, which logged it as BUSY 6 times while the lease was valid, started attempt 2 1.8 s after the lease expired, and completed it 30.4 s after the kill.
  - All 6 jobs of the phase COMPLETED; only the held job used a second attempt; DLQ 0; no scheduler reported a missing worker or registry during the pause.
- **Dead-lettering:**
  - A missing-image job ended FAILED on attempt 1 without retries.
  - A malformed message was rejected without creating a Redis record.
  - The DLQ then held exactly these 2 messages, each with one RabbitMQ `x-death` entry with reason `rejected`.

Not covered by the drill (runs #4 and #5): broker or Redis restarts, a WorkerManager crash, autoscaling and performance. The full results are in the README section "Verified end-to-end behaviour (M3 Compose fault drill)".

**Run #5: the T2 connection timeout verified in containers.** Run `52106235593` (2026-12-27) **passed** every check.

- **Commits:** the workflow commit was `7e2e43a` (`7e2e43a0f33fbd77408436bd5f8928279628ad99`). It has run #4's checks unchanged, a new target, and two guards: T2 (`02892f3`) must be in the checked-out history, and the scheduler's `core` image must have `DEFAULT_CONNECT_TIMEOUT_MS = 5000`. The application commit tested was `0fb9d7e` (`0fb9d7ec8ac2aed26c29b80bf3c4372be080886f`): T2 plus its documentation.
- **Before the drill:** the 11 live integration tests passed in the runner (0 failed, 0 errors, 0 skipped).
- **Inference worker killed during active inference:**
  - 120 of 120 jobs COMPLETED on attempt 1; 0 FAILED; DLQ 0; the killed container exited with 137 and was not restarted.
  - 1 call running at the moment of death failed over in the same attempt.
  - 42 later calls chose the dead worker; there are two different kinds:
    - **one new connection attempt:** scheduler 2's call waited **5.003 s** and then failed over (20.003 s in run #4), and its job completed. Scheduler 2 processed nothing while it waited.
    - **41 fast failovers:** all scheduler 1's, each within about 1 ms, during the 1.8 s after the kill. That matches gRPC failing calls at once while a channel's connection is in the failed state, as in the local tests. The logs do not record the channel state, so this cause is inferred, not shown.
  - This confirms T2 in the Docker Compose fault scenario: a call to a just-killed worker fails over after the 5 s connection timeout instead of gRPC's 20 s default, and no job is lost.
- **Scheduler killed while holding a claimed job:** both workers were paused for 2.58 s. The drill proved that scheduler 2 held exactly one unacknowledged message and that the job was PROCESSING on attempt 1 with a lease. After scheduler 2 was killed (exit 137, not restarted), scheduler 1 logged the job as BUSY 6 times, started attempt 2 2.6 s after the lease expired, and completed it 30.4 s after the kill. All 6 jobs COMPLETED; DLQ 0.
- **Dead-lettering:** as in run #4. The missing-image job ended FAILED on attempt 1 without retries; the malformed message left no Redis record; the DLQ held exactly 2 messages, each with one `x-death` entry with reason `rejected`.

## 15. API rate limiting (M3R)

### 15.1 Components

| Piece | Module | Role |
|---|---|---|
| `RateLimiter` | `app/services/rate_limiter.py` | Atomic Redis token bucket; `consume(client_id)` returns a `RateLimitDecision` (allowed, retry-after seconds, remaining tokens) or raises `RateLimiterUnavailableError` |
| `RateLimitState` | `app/api/rate_limit.py` | `enabled` flag plus the limiter; built by `create_rate_limit_state(settings)` in the lifespan and stored as `app.state.rate_limit` |
| `RateLimitMiddleware` | `app/api/rate_limit.py` | Pure ASGI middleware registered once in `app/main.py`; limits `POST /v1/jobs` and `POST /v1/predict` only |

The limiter has its own async Redis client from `create_redis_client()` (lazy connect, `REDIS_TIMEOUT_SECONDS`, no client-side retries), separate from the job store's. The lifespan closes it at shutdown, after the job service, and logs instead of raising if that close fails. With `RATE_LIMIT_ENABLED=false` no limiter and no Redis client are created.

### 15.2 Algorithm and Redis layout

One hash per client, `rate_limit:<client address>`, with `tokens` (a float) and `ts_us` (Redis time in microseconds, stored as an exact integer string). A single Lua script:

1. reads Redis `TIME`, so every API process uses the same clock;
2. starts a missing bucket full (`RATE_LIMIT_CAPACITY`, default 10);
3. adds `elapsed × RATE_LIMIT_REFILL_PER_SECOND` (default 2) tokens, capped at the capacity; if the clock went backwards it adds nothing;
4. takes one token if at least one is available; otherwise computes the wait until one token is back;
5. stores the bucket and sets its expiry to `ceil(capacity / rate × 1000) + 1000` ms (6 s for the defaults), the time a bucket needs to refill completely plus a margin. An expired bucket starts full again, as it would have anyway.

Redis runs the script atomically, so concurrent requests (from one or several API processes) cannot take more tokens than exist. A live test sends 50 concurrent requests to a fresh bucket and exactly 10 are allowed.

### 15.3 Request handling

Starlette's stack is `ServerErrorMiddleware → RateLimitMiddleware → ExceptionMiddleware → router`. FastAPI parses the multipart body before route dependencies run, so a dependency could only reject a request after the upload was read; the middleware rejects it before the body is received.

| Situation | Response |
|---|---|
| Not `POST /v1/jobs` or `POST /v1/predict` (including `/health`, `GET /v1/jobs/{job_id}`, non-HTTP scopes) | passed through, no Redis call |
| `RATE_LIMIT_ENABLED=false` | passed through, no Redis call |
| Token taken | passed through unchanged |
| Bucket empty | **429** `{"detail": "Rate limit exceeded. Retry after N second(s)."}`, header `Retry-After: N` (whole seconds, at least 1) |
| Redis unreachable, timed out or returned an unexpected reply | **503** `{"detail": "Rate limiting is temporarily unavailable. Please retry."}` (fail-closed) |
| `app.state.rate_limit` missing (lifespan not run) | **503**, same body |

Because the limiter fails closed, `POST /v1/predict` depends on Redis while rate limiting is on, although the prediction itself does not use Redis.

### 15.4 Client identity

The bucket key is `scope["client"][0]`, the peer address the ASGI server reports for the TCP connection; the middleware reads no headers. Uvicorn would otherwise rewrite that address from `X-Forwarded-For` whenever the peer is in `FORWARDED_ALLOW_IPS` (default `127.0.0.1,::1`), which covers local runs and, typically, connections that `kubectl port-forward` opens inside the API pod. Every API start command in the repository therefore passes `--no-proxy-headers`: the README run steps, the `Dockerfile` `CMD` of the `ml` target, the Compose service `api` and the `k8s/api.yaml` container command.

Consequences:

- Requests that arrive from the same visible peer address share one bucket. Behind a port-forward, a Docker port mapping or a NAT, that is usually every local client, so a 20-job burst gets 10 jobs accepted and the rest 429. Burst and load tests must pace their requests (at most 2 per second after the first 10) or set `RATE_LIMIT_ENABLED=false` for the API.
- There is no per-user limit behind a trusted proxy. That would need a configured list of trusted proxy addresses, which this platform does not have.
- If no client address is reported, the request uses the shared bucket `unknown`.

### 15.5 Configuration and deployment

`RATE_LIMIT_ENABLED` (default `true`), `RATE_LIMIT_CAPACITY` (default 10) and `RATE_LIMIT_REFILL_PER_SECOND` (default 2) are read when `app.core.config` is imported; capacity and refill must be positive integers, and invalid values stop startup with a `ValueError` naming the variable. Neither `docker-compose.yml` nor the Kubernetes manifests set them, so containers use the defaults. The local `ml-serving-ml:m4` image was rebuilt with the limiter on 2026-12-27 (section 15.7). The copy loaded into Kind, and any container created from the earlier image, still has no limiter until it is recreated from (or, in Kind, loaded with) the rebuilt image.

### 15.6 Tests

- `tests/test_rate_limiter.py`: algorithm unit tests with fakes, and live tests on Redis DB 15 (exact capacity, refill, the capacity cap, concurrency, client isolation, key expiry, exact timestamps, unreachable Redis).
- `tests/test_rate_limit_middleware.py`: the middleware on a small test app (allow, deny, unavailable, exempt routes, disabled, forged `X-Forwarded-For`, body not read when denied) and the wiring in `app.main` (429 without calling the route, 503 with Redis down, cleanup at shutdown).
  It also covers the full chain with the real `create_rate_limit_state` inside the real lifespan:
  - disabled with Redis unreachable: valid predictions and a job submission succeed while creating a limiter Redis client, `RateLimiter.consume` and any Redis connection are all recorded as failures, and none happens;
  - enabled with Redis unreachable: both limited routes answer 503 without reaching the routes, `/health` answers 200;
  - the startup log: one WARNING "Rate limiting is DISABLED (RATE_LIMIT_ENABLED=false)…" when disabled (the app configures no logging, so under uvicorn only WARNING and above is printed), one INFO line with capacity and refill when enabled;
  - one live test on Redis DB 15 through the real app (skipped without Redis): requests with different forged `X-Forwarded-For` values share the single `testclient` bucket, the third request is 429 with `Retry-After: 1`, and the key expires on its own before a fresh bucket accepts again.
- `tests/test_config.py`: defaults, overrides and invalid values, each in a fresh interpreter, plus direct `env_bool` tests (true/false/1/0/yes/no/on/off in any case and with spaces, blank gives the default, other values raise `ValueError`).
- `tests/test_deployment_commands.py`: reads the `Dockerfile` `ml` `CMD`, the Compose service `api` and the `k8s/api.yaml` Deployment and checks that each starts `uvicorn app.main:app` with `--no-proxy-headers` exactly once, that the three commands are identical, and that no other Compose service has the flag. It reads files only (PyYAML, installed with `uvicorn[standard]`).
- `tests/conftest.py` replaces `create_rate_limit_state` with a disabled state for every test, so the existing API tests need neither Redis nor request pacing; the rate-limit tests set their own state.

### 15.7 Container check (2026-12-27)

A manual check, not an automated test, of the rebuilt `ml-serving-ml:m4` image (`sha256:320b7e3ada3dbb4ddf7410bea2c50c5f93cf70d202599e7728995f81c00c7ae3`, `CMD` with `--no-proxy-headers`) in the Compose `api` container. The run details are in the README ("Container check (2026-12-27)").

- **Setup:** only Redis and the API ran. The API used `REDIS_DB=15` through a Compose override file outside the repository; RabbitMQ was stopped.
- **Requests:** empty `POST /v1/predict` requests take a token in the middleware, then fail FastAPI validation with 422, so no inference runs and no job is created.
- **Observed:**
  - `/health` answered 200.
  - Requests answered 422 until the bucket was empty, then 429 (for example 10 × 422 then 5 × 429 in one burst of 15).
  - The only bucket key was `rate_limit:172.18.0.1`, the peer address uvicorn logged for every host request.
  - With Redis frozen by `docker pause`, a request answered 503 with the fail-closed detail, and the middleware logged its "Rate limiter unavailable" warning. After `docker unpause` the next request answered 422.
  - DB 15 returned to 0 keys after expiry, and DB 0 held no `rate_limit:*` keys.
- **Not verified in the container:**
  - the `Retry-After` header;
  - forged `X-Forwarded-For` headers;
  - the 503 latency;
  - `/health` during the pause;
  - `POST /v1/jobs`;
  - the disabled switch;
  - the Kubernetes API.

## 16. Full test suite (hosted run)

GitHub Actions run `52178960410` of [`.github/workflows/full-test-suite.yml`](../.github/workflows/full-test-suite.yml) ran the complete suite on an `ubuntu-24.04` runner with real Redis and RabbitMQ service containers.

- **Application commit tested:** `b584a0260dcbd72cee1505915d24a041a5f538a2` (`b584a02`), checked out by its exact SHA.
- **Workflow commit:** `144492826a6f6b54b6dd04491ca71d81de52f7b8` (`1444928`), a workflow-only change.
- **Result:** 1,433 tests collected from 42 modules; 1,432 passed, 0 failed, 0 errors, 1 skipped.
- **Expected skip:** `tests/test_benchmark_script.py::test_process_memory_reads_working_set_and_peak`, which reads a Windows-only memory API.
