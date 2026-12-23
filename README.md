# Miniature Distributed ML Model Serving Platform

A local-first M.Tech CSE project that is growing into a miniature distributed machine-learning inference platform. The target is CPU-based development on Windows 11 with an Intel i5-10300H and 8 GB RAM, with no paid cloud services.

## Implementation status

- **M0 complete:** modular FastAPI application and `GET /health` endpoint.
- **M1 Part 1 complete:** standalone MobileNetV2 image classifier and image preprocessing.
- **M1 Part 2 complete:** synchronous `POST /v1/predict`; the model is initialized once during FastAPI lifespan startup.
- **M2 complete:** asynchronous jobs. `POST /v1/jobs` stores the image, records the job in Redis and queues it in RabbitMQ; a separate worker process runs the same MobileNetV2 code and stores the result; `GET /v1/jobs/{job_id}` returns status and predictions. Includes atomic job claiming, three-attempt retries, duplicate-delivery handling and worker-crash recovery.
- **M3.1 implemented:** dead-letter exchange `ml.jobs.dlx` and dead-letter queue `ml.jobs.dead`. Malformed messages and FAILED jobs are moved there (after FAILED is stored in Redis) instead of being dropped. See [docs/architecture.md](docs/architecture.md) §4.6, including the one-time queue migration needed after M2.
- **M3.2 implemented:** delayed retries through RabbitMQ delay queues `ml.jobs.delay.5000ms` and `ml.jobs.delay.15000ms`, so the worker no longer sleeps between attempts. A temporary failure is retried after 5 s, then after 15 s. A job whose lease another worker holds is re-checked after 5 s. See [docs/architecture.md](docs/architecture.md) §4.7.
- **M3.3 implemented:** lease renewal (heartbeats). A worker's ownership of a job is a 30 s Redis lease that its heartbeat renews every 10 s while inference runs. A long inference therefore keeps its job, and a crashed worker's job is picked up by another worker after about 30–35 s instead of about 2 minutes. See [docs/architecture.md](docs/architecture.md) §4.8.
- **M3.4 implemented (recovery sweep):** a separate, lightweight maintenance process (`python -m app.workers.maintenance`) finds jobs whose Redis record says QUEUED or PROCESSING but whose RabbitMQ message is probably gone, and publishes their message again, so they are not stuck until their TTL. Giving up on a job that can never be recovered (exhaustion, DLQ) is not implemented yet. See [docs/architecture.md](docs/architecture.md) §4.9.
- **M4.0 implemented (gRPC contract only):** `proto/inference.proto` defines the messages and services the M4 job scheduler and inference workers will exchange, and `app/generated/` holds the Python code generated from it. No gRPC server, client, scheduler, worker registry or batching exists yet; see [M4.0: gRPC contract](#m40-grpc-contract).
- **Not implemented yet:** recovery exhaustion, orphaned-image cleanup, job scheduler, gRPC server and client, dynamic batching, rate limiting, worker registry, monitoring, autoscaling, containerized API/worker, Kubernetes.

## Architecture

```text
                      ┌──────────── synchronous (M1) ────────────┐
HTTP client ─▶ FastAPI ─ POST /v1/predict ─▶ InferenceService ─▶ MobileNetV2 ─▶ JSON
                │
                │ asynchronous (M2)
                ├─ POST /v1/jobs ──▶ 1. save image ─────▶ data/images/<job_id>.<ext>
                │                    2. record QUEUED ──▶ Redis   job:<job_id>  (TTL 1 h)
                │                    3. publish + confirm ▶ RabbitMQ ml.jobs ─▶ ml.jobs.image_classification
                │                    ◀─ 202 {job_id, status_url}
                │
                │                         Worker process (python -m app.workers.inference_worker)
                │                           consume (prefetch=1) ─▶ claim in Redis (attempt +1, 30 s lease renewed every 10 s)
                │                           ─▶ read image ─▶ same InferenceService + MobileNetV2
                │                           ─▶ store COMPLETED + predictions ─▶ delete image ─▶ ACK
                │
                └─ GET /v1/jobs/{job_id} ─▶ Redis ─▶ status, predictions or error
```

FastAPI and the worker run as two separate processes from the same `.venv` and share the `data/images` folder. Redis and RabbitMQ run in Docker Compose. Design details, failure handling and the Redis/RabbitMQ contracts are in [docs/architecture.md](docs/architecture.md).

## Folder structure

```text
app/
  api/routes/
    health.py         GET /health
    prediction.py     POST /v1/predict (synchronous)
    jobs.py           POST /v1/jobs and GET /v1/jobs/{job_id}
  core/
    config.py         Settings from environment variables and .env
    media_types.py    Supported image types and image-reference naming
  models/
    image_classification_model.py   MobileNetV2 loading and top-five inference
  schemas/
    prediction.py     Prediction response models
    job.py            Job status, API responses and the queue message
  services/
    image_preprocessing.py   Image validation and official transforms
    inference_service.py     Shared classifier adapter (API and worker)
    image_storage.py         Atomic local image storage shared by API and worker
    job_store.py             Redis job records and atomic Lua state changes
    job_queue.py             RabbitMQ topology and confirmed publishing
    job_service.py           Job submission and status lookup
    job_recovery.py          Recovery sweep: republish stuck jobs (M3.4)
  workers/
    job_processor.py         Per-message claim / ACK / retry decisions
    lease_heartbeat.py       Renews a running job's Redis lease (heartbeat)
    inference_worker.py      RabbitMQ consumer and worker entry point
    maintenance.py           Maintenance process: runs the recovery sweep periodically
  generated/
    inference_pb2.py         Generated protobuf message classes (do not edit)
    inference_pb2_grpc.py    Generated gRPC stubs and servicer bases (do not edit)
  main.py             FastAPI application and lifespan
proto/
  inference.proto     gRPC contract between scheduler and workers (M4)
tests/                Unit tests (fakes) and Redis/RabbitMQ integration tests
docs/architecture.md  Architecture and design decisions
docker-compose.yml    Redis and RabbitMQ for local development
rabbitmq.conf         RabbitMQ memory alarm (256 MiB)
.env.example          Template for local credentials and optional settings
requirements.txt      Python dependencies
```

## M1 Part 1: standalone image inference

### What MobileNetV2 is and why we chose it

MobileNetV2 is a convolutional neural network designed to classify images with relatively low compute and parameter requirements. The Torchvision ImageNet V2 weights contain about 3.5 million parameters and a 13.6 MB weights file, a practical starting point for CPU experiments on this laptop. This is a pretrained general-purpose classifier, not a model trained on a project-specific dataset.

The first real model initialization downloads the official pretrained weights from the PyTorch model host. Torchvision caches them locally, so subsequent initializations can reuse the cached file. Tests inject a small fake network and do not download weights.

### Image preprocessing

`ImagePreprocessor` accepts a Pillow image or encoded image bytes. It fully decodes the input, rejects invalid image data, and converts grayscale or other color modes to RGB. It then calls `MobileNet_V2_Weights.DEFAULT.transforms()` so resizing, center cropping, conversion to tensor, and normalization match the selected pretrained weights. No normalization values are guessed or duplicated in our code. ([Torchvision MobileNetV2 weights and transforms](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v2.html))

### Inference flow

```text
Pillow image or bytes
  -> image validation and official weights transform
  -> CPU tensor with shape (3, 224, 224)
  -> batch dimension added: (1, 3, 224, 224)
  -> one reused, eval-mode MobileNetV2 model
  -> inference_mode + softmax + top-k
  -> up to five class labels and scores
```

The classifier constructs and retains the model once. Each `predict` call preprocesses its input and uses that same model under `torch.inference_mode()`. Scores are softmax probabilities over ImageNet classes; they are not a claim of accuracy for arbitrary images or a custom dataset.

After installing the dependencies, a standalone prediction can be run from the project root (replace the path with a local image):

```python
from PIL import Image

from app.models.image_classification_model import MobileNetV2Classifier

classifier = MobileNetV2Classifier()  # loads pretrained weights once
with Image.open("sample.jpg") as image:
    predictions = classifier.predict(image)

for prediction in predictions:
    print(prediction.label, f"{prediction.score:.4f}")
```

## M1 Part 2: synchronous prediction endpoint

`POST /v1/predict` accepts one multipart form field named `file`. Supported media types are JPEG, PNG, WebP, GIF, BMP, and TIFF. The route checks the declared media type, while the existing Pillow preprocessing decodes the content so a renamed or malformed file is rejected.

Example response:

```json
{
  "predictions": [
    {"label": "tabby", "score": 0.62},
    {"label": "tiger cat", "score": 0.18}
  ]
}
```

Unsupported media types return HTTP 415, invalid image contents return HTTP 400, and inference failures return HTTP 500. `InferenceService` adapts the upload to the existing classifier; it does not create a model. FastAPI lifespan creates one service and classifier before accepting requests, and dependency injection provides the same instance to each prediction request. Startup fails clearly if the pretrained model cannot initialize.

`UploadFile` represents a multipart upload as a spooled temporary file. Small uploads can stay in memory and larger uploads can spill to disk. The synchronous route reads it and runs CPU inference in FastAPI's worker thread pool.

## M2: asynchronous job processing

### Why

With `/v1/predict` the client waits while the model runs, and every request occupies a server thread. With jobs, FastAPI only validates and records the request, returns a job ID immediately (HTTP 202), and a separate worker process does the CPU-heavy work. Workers can be stopped, restarted or added without losing accepted jobs.

### Endpoints

| Endpoint | Purpose | Responses |
|---|---|---|
| `POST /v1/jobs` | Submit one image (multipart field `file`, max 10 MB) | **202** `{"job_id", "status": "QUEUED", "status_url"}` + `Location` header · 400 empty/invalid image · 413 too large · 415 unsupported type · 503 storage/Redis/RabbitMQ unavailable (503 with `job_id` if the queue outcome is unknown) |
| `GET /v1/jobs/{job_id}` | Read status and result | **200** `JobStatusResponse` · 404 unknown or expired · 422 not a UUID · 503 Redis unavailable · 500 corrupt record |
| `POST /v1/predict` | Synchronous prediction (unchanged) | as in M1 |
| `GET /health` | Liveness (unchanged; does not check Redis/RabbitMQ) | 200 `{"status": "ok"}` |

Example completed job:

```json
{
  "job_id": "efbd79f7-be52-489a-be05-dd14442cb10a",
  "status": "COMPLETED",
  "created_at": "2026-12-22T06:43:22.826563Z",
  "updated_at": "2026-12-22T06:43:23.078051Z",
  "predictions": [{"label": "pinwheel", "score": 0.0606}, {"label": "television", "score": 0.0235}],
  "error": null
}
```

`predictions` is present only for COMPLETED jobs and `error` only for FAILED jobs. Internal fields (attempt count, lease, image reference) are never returned.

### Job lifecycle

```text
QUEUED ──claim──▶ PROCESSING ──success──▶ COMPLETED
   ▲                  │
   └── temporary ─────┤  (attempts 1–2: back to QUEUED, retried after 5 s / 15 s via delay queues)
       error          └──permanent error or 3rd failed attempt──▶ FAILED
```

- Job IDs are random UUID4 values created by the API.
- An attempt is counted when a worker **claims** the job, so a worker crash also uses an attempt. After three attempts the job is FAILED.
- Permanent errors (image missing, image undecodable) fail immediately without retry.
- Retries wait inside RabbitMQ, not in the worker. The worker sets the job back to QUEUED in Redis, publishes a copy of the message into a delay queue, waits for RabbitMQ to confirm it, and only then acknowledges the original. When the delay expires, RabbitMQ puts the copy back on the main queue. If the copy cannot be confirmed, the original is kept: the worker waits for the same delay and requeues it.
- If another worker is still processing the job (its lease is valid), the delivery is re-checked after 5 s without changing Redis or counting an attempt.
- **Leases and heartbeats:**
  - A worker owns a job through a Redis lease: a random token plus an expiry, 30 s by default. While the image is read and inference runs, a heartbeat renews the lease every 10 s with one atomic Lua script, so a slow job is never taken over while its worker is alive. The heartbeat is fully stopped before the result, failure or retry is stored.
  - Only the token holder can renew or finish a job. A worker that lost its job (for example after a long Redis outage) stops renewing, and its late result is refused, so it can never overwrite another worker's result.
  - If Redis is briefly unavailable, the renewal is retried at the next heartbeat.
  - After 300 s of processing the heartbeat stops renewing, and the lease expires about 30 s later. That alone does not give the job to another worker: its only RabbitMQ message is still held, unacknowledged, by the stuck worker. RabbitMQ redelivers it only when that worker returns, its process dies, or RabbitMQ closes the worker's channel after its consumer timeout (30 minutes on this setup). With the maintenance process running, the job is instead republished about 60 s after the lease expired (within one more sweep interval), so another available worker can take it over.
- When a job becomes FAILED, its queue message is moved to the dead-letter queue `ml.jobs.dead` for inspection.
- Records expire one hour after their last update (`JOB_TTL_SECONDS`); afterwards `GET` returns 404.

## M4.0: gRPC contract

In M4 a job scheduler will hand jobs to inference workers over gRPC, a fast binary protocol with a strict, shared contract. M4.0 adds only that contract and its generated code; nothing uses it yet, and the API, worker and maintenance process are unchanged.

**The `.proto` file.** [proto/inference.proto](proto/inference.proto) is the single source of truth for what the scheduler and workers send each other: the message types, their numbered fields, and the services with their methods (package `mlserving.inference.v1`). Field numbers identify fields on the wire, so they are never reused or renumbered; new fields get new numbers.

**Services.**

- `Inference` (served by each inference worker):
  - `Predict(PredictRequest) → PredictResponse`: classify one image. The request carries the `job_id` and the raw image bytes; the response echoes the `job_id` and lists the predictions (`label`, `score`), best first.
  - `Health(HealthRequest) → HealthResponse`: whether the worker accepts inference traffic (`SERVING`, `NOT_SERVING`; an unset value means not serving).
- `WorkerManager` (served by the scheduler side):
  - `Heartbeat(HeartbeatRequest) → HeartbeatResponse`: a worker's periodic liveness and load report (`worker_id`, `active_jobs`, `capacity`); the response says whether it was `accepted`.

**Generated files.** `grpc_tools.protoc` turns the contract into Python in `app/generated/`:

- `inference_pb2.py`: the message classes (`PredictRequest`, `HeartbeatRequest`, ...) and the `ServingStatus` enum, with serialization to and from bytes.
- `inference_pb2_grpc.py`: the client stubs (`InferenceStub`, `WorkerManagerStub`), the servicer base classes a server overrides (`InferenceServicer`, `WorkerManagerServicer`) and the `add_*Servicer_to_server` helpers. Its docstrings come from the comments in the `.proto` file.

They import only `grpc` and `protobuf` (never torch) and must not be edited by hand. They are generated code, so they are exempt from the project's docstring rule.

**Regenerating.** After changing `proto/inference.proto`, run from the project root (virtual environment active):

```cmd
python -m grpc_tools.protoc --proto_path=app/generated=proto --python_out=. --grpc_python_out=. app/generated/inference.proto
```

The `app/generated=proto` mapping makes the generated code import itself as `from app.generated import inference_pb2`, so it works from the project root without editing. `tests/test_grpc_contract.py` regenerates the code into a temporary folder and fails if the committed files differ, so a forgotten regeneration is caught.

## Requirements

- Windows 11 with WSL2 (Ubuntu) and Docker Desktop (for Redis and RabbitMQ)
- Python 3.11 or newer
- Git

## Installation (Windows Command Prompt)

From the project folder:

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Python 3.11 is supported by PyTorch on Windows. The PyTorch and Torchvision versions above are a matched pair, and this install selects CPU-only wheels, so CUDA is not required. The pretrained MobileNetV2 weights are downloaded on the first real model initialization (about 13.6 MB) and cached locally. ([PyTorch Windows installation guidance](https://pytorch.org/get-started/locally/), [official CPU wheel version pair](https://pytorch.org/get-started/previous-versions/))

## Configuration

Create your local `.env` from the template and replace the placeholder passwords (avoid `$` in values):

```cmd
copy .env.example .env
```

`.env` is ignored by Git. Docker Compose reads `REDIS_PASSWORD`, `RABBITMQ_USER` and `RABBITMQ_PASSWORD` from it, and the API and worker load the same file. Optional settings (upload limit, TTL, attempts, lease, heartbeat interval, processing cap, hosts, queue names, retry and busy delays, recovery sweep) are listed as comments in `.env.example`; the defaults match `docker-compose.yml`. The RabbitMQ user is created only when its data volume is first initialized.

## Run the platform

1. **Start Redis and RabbitMQ** (from the Ubuntu/WSL terminal, in the project folder):

   ```bash
   cd /mnt/e/projects/ML_model_serving_platform
   docker compose up -d
   docker compose ps          # both services should show "(healthy)"
   ```

   Ports are bound to `127.0.0.1` only. RabbitMQ's management UI is at <http://127.0.0.1:15672>. Data lives in the named volumes `ml-serving_redis-data` and `ml-serving_rabbitmq-data`; `docker compose down` keeps them, `docker compose down -v` deletes them.

2. **Start the API** (Command Prompt, virtual environment active):

   ```cmd
   python -m uvicorn app.main:app
   ```

3. **Start a worker** (a second Command Prompt, virtual environment active):

   ```cmd
   python -m app.workers.inference_worker
   ```

   It logs `Worker consuming from 'ml.jobs.image_classification' (prefetch=1)`. More workers can be started the same way (each loads its own model, about 340 MB RAM). Ctrl+C stops a worker; a job it was processing is returned to the queue by RabbitMQ.

4. **Start the maintenance process** (optional but recommended; a third Command Prompt, virtual environment active):

   ```cmd
   python -m app.workers.maintenance
   ```

   It loads no model (no torch) and only talks to Redis and RabbitMQ. It runs a recovery sweep at once and then every 60 s, logging one summary line per sweep (`Recovery sweep: scanned …, marked …, published …`). A sweep republishes:

   - a **QUEUED** job whose `updated_at` is at least 300 s old (its message may never have been queued, or was lost), and
   - a **PROCESSING** job whose lease expired at least 60 s ago (no delivery is reclaiming it, for example a worker stuck after the processing cap),

   at most once per job every 300 s and at most 100 jobs per sweep. Workers then process the republished message normally; a duplicate is harmless, because the atomic claim lets only one delivery run the job. The sweep never changes a job's status, attempts or lease, and it never acknowledges or removes RabbitMQ messages. If Redis or RabbitMQ is down, that sweep ends early and the next one tries again; a failed publish stops the current sweep and the job is retried after 300 s. Ctrl+C stops it cleanly. Several maintenance processes can run at once: an atomic Redis check lets only one of them republish a given job. Settings: `JOB_RECOVERY_INTERVAL_SECONDS` (60), `JOB_RECOVERY_QUEUED_STALE_SECONDS` (300), `JOB_RECOVERY_PROCESSING_GRACE_SECONDS` (60), `JOB_RECOVERY_REMARK_INTERVAL_SECONDS` (300), `JOB_RECOVERY_MAX_MARKS_PER_SWEEP` (100), `JOB_RECOVERY_SCAN_COUNT` (100); all must be positive integers.

5. **Try it** (Command Prompt):

   ```cmd
   curl.exe -F "file=@C:/path/to/image.jpg;type=image/jpeg" http://127.0.0.1:8000/v1/jobs
   curl.exe http://127.0.0.1:8000/v1/jobs/<job_id>
   ```

   Swagger UI at <http://127.0.0.1:8000/docs> also exposes all endpoints.

The API starts even when Redis or RabbitMQ are down: `/health` and `/v1/predict` keep working and `/v1/jobs` returns 503 until the services are back (no restart needed).

## Run tests

```cmd
python -m pytest -q
```

- Unit tests use in-memory fakes for Redis and RabbitMQ and a tiny fake network for MobileNetV2, so they need neither Docker nor the pretrained weights.
- `tests/test_job_infrastructure_integration.py` runs against the real Redis and RabbitMQ when they are reachable, using temporary keys and queues that it removes. Its tests that need the services are skipped automatically when they are down; the three tests that check behaviour against an unreachable server (a closed local port) always run.

## Verified end-to-end behaviour (M2.5)

Run on 2026-12-22 with both containers, the API and one worker running from `.venv` at the same time (API ≈ 343 MB, worker ≈ 337 MB RAM):

- `POST /v1/jobs` returned 202; the first `GET` (≈ 250 ms later) returned COMPLETED with top-five predictions **identical** to `POST /v1/predict` for the same image.
- Redis held `status=COMPLETED`, `attempts=1`, the result JSON and a TTL of ~3600 s; the queue had 0 ready / 0 unacked messages; the image was deleted from `data/images`.
- **Worker-crash recovery:** with the worker stopped, a dedicated test job was claimed by a helper process that then killed itself without ACK. RabbitMQ requeued the message automatically (Redis: PROCESSING, attempt 1). A restarted worker deferred it while the dead process's 120 s lease was valid, claimed it as attempt 2 four seconds after the lease expired, and completed it. Recovery took about 2 minutes; no data was lost.
- `/health`, `/v1/predict`, 404 for unknown jobs and 422 for invalid IDs were confirmed on the live server.

## Verified end-to-end behaviour (M3.2)

Run on 2026-12-22 with both containers, the API and one worker running:

- **Topology:** on its first publish the API declared `ml.jobs.delay.5000ms` and `ml.jobs.delay.15000ms`. Both are classic queues with `x-message-ttl` 5000 / 15000, dead-lettering to `ml.jobs` with key `image_classification`. The main queue and DLQ arguments were unchanged.
- **Normal job:** `POST /v1/jobs` returned 202, and the job was COMPLETED on attempt 1 about 0.16 s later.
- **Temporary failures:** an external test harness locked one test job's image file, so the worker's reads failed with a temporary storage error. No application code was changed. Observed sequence:
  - Attempt 1 failed. Redis went to QUEUED (attempts 1, `last_error=ImageStorageError`), the copy was confirmed in the 5 s queue, and the original was ACKed.
  - Attempt 2 started about 4.9 s later and failed. Redis went to QUEUED (attempts 2) and the copy was confirmed in the 15 s queue.
  - The lock was then released. Attempt 3 started about 15.4 s later and COMPLETED, with top-5 labels identical to `POST /v1/predict`. The image was deleted and the TTL was about 3600 s.
- **Third failure → DLQ:** checked by the live integration test `test_live_retries_go_through_delay_queues[dead-lettered]`, which runs against the real Redis and RabbitMQ using isolated test queues. It was not repeated on the real queues, because that would have left an extra message in the real `ml.jobs.dead`.

## Verified end-to-end behaviour (M3.3)

Run on 2026-12-22 with both containers and the updated API and worker. The effective settings were a 30 s lease, a 10 s heartbeat and a 300 s processing cap.

- **Normal job:** `POST /v1/jobs` returned 202, and the job was COMPLETED on attempt 1 about 0.6 s later.
- **Inference longer than the lease:** an external test harness ran the real worker code (the same `create_job_processor` and `consume`) with each prediction delayed by 45 s before the real MobileNetV2 call. No application code was changed. Observed sequence:
  - The job was claimed (attempt 1, lease ending in 30 s), and the lease was renewed about 10, 20, 30 and 40 s later, each time back to about 30 s.
  - 33 s after the claim (3.2 s after the original lease would have ended) a competing claim returned **BUSY**, and the status, attempts and token were unchanged.
  - The job was COMPLETED on attempt 1, 44.6 s after the claim, with the same top label as a normal job.
- **Worker crash:** the harness claimed one test job and, after two renewals, killed itself with `os._exit` (no ACK, no cleanup) while the real worker was running. Observed sequence:
  - The lease stopped being renewed and still had 29.7 s left. RabbitMQ redelivered the unacknowledged message to the real worker at once.
  - The real worker found the job BUSY six times and sent it through the 5 s delay queue each time.
  - It claimed the job as attempt 2 0.4 s after the lease ended and COMPLETED it **30.4 s after the crash**.
  - Writes with the crashed worker's token were refused: a renewal while the new worker owned the job returned LEASE_LOST, and renew, complete, fail and release after completion returned ALREADY_FINISHED, leaving the record unchanged.
- In every run the main and delay queues ended empty, and the existing DLQ message was untouched.

## Verified end-to-end behaviour (M3.4)

These are **isolated real-stack verification results**, run on 2026-12-22 on one laptop. They are functional checks, not production load tests; no throughput or latency was measured. The real API, two inference workers and `python -m app.workers.maintenance` ran as separate processes against the real Redis and RabbitMQ containers, but isolated from development data: Redis database 15 (development data is in database 0), a temporary RabbitMQ vhost `ml-serving-m34d-test` and a temporary image folder, all removed afterwards. Shortened thresholds were set only in those processes' environment (sweep every 5 s, 5 s processing grace, 5 s lease for the simulated abandoned worker); the project defaults were not changed. A test harness only created the broken states and observed the results; no fault injection was added to application code.

- **Missing message for a QUEUED job (G1):** a job was saved as QUEUED with its image but no RabbitMQ message, and its `updated_at` was set 400 s in the past (on the Redis clock). The maintenance process's first sweep, run at startup, marked it and republished its original message, which the broker confirmed. Exactly one message was then in the queue. Later sweeps reported the job as recently recovered and published nothing more. A worker then completed it on attempt 1. Status, attempts and `updated_at` were not changed by the recovery.
- **Expired PROCESSING job whose delivery was still held (G4):** the job's message was taken and held unacknowledged by a simulated abandoned worker, which had claimed the job with a 5 s lease. After the lease and the grace period had passed, the maintenance process republished the job without changing its status, attempts or lease token, while the original delivery was still unacknowledged. A second worker completed it on attempt 2.
- **The old owner cannot overwrite the result:** after that, renew, complete, fail and release with the abandoned worker's token were all refused (ALREADY_FINISHED), and the record stayed unchanged. When the abandoned worker's connection closed, RabbitMQ redelivered the held original; the worker acknowledged it as a duplicate of a finished job, again without changing the record.
- **Concurrent maintenance instances:** three maintenance loops started at the same time over 20 stuck jobs republished each job exactly once, and every record ended with `recovery_count` 1. No lock is used; the atomic Redis mark alone decides. (Verified by the live integration test `test_live_concurrent_maintenance_instances_republish_each_job_once`, which runs the three loops in one test process against the real Redis with recording publishers, not as three separate processes.)
- **Normal path unchanged:** a normal `POST /v1/jobs` through the isolated API returned 202 and the job completed on attempt 1.
- **Recovery fields stay internal:** `GET /v1/jobs/{job_id}` for a recovered job and for the normal job returned only `job_id`, `status`, `created_at`, `updated_at`, `predictions` and `error`; `recovered_at` and `recovery_count` never appeared.
- Afterwards the isolated queues were empty and their arguments matched M3.1/M3.2. The development Redis database and the development vhost, including its existing DLQ message, were identical before and after.

Not shown by these runs: recovery cannot stop a hung inference thread (Python cannot terminate a running thread). It only lets another worker take over the job. Graceful shutdown on SIGINT/SIGTERM is covered by unit tests, because a Windows test harness cannot send Ctrl+C to a child process.

## Known limitations

- **Crash recovery waits for the lease:** a job held by a crashed worker is retried once its 30 s lease expires, about 30–35 s including the 5 s re-check delay.
- **A running inference cannot be stopped:** Python cannot forcibly terminate a thread that is already running. If the worker is stopped, the heartbeat stops and nothing is written, but the inference thread keeps running until it finishes. On shutdown the worker waits for it, so a truly hung inference requires killing the process; RabbitMQ then redelivers the job to another worker. If a job hits the 300 s processing cap, renewal stops, but the hung worker keeps holding the job's message, so no other worker receives it until that worker returns or dies, or RabbitMQ's 30-minute consumer timeout closes its channel, unless the maintenance process republishes the job (about 60–120 s after the lease expired). The stuck worker itself stays busy either way.
- **At-least-once processing:** after a crash or lease takeover, inference can run more than once; results are identical, so this only costs CPU.
- **Some waits still block the worker:** retries no longer do, but a Redis outage (5 s), an unexpected error (5 s) and the fallback after an unconfirmed delayed copy (5 or 15 s) are still sleeps, during which the worker takes no other job.
- **A delayed retry can be lost in a broker crash:** RabbitMQ moves expired copies out of a delay queue at most once. If it crashes at that moment, the job stays QUEUED; with the maintenance process running it is republished after 300–360 s, otherwise it waits for its TTL.
- **A stale retry copy can skip a backoff:** if a worker dies after its retry copy is confirmed but before acknowledging the original, both copies are delivered. Redis' atomic claim prevents duplicate results, but the extra copy can use an attempt early. At most three attempts still run.
- **Upgrading from M2 needs a one-time queue migration:** the M2 queue has no dead-letter arguments, so `POST /v1/jobs` returns 503 and the worker logs the migration command until the empty queue is deleted and recreated (docs/architecture.md §4.6).
- **Stuck jobs need the maintenance process:** if the API crashes between writing Redis and publishing (or the publish outcome stays unknown), the job is QUEUED with no message. The maintenance process republishes it after about 5–6 minutes; without it, the job waits for its TTL.
- **Recovery never gives up yet:** a job that keeps getting republished but is never processed (for example because RabbitMQ keeps rejecting it) is retried every 300 s until its TTL. Exhaustion and dead-lettering of such jobs are future work; `recovery_count` is recorded but not acted on.
- **Recovery cost grows with active jobs:** each sweep runs one small Redis script per QUEUED or PROCESSING job (SCAN, no index). Fine at this scale; a large deployment would want an index.
- **Orphaned images:** an image file can be left behind after some crash sequences. No cleanup task exists yet.
- **Backlogs longer than the TTL** lose jobs: an expired record makes the worker drop the message, and `GET` returns 404.
- **Single machine only:** image sharing uses a local folder; multiple hosts would need shared network storage.
- **`/health` is liveness only;** it does not report Redis or RabbitMQ status.
