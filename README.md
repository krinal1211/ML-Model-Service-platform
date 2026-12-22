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
- **Not implemented yet:** job scheduler, gRPC, dynamic batching, rate limiting, worker registry, stuck-job recovery, monitoring, autoscaling, containerized API/worker, Kubernetes.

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
  workers/
    job_processor.py         Per-message claim / ACK / retry decisions
    lease_heartbeat.py       Renews a running job's Redis lease (heartbeat)
    inference_worker.py      RabbitMQ consumer and worker entry point
  main.py             FastAPI application and lifespan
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
  - After 300 s of processing the heartbeat stops renewing, so a hung job is released to another worker about 30 s later.
- When a job becomes FAILED, its queue message is moved to the dead-letter queue `ml.jobs.dead` for inspection.
- Records expire one hour after their last update (`JOB_TTL_SECONDS`); afterwards `GET` returns 404.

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

`.env` is ignored by Git. Docker Compose reads `REDIS_PASSWORD`, `RABBITMQ_USER` and `RABBITMQ_PASSWORD` from it, and the API and worker load the same file. Optional settings (upload limit, TTL, attempts, lease, heartbeat interval, processing cap, hosts, queue names, retry and busy delays) are listed as comments in `.env.example`; the defaults match `docker-compose.yml`. The RabbitMQ user is created only when its data volume is first initialized.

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

4. **Try it** (Command Prompt):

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

## Known limitations

- **Crash recovery waits for the lease:** a job held by a crashed worker is retried once its 30 s lease expires, about 30–35 s including the 5 s re-check delay.
- **A running inference cannot be stopped:** Python cannot forcibly terminate a thread that is already running. If the worker is stopped, or a job hits the 300 s processing cap, the job itself is released safely, but the inference thread keeps running until it finishes. On shutdown the worker waits for it, so a truly hung inference requires killing the process. The job is then recovered by another worker.
- **At-least-once processing:** after a crash or lease takeover, inference can run more than once; results are identical, so this only costs CPU.
- **Some waits still block the worker:** retries no longer do, but a Redis outage (5 s), an unexpected error (5 s) and the fallback after an unconfirmed delayed copy (5 or 15 s) are still sleeps, during which the worker takes no other job.
- **A delayed retry can be lost in a broker crash:** RabbitMQ moves expired copies out of a delay queue at most once. If it crashes at that moment, the job stays QUEUED until its TTL. Stuck-job recovery is planned for M3.4.
- **A stale retry copy can skip a backoff:** if a worker dies after its retry copy is confirmed but before acknowledging the original, both copies are delivered. Redis' atomic claim prevents duplicate results, but the extra copy can use an attempt early. At most three attempts still run.
- **Upgrading from M2 needs a one-time queue migration:** the M2 queue has no dead-letter arguments, so `POST /v1/jobs` returns 503 and the worker logs the migration command until the empty queue is deleted and recreated (docs/architecture.md §4.6).
- **Stuck or orphaned data after rare crashes:** a job can remain QUEUED until its TTL if the API crashes between writing Redis and publishing (or the publish outcome stays unknown); an image file can be left behind after some crash sequences. No cleanup task exists yet.
- **Backlogs longer than the TTL** lose jobs: an expired record makes the worker drop the message, and `GET` returns 404.
- **Single machine only:** image sharing uses a local folder; multiple hosts would need shared network storage.
- **`/health` is liveness only;** it does not report Redis or RabbitMQ status.
