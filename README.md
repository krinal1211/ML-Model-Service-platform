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
- **M4.0 implemented (gRPC contract only):** `proto/inference.proto` defines the messages and services the M4 job scheduler and inference workers exchange, and `app/generated/` holds the Python code generated from it. M4.0 itself added only the contract; the later M4 steps below build on it. See [M4.0: gRPC contract](#m40-grpc-contract).
- **M4.1 implemented (batch inference only):** `MobileNetV2Classifier.predict_batch` classifies several images in one forward pass, isolating undecodable images, and `TORCH_NUM_THREADS` sets PyTorch's CPU threads once at startup. See [M4.1: batch inference](#m41-batch-inference).
- **M4.2 implemented (dynamic batching component only):** `DynamicBatcher` (`app/workers/batcher.py`) groups concurrent single-image requests into one `predict_batch` call (flush at 4 images or after 10 ms by default). The M4.3 gRPC worker server uses it. See [M4.2: dynamic batching](#m42-dynamic-batching).
- **M4.3 complete (gRPC worker server):** a standalone gRPC inference worker (`python -m app.workers.inference_server`) serves `Predict` and `Health` on `127.0.0.1:50051`, feeding requests through the `DynamicBatcher`, and shuts down gracefully. It does not use Redis or RabbitMQ. Since M4.5e the scheduler process sends it queued jobs; the smoke-test client `scripts/grpc_predict_smoke.py` can also call it directly. Its unit and in-process gRPC tests pass, and the manual smoke test against the real MobileNetV2 model passed 5/5 checks; see [M4.3: gRPC worker server](#m43-grpc-worker-server) and [Verified end-to-end behaviour (M4.3)](#verified-end-to-end-behaviour-m43).
- **M4.4 implemented (worker registry and heartbeats):** a separate, lightweight WorkerManager process (`python -m app.workers.worker_manager`, `127.0.0.1:50052`) receives a heartbeat from every gRPC inference worker every 3 s and stores it in a Redis worker registry, which classifies each worker as HEALTHY, DRAINING or UNRESPONSIVE. Since M4.5 the `WorkerSelector` reads it to pick workers. Verified on the real stack; see [M4.4: worker registry and heartbeats](#m44-worker-registry-and-heartbeats) and [Verified end-to-end behaviour (M4.4)](#verified-end-to-end-behaviour-m44).
- **M4.5 complete (remote inference through a separate scheduler):** a torch-free scheduler process (`python -m app.workers.scheduler`, M4.5e) consumes jobs from RabbitMQ and runs each one on a registered gRPC inference worker. `JobProcessor` depends only on a torch-free `Classifier` protocol (M4.5a); `RemoteClassifier` reserves the least-loaded HEALTHY worker (`WorkerSelector`, M4.5c) *before* the job is claimed, calls it with the async gRPC `InferenceClient` (M4.5b), and fails over once to another worker if the first is unreachable or overloaded (M4.5d). The RabbitMQ consumer now lives in its own torch-free module, `app/workers/job_consumer.py`, shared by the scheduler and the local worker, and the scheduler shuts down gracefully (`SCHEDULER_SHUTDOWN_GRACE_SECONDS`, 35 s). Verified by unit tests, by live in-process integration tests with real Redis, RabbitMQ and gRPC and fake predictors, and by a separate-process run with the real MobileNetV2 worker. The local worker (`python -m app.workers.inference_worker`) still works as before; run **either** it **or** the scheduler against a job queue, not both. See [M4.5: remote inference path](#m45-remote-inference-path) and [Verified end-to-end behaviour (M4.5e)](#verified-end-to-end-behaviour-m45e).
- **M4 containerization implemented (C1–C5):** one multi-stage `Dockerfile` builds two images: a torch-free `core` image for the scheduler, WorkerManager and maintenance, and a CPU-only `ml` image with the MobileNetV2 weights for the API and the gRPC inference worker. `docker-compose.yml` runs all five application services next to Redis and RabbitMQ under the Compose profile `app` (the C5 state; M4 monitoring later added the `multi-worker` and `monitoring` profiles). The full stack was verified with the real model against an isolated Redis DB and RabbitMQ vhost. See [Run in Docker](#run-in-docker-m4-containerization) and [docs/DOCKER.md](docs/DOCKER.md).
- **M4 monitoring implemented (Prometheus):** the gRPC inference workers and the scheduler export Prometheus metrics. The shared module `app/core/metrics.py` defines batch size, batch wait, batch inference time, `Predict` requests and in-flight requests, job delivery outcomes (ACK, REQUEUE, DELAY, REJECT), job processing time and end-to-end job latency. Prometheus 3.13.7 (Compose profile `monitoring`, UI on `127.0.0.1:9090`) scrapes them together with RabbitMQ's queue metrics. The profile `multi-worker` adds a second inference worker, and `--scale scheduler=2` runs two schedulers. Verified on the real stack (P6): 8/8 jobs completed and all 7 scrape targets were UP. With equal loads every job went to the first worker; see [Verified end-to-end behaviour (M4 monitoring)](#verified-end-to-end-behaviour-m4-monitoring).
- **M5B3 implemented (local Kubernetes deployment):** all seven services (API, three schedulers, WorkerManager, one gRPC inference worker, maintenance, Redis and RabbitMQ) run in a single-node Kind cluster `ml-serving`, deployed from the manifests in `k8s/` with a shared `image-data` volume. Verified end to end in the cluster: all 9 pods Running with 0 restarts, and an image job went from `POST /v1/jobs` to `COMPLETED` through a scheduler and the worker, after which its image was deleted. Manual worker scaling (M5B3f) is only partially done: a second worker became Ready, but it was scaled back after about 35 seconds because the 8 GB laptop's free memory fell below the 400 MB safety limit, so two-worker registration and job distribution were not verified in the cluster. See [k8s/README.md](k8s/README.md).
- **M5B4 worker autoscaling implemented (KEDA); 1 → 2 → 1 demonstrated on a GitHub-hosted Kind cluster:** a ScaledObject (`k8s/autoscaling/`) lets KEDA v2.21.2's HPA scale the **inference workers** between 1 and 2 on the number of ready messages in `ml.jobs.image_classification` (target 5 per worker). In the laptop's Kind cluster it was activated with an empty queue (M5B4a–c): KEDA connected to RabbitMQ, its HPA read the queue metric 0 and kept 1 worker. The backlog test (M5B4d) could not run there, because Windows free memory stayed below the 1,100 MB it needs. The manual workflow [.github/workflows/m5-kind-autoscaling-demo.yml](.github/workflows/m5-kind-autoscaling-demo.yml) therefore ran it in a throwaway Kind cluster on a GitHub-hosted runner: run `52141151242` (application commit `ab43fe4`) passed all 12 checks. The workers scaled 1 → 2 → 1 automatically, all 20 jobs completed on attempt 1, and both workers processed jobs (8 and 12). The tested maximum is 2 workers, not the PDF's 1 → 3. The committed ScaledObject is paused at 1 worker by default. See [Verified end-to-end behaviour (M5 hosted Kind autoscaling demo)](#verified-end-to-end-behaviour-m5-hosted-kind-autoscaling-demo) and [k8s/README.md](k8s/README.md) step 8.
- **M3R implemented (API rate limiting), verified with a local uvicorn process and partly in a Compose container:** a Redis token bucket (10 tokens, refilled at 2 per second, per client IP) limits `POST /v1/jobs` and `POST /v1/predict`. Over the limit the API answers 429 with `Retry-After`; if Redis is unreachable it answers 503 (fail-closed). Unit tests, live Redis tests and API wiring tests pass. A local `uvicorn --no-proxy-headers` run against Redis DB 15 showed `/health` and a valid prediction answering 200, 429 with `Retry-After` once the bucket was empty, 503 with Redis unreachable, forged `X-Forwarded-For` headers ignored (the only key was `rate_limit:127.0.0.1`) and a clean shutdown. The disabled switch is verified by isolated runs and regression tests (no Redis attempts), not by a live server. On 2026-12-27 the `ml` image was rebuilt and the Compose API container (on Redis DB 15) showed 429 after the bucket was empty, 503 fail-closed while Redis was paused, recovery after the unpause, and the bucket key `rate_limit:172.18.0.1`. `Retry-After` and forged `X-Forwarded-For` headers were not verified in the container. The laptop's Kind cluster still holds only the `ml` image loaded before M3R. In the hosted M5 autoscaling run the API ran the M3R code in Kind with the limiter on, and its paced submissions got no 429, so 429 and 503 are not verified in Kubernetes. See [M3R: API rate limiting](#m3r-api-rate-limiting).
- **M3 fault tolerance complete; container fault drill passed twice (GitHub Actions):** the manual workflow [.github/workflows/m3-compose-fault-drill.yml](.github/workflows/m3-compose-fault-drill.yml) builds both images from a pinned application commit and runs the real Docker Compose stack on a GitHub-hosted runner. Run #5 (`52106235593`, application commit `0fb9d7e`, with T2) passed every check, as run #4 (`52096571124`, application commit `8492793`, before T2) did before it. Run #4 checked: an inference worker killed with `docker kill` during active inference (120/120 jobs completed, 2 calls failed over mid-call), a scheduler killed while it held a claimed job (the job was redelivered and completed on attempt 2 after its lease expired), and dead-lettering of a missing-image job and a malformed message. See [Verified end-to-end behaviour (M3 Compose fault drill)](#verified-end-to-end-behaviour-m3-compose-fault-drill).
- **T2 implemented and verified in containers (worker connection timeout):** in drill run #4, two calls to the just-killed worker waited 20 s before failing over. The scheduler's gRPC client now gives up on a connection attempt after 5 s (gRPC's default is 20 s), separately from the 30 s inference deadline. Local tests against a server that never answers verify a failure and failover after about 5 s. Drill run #5 confirmed it with a killed Docker worker: the one call that had to open a new connection to the dead worker failed over after **5.003 s** instead of 20 s, and the other 41 after-kill calls failed over within about 1 ms. No job was lost. See [M4.5: remote inference path](#m45-remote-inference-path) and [Verified end-to-end behaviour (M3 Compose fault drill)](#verified-end-to-end-behaviour-m3-compose-fault-drill).
- **M6 benchmarks complete (hosted run):** the manual workflow [.github/workflows/m6-benchmark.yml](.github/workflows/m6-benchmark.yml) benchmarked the Compose stack on one GitHub-hosted runner: dynamic batching (S1), sustained jobs (S2), a rate-limiter burst (S3) and the synchronous prediction API (S4), with CPU and memory sampling. Run `52170024708` passed all 13 checks. See [M6: benchmark results](#m6-benchmark-results-hosted-run) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
- **Full test suite passed on a GitHub-hosted runner:** the manual workflow [.github/workflows/full-test-suite.yml](.github/workflows/full-test-suite.yml) ran the whole suite with real Redis and RabbitMQ in run `52178960410`. It tested application commit `b584a02` (`b584a0260dcbd72cee1505915d24a041a5f538a2`) from workflow commit `1444928` (`144492826a6f6b54b6dd04491ca71d81de52f7b8`). Result: **1,433 tests collected, 1,432 passed, 0 failed, 0 errors, 1 skipped**. The skipped test reads a Windows-only memory API and is expected to skip on Linux. See [Run tests](#run-tests).
- **Not implemented yet:** recovery exhaustion, orphaned-image cleanup, metrics for the API, WorkerManager and maintenance, alerting and dashboards, load balancing that accounts for other schedulers' live calls (equal loads are only broken at random, M5B1), automatic scaling of the schedulers, scaling to the PDF's 3 workers (the committed maximum is 2), multi-node Kubernetes, production deployment.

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

Since M4.5 the job can instead be processed by the separate **scheduler** process, which never loads the model and sends the image to a gRPC inference worker:

```text
Scheduler process (python -m app.workers.scheduler, no torch)
  job_consumer.consume (prefetch=1) ─▶ JobProcessor
     ─ 1. reserve worker ─▶ WorkerSelector ◀── Redis worker registry ◀── WorkerManager ◀── heartbeats every 3 s
     ─ 2. claim job in Redis (only once a worker is reserved; attempt +1, 30 s lease renewed every 10 s)
     ─ 3. read image ─▶ RemoteClassifier ─ gRPC Predict ─▶ gRPC inference worker(s)
                                                            (python -m app.workers.inference_server:
                                                             DynamicBatcher ─▶ MobileNetV2)
          (worker reservation released as soon as the call returns)
     ─ 4. store COMPLETED + predictions ─▶ delete image ─▶ ACK
```

Run **either** the local worker **or** the scheduler against a job queue, not both: both consume the same queue, so running both would split the jobs between local and remote inference.

| Process | Command | Loads the model | Responsibility |
|---|---|---|---|
| API | `python -m uvicorn app.main:app --no-proxy-headers` | yes, for `POST /v1/predict` | Accepts jobs (`POST /v1/jobs`), reports status, serves synchronous prediction; rate-limits both POST routes (M3R) |
| Local worker (option 1) | `python -m app.workers.inference_worker` | yes | Consumes jobs and runs MobileNetV2 itself |
| Scheduler (option 2) | `python -m app.workers.scheduler` | no | Consumes jobs, picks a registered worker, calls it over gRPC, stores the result |
| WorkerManager (option 2) | `python -m app.workers.worker_manager` | no | Receives worker heartbeats into the Redis worker registry |
| gRPC inference worker (option 2) | `python -m app.workers.inference_server` | yes | Runs dynamically batched MobileNetV2 inference for `Predict` calls |
| Maintenance (optional) | `python -m app.workers.maintenance` | no | Republishes stuck jobs (recovery sweep) |
| Redis, RabbitMQ | Docker Compose | – | Redis: job state, leases, results, worker registry. RabbitMQ: delivery, delayed retries, dead-lettering |
| Prometheus (optional, M4) | Docker Compose profile `monitoring` | no | Scrapes the metrics of the gRPC inference workers, the scheduler replicas and RabbitMQ; UI on `127.0.0.1:9090` |

All processes run from the same `.venv`, or each in its own container (see [Run in Docker](#run-in-docker-m4-containerization)). The API and the process that consumes jobs (local worker or scheduler) share the `data/images` folder; the gRPC inference workers receive the image bytes in the call and never read that folder. Design details, failure handling and the Redis/RabbitMQ contracts are in [docs/architecture.md](docs/architecture.md).

## Folder structure

```text
app/
  api/routes/
    health.py         GET /health
    prediction.py     POST /v1/predict (synchronous)
    jobs.py           POST /v1/jobs and GET /v1/jobs/{job_id}
  core/
    config.py         Settings from environment variables and .env
    grpc_options.py   gRPC message-size options shared by worker and clients (M4.3); client connection timeout (T2)
    media_types.py    Supported image types and image-reference naming
    clock.py          utc_now, the default clock (standard library only, M4.5a)
    metrics.py        Prometheus metrics and the metrics HTTP server (torch-free, M4 monitoring)
  models/
    image_classification_model.py   MobileNetV2 loading, top-five inference, batch inference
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
    worker_registry.py       Redis registry of gRPC inference workers and their health (M4.4)
    image_errors.py          InvalidImageError without torch/PIL imports (M4.5a)
    classifier.py            Classifier protocols and LocalClassifier (M4.5a, M4.5d2)
    inference_client.py      Async gRPC client for a worker's Predict, with error mapping (M4.5b)
    worker_selector.py       Least-loaded worker selection and reservations (M4.5c)
    remote_classifier.py     Remote inference on registry workers, with failover (M4.5d1)
  workers/
    job_processor.py         Per-message claim / ACK / retry decisions; local or remote classifier, reserve-before-claim
    lease_heartbeat.py       Renews a running job's Redis lease (heartbeat)
    job_consumer.py          Torch-free RabbitMQ consumer loop and ACK/DELAY handling (M4.5e)
    inference_worker.py      Local-model worker entry point (runs inference itself)
    scheduler.py             Scheduler process: consumer + remote inference on registry workers (M4.5e)
    maintenance.py           Maintenance process: runs the recovery sweep periodically
    batcher.py               Dynamic batching: groups concurrent requests for predict_batch (M4.2)
    inference_server.py      gRPC inference worker: Predict/Health and process lifecycle (M4.3)
    worker_manager.py        WorkerManager process: receives worker heartbeats into the registry (M4.4)
    worker_heartbeat.py      Heartbeat sender that runs inside each gRPC inference worker (M4.4)
  generated/
    inference_pb2.py         Generated protobuf message classes (do not edit)
    inference_pb2_grpc.py    Generated gRPC stubs and servicer bases (do not edit)
  main.py             FastAPI application and lifespan
proto/
  inference.proto     gRPC contract between scheduler and workers (M4)
scripts/
  benchmark_batch_inference.py   CPU benchmark of batch inference (M4.1)
  grpc_predict_smoke.py          Smoke-test client for a running gRPC worker (M4.3)
  load_test.py                   Async HTTP load generator for /v1/jobs and /v1/predict (M6a)
  benchmark_dynamic_batching.py  Dynamic batching benchmark against a running gRPC worker (M6b)
  sample_resources.py            CPU and memory sampler for containers and /metrics targets (M6c)
tests/                Unit tests (fakes) and Redis/RabbitMQ integration tests
docs/architecture.md  Architecture and design decisions
docs/DOCKER.md        Building and running the containerized stack (M4)
docs/BENCHMARKS.md    M6 benchmark report (hosted run 52170024708)
Dockerfile            Multi-stage build: core (torch-free) and ml (CPU PyTorch + weights) images
.dockerignore         Keeps .env, data/, caches and the venv out of the build context
docker-compose.yml    Redis and RabbitMQ; profiles "app" (application), "multi-worker" (second worker), "monitoring" (Prometheus)
prometheus.yml        Prometheus scrape configuration (workers, schedulers, RabbitMQ)
rabbitmq.conf         RabbitMQ memory alarm (256 MiB)
.env.example          Template for local credentials and optional settings
requirements.txt      Local development install (includes the two groups below, test and codegen tools)
requirements-core.txt Runtime dependencies of the torch-free services
requirements-ml.txt   Runtime dependencies of the API and inference workers (includes core)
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
| `POST /v1/jobs` | Submit one image (multipart field `file`, max 10 MB) | **202** `{"job_id", "status": "QUEUED", "status_url"}` + `Location` header · 400 empty/invalid image · 413 too large · 415 unsupported type · 429 rate limit exceeded (M3R) · 503 storage/Redis/RabbitMQ unavailable (503 with `job_id` if the queue outcome is unknown) |
| `GET /v1/jobs/{job_id}` | Read status and result | **200** `JobStatusResponse` · 404 unknown or expired · 422 not a UUID · 503 Redis unavailable · 500 corrupt record |
| `POST /v1/predict` | Synchronous prediction (unchanged) | as in M1, plus 429 rate limit exceeded and 503 when the rate limiter's Redis is unavailable (M3R) |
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

## M3R: API rate limiting

`POST /v1/jobs` and `POST /v1/predict` are protected by a Redis token bucket (`app/services/rate_limiter.py`). A pure ASGI middleware (`app/api/rate_limit.py`) checks it before FastAPI reads the upload, so a rejected client's image is never read.

- **Bucket:** at most 10 tokens (`RATE_LIMIT_CAPACITY`), refilled at 2 tokens per second (`RATE_LIMIT_REFILL_PER_SECOND`); each request takes one. A single Lua script reads Redis `TIME`, refills and takes the token, and Redis runs it atomically, so concurrent requests cannot overspend a bucket.
- **Limited routes:** only `POST /v1/jobs` and `POST /v1/predict`. `GET /health` and `GET /v1/jobs/{job_id}` are never limited.
- **Over the limit:** HTTP **429** `{"detail": "Rate limit exceeded. Retry after N second(s)."}` with a `Retry-After: N` header (whole seconds, at least 1).
- **Fail-closed:** if Redis is unreachable, both limited routes answer **503** `{"detail": "Rate limiting is temporarily unavailable. Please retry."}`. While rate limiting is on, `/v1/predict` therefore needs Redis too.
- **Off switch:** `RATE_LIMIT_ENABLED=false` removes the limit, and no limiter Redis client is created.
- **Client identity:** the bucket is keyed on the direct connection's peer address as uvicorn reports it, never on forwarded client-IP headers. Every API start command here (the run steps below, the `Dockerfile` `CMD`, `docker-compose.yml` and `k8s/api.yaml`) passes `--no-proxy-headers`: by default uvicorn trusts `X-Forwarded-For` from `127.0.0.1` and `::1`, which would let a local client choose its own bucket. Keep the flag if you start uvicorn another way.
- **Shared buckets:** all requests that reach the API from the same visible peer address share one bucket. Through `kubectl port-forward` or a Docker port mapping, your local clients normally all appear as one address. A burst of 20 submissions then gets 10 accepted and the rest 429 until tokens refill, so burst and load tests must pace their requests (no more than 2 per second after the first 10) or run the API with `RATE_LIMIT_ENABLED=false`.
- **Containers:** the local `ml-serving-ml:m4` image was rebuilt with M3R on 2026-12-27 (see below). Containers created before that, and the copy loaded into Kind, were created from the image built before M3R and do not rate-limit until they are recreated from (or, in Kind, loaded with) the rebuilt image. Compose and Kubernetes set no `RATE_LIMIT_*` variable, so the rebuilt image uses the defaults above.

### Container check (2026-12-27)

A manual check of the rebuilt image in the Compose `api` container. It is evidence for the behaviours listed, not an automated test.

- **Image:** `ml-serving-ml:m4` = `sha256:320b7e3ada3dbb4ddf7410bea2c50c5f93cf70d202599e7728995f81c00c7ae3`, built 2026-12-27 with HEAD at `ab43fe4`; its `CMD` includes `--no-proxy-headers`. Only the `ml` target was rebuilt; the image built before M3R was kept as `ml-serving-ml:m4-pre-m3r`.
- **Setup:** only Redis and the API ran. The API used `REDIS_DB=15`, set by a Compose override file kept outside the repository, so the API's Redis clients used DB 15; afterwards DB 0 held no `rate_limit:*` keys. RabbitMQ was stopped during the check (the requests used never reach it) and started again afterwards.
- **Health:** `GET /health` answered 200 from the host, and every health probe in the API's access log answered 200.
- **429:** empty `POST /v1/predict` requests (no file, so no inference and no job) answered 422 while they passed the limiter and 429 once the bucket was empty. Three bursts of 15 gave 11 × 422 then 4 × 429; 10 × 422, one 429, one 422 (a token refilled mid-burst), then 3 × 429; and 10 × 422 then 5 × 429.
- **Client identity:** uvicorn logged every host request from `172.18.0.1`, and the only bucket key seen was `rate_limit:172.18.0.1`, so the host requests in this check shared one bucket.
- **503 fail-closed:** with Redis frozen by `docker pause ml-serving-redis`, a request answered 503 `{"detail": "Rate limiting is temporarily unavailable. Please retry."}`, and the API logged the warning "Rate limiter unavailable; rejecting request". After `docker unpause` the next request answered 422 again.
- **Clean-up:** DB 15 was back to 0 keys after the keys expired; DB 0 had no `rate_limit:*` keys. The API container was stopped after the check; the dead-letter queue still holds its 1 earlier message.
- **Not verified in the container:**
  - the `Retry-After` header and the exact 429 body;
  - forged `X-Forwarded-For` headers (covered only by the local uvicorn run and the tests);
  - how long the 503 takes;
  - `/health` during the Redis pause;
  - `POST /v1/jobs`;
  - the disabled switch;
  - the Kubernetes API.

The settings are listed in `.env.example`. Redis keys are `rate_limit:<client address>` hashes that expire about 6 s after their last use; see [docs/architecture.md](docs/architecture.md) section 15.

## M4.0: gRPC contract

In M4 the job scheduler hands jobs to inference workers over gRPC, a fast binary protocol with a strict, shared contract. M4.0 itself added only that contract and its generated code; the later M4 steps use it (the M4.3 worker serves it, the M4.4 WorkerManager serves its heartbeat RPC, and the M4.5 `InferenceClient` calls `Predict`).

**The `.proto` file.** [proto/inference.proto](proto/inference.proto) is the single source of truth for what the scheduler and workers send each other: the message types, their numbered fields, and the services with their methods (package `mlserving.inference.v1`). Field numbers identify fields on the wire, so they are never reused or renumbered; new fields get new numbers.

**Services.**

- `Inference` (served by each inference worker):
  - `Predict(PredictRequest) → PredictResponse`: classify one image. The request carries the `job_id` and the raw image bytes; the response echoes the `job_id` and lists the predictions (`label`, `score`), best first.
  - `Health(HealthRequest) → HealthResponse`: whether the worker accepts inference traffic (`SERVING`, `NOT_SERVING`; an unset value means not serving).
- `WorkerManager` (served by the separate WorkerManager process since M4.4, `app/workers/worker_manager.py`):
  - `Heartbeat(HeartbeatRequest) → HeartbeatResponse`: a worker's periodic liveness and load report (`worker_id`, `active_jobs`, `capacity`, and since M4.4 `address`: the `host:port` where the worker serves `Inference`); the response says whether it was `accepted`. Adding `address` as a new field number (4) is backward compatible: a heartbeat without it decodes with an empty address.

**Generated files.** `grpc_tools.protoc` turns the contract into Python in `app/generated/`:

- `inference_pb2.py`: the message classes (`PredictRequest`, `HeartbeatRequest`, ...) and the `ServingStatus` enum, with serialization to and from bytes.
- `inference_pb2_grpc.py`: the client stubs (`InferenceStub`, `WorkerManagerStub`), the servicer base classes a server overrides (`InferenceServicer`, `WorkerManagerServicer`) and the `add_*Servicer_to_server` helpers. Its docstrings come from the comments in the `.proto` file.

They import only `grpc` and `protobuf` (never torch) and must not be edited by hand. They are generated code, so they are exempt from the project's docstring rule.

**Regenerating.** After changing `proto/inference.proto`, run from the project root (virtual environment active):

```cmd
python -m grpc_tools.protoc --proto_path=app/generated=proto --python_out=. --grpc_python_out=. app/generated/inference.proto
```

The `app/generated=proto` mapping makes the generated code import itself as `from app.generated import inference_pb2`, so it works from the project root without editing. `tests/test_grpc_contract.py` regenerates the code into a temporary folder and fails if the committed files differ, so a forgotten regeneration is caught.

## M4.1: batch inference

**Batch inference is not dynamic batching.** Batch inference (M4.1) is the model's ability to classify several images in one forward pass when a caller hands it a list. Dynamic batching (M4.2, [below](#m42-dynamic-batching)) is the worker-side component that *collects* separate requests arriving within a short window and then calls batch inference. `/v1/predict` and the current RabbitMQ worker still classify one image at a time.

`MobileNetV2Classifier.predict_batch(images)` (also `InferenceService.predict_batch`):

1. Preprocesses each image separately with the existing `ImagePreprocessor` (decode, RGB, resize 232, center-crop 224, normalize), so every valid image becomes a `[3, 224, 224]` tensor.
2. An image that cannot be decoded does not stop the batch: it becomes that position's `InvalidImageError`, and the other images continue.
3. Stacks the valid tensors into `[N, 3, 224, 224]` and runs **one** forward pass, giving `[N, 1000]` logits.
4. Ranks each row independently (softmax, top 5) with the same private helper `predict` uses, so labels and scores are produced identically.
5. Returns one `BatchItemResult` per input, **in input order**: either `predictions` or `error`.

An empty batch, or one where every image is invalid, runs no forward pass. If the forward pass itself fails there is no single bad image, so the whole batch fails: the classifier raises, and `InferenceService.predict_batch` turns it into `InferenceServiceError`, the same temporary-error type as `predict`. A batch of one gives the same labels as `predict`, with scores equal to within floating-point rounding.

**CPU threads.** `TORCH_NUM_THREADS` (default 4, the torch default on the development laptop) sets PyTorch's CPU thread count once at startup in the API (`create_inference_service`) and the worker (`create_job_processor`), never per request. Lower it when several workers share the CPU, for example 2 each for two workers on a 4-core machine.

### Batch inference benchmark

[scripts/benchmark_batch_inference.py](scripts/benchmark_batch_inference.py) measures `predict_batch` on this laptop's CPU for batch sizes 1, 4, 8 and 16 with 4 and 2 PyTorch threads (8 configurations).

- **What is timed:** one `predict_batch` call on the whole batch, end to end: JPEG decode, preprocessing, one stacked forward pass, top-5 ranking. The input is deterministic synthetic 640×480 JPEGs generated in memory (fixed seed; nothing is downloaded, no user data).
- **Batch latency** is the time for the whole batch (median and p95 over 20 timed calls, after 3 untimed warm-up calls; p95 is the nearest-rank value, i.e. the 19th of 20). **Per-image latency** is median batch latency ÷ batch size. **Throughput** is batch size ÷ median batch latency, in images per second.
- **Memory:** the process working set right after the model loads (baseline) and the process's peak working set at the end, read with the Windows `GetProcessMemoryInfo` API. This counts PyTorch's native memory, which `tracemalloc` cannot see.
- **Isolation:** every configuration runs in its own fresh Python process, one after another (never in parallel), so memory figures are per configuration. A configuration that takes longer than `--timeout` (default 300 s) is killed and reported as failed; the others still run.

Run from the project root with the virtual environment active. Close heavy applications and keep the laptop on mains power; the Docker containers can stay idle. The full run takes a few minutes.

```cmd
REM All 8 configurations
python scripts\benchmark_batch_inference.py

REM One configuration (batch size 8, 2 threads)
python scripts\benchmark_batch_inference.py --batch-sizes 8 --threads 2

REM Optional: save raw results, change iterations or timeout
python scripts\benchmark_batch_inference.py --json benchmark_results.json --iterations 30 --timeout 600
```

The script prints a Markdown table like the one below and exits with code 1 if any configuration failed.

**Results (measured).** The full benchmark (all 8 configurations, default settings: 3 warm-up and 20 timed calls, 640×480 synthetic JPEGs) was run twice on the development laptop. The two runs are reported separately below; they are **not averaged or combined**.

Environment: Python 3.11.9, torch 2.14.1+cpu, torchvision 0.29.1+cpu, Windows, 8 logical CPUs.

| Batch size | Threads | Run 1 median (ms) | Run 1 p95 (ms) | Run 1 throughput (images/s) | Run 1 peak (MiB) | Run 2 median (ms) | Run 2 p95 (ms) | Run 2 throughput (images/s) | Run 2 peak (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 49.5 | 355.0 | 20.2 | 326 | 58.3 | 78.6 | 17.2 | 299 |
| 4 | 4 | 254.5 | 784.0 | 15.7 | 386 | 204.9 | 272.2 | 19.5 | 386 |
| 8 | 4 | 400.5 | 518.0 | 20.0 | 424 | 464.8 | 674.4 | 17.2 | 422 |
| 16 | 4 | 755.7 | 1242.6 | 21.2 | 557 | 1151.7 | 1930.7 | 13.9 | 555 |
| 1 | 2 | 53.2 | 77.3 | 18.8 | 328 | 67.9 | 151.2 | 14.7 | 328 |
| 4 | 2 | 173.0 | 203.8 | 23.1 | 387 | 269.8 | 571.2 | 14.8 | 387 |
| 8 | 2 | 386.1 | 452.6 | 20.7 | 420 | 596.3 | 1409.2 | 13.4 | 421 |
| 16 | 2 | 811.6 | 1063.4 | 19.7 | 554 | 1326.8 | 2170.7 | 12.1 | 557 |

Median and p95 are **batch** latencies (time for the whole batch); throughput is batch size ÷ median batch latency.

How to read these numbers:

- **The runs varied, and the reason has not been established.** Run 2 had a higher median batch latency than Run 1 in 7 of the 8 configurations (all except batch 4 with 4 threads), and several p95 values are far above their medians (for example batch 1 with 4 threads in Run 1: median 49.5 ms, p95 355.0 ms), which points to occasional slow calls. Possible factors such as CPU frequency and thermal behaviour, power settings or background activity were not measured, so none of them is confirmed.
- **Batching did not consistently improve throughput in these runs.** Throughput stayed between 12.1 and 23.1 images/s across all configurations. In Run 1 it was roughly flat across batch sizes; in Run 2 it was lower for larger batches. These measurements therefore do not show a throughput gain from batching on this laptop; the timed path includes per-image JPEG decode and preprocessing, not only the stacked forward pass.
- **Thread count:** neither 4 nor 2 threads was consistently faster across both runs.
- **Peak memory includes model loading, not just inference.** It is the peak working set of the whole benchmark process (Windows cannot reset the peak counter), so it covers Python, torch and model loading as well as inference. It was very similar in both runs and grew with batch size, from about 300–330 MiB at batch 1 to about 555 MiB at batch 16.
- These are measurements of one laptop at two points in time, not general performance claims.

## M4.2: dynamic batching

In M4, many separate `Predict` calls will reach a worker at about the same time, each carrying one image. Running each one alone wastes the model's ability to process several images in one pass (M4.1). `DynamicBatcher` sits in between: callers `await batcher.submit(image)`, the batcher collects the waiting requests into a batch, calls `InferenceService.predict_batch` once, and gives every caller its own answer.

```text
caller A ─submit─┐
caller B ─submit─┼─▶ pending list ──flush when 4 waiting OR oldest waited 10 ms──▶ predict_batch([A,B,C]) in a worker thread
caller C ─submit─┘                                                                   │
            A ◀─ predictions      B ◀─ InvalidImageError (bad image)      C ◀─ predictions
```

- **When a batch is sent:** as soon as `DYNAMIC_BATCH_MAX_SIZE` requests (default 4) are waiting, or when the oldest waiting request has waited `DYNAMIC_BATCH_MAX_WAIT_MS` (default 10 ms). A lone request is therefore delayed by at most about 10 ms plus the time of any batch already running. These are starting values, not tuned ones: the M4.1 benchmark did not show a clear best batch size on this laptop.
- **One batch at a time:** a single background task runs the batches one after another, and inference runs in a worker thread so the event loop stays responsive. Requests that arrive while a batch is running form the next batch.
- **Results go to the right caller,** in arrival order. An undecodable image fails only its own caller (`InvalidImageError`); a failure of the whole batch gives every caller in it an `InferenceServiceError`.
- **Shutdown:** `close()` stops accepting requests (`BatcherClosedError`), runs the requests that are already waiting without waiting for the window, and stops the loop. With a timeout, callers still waiting when it expires get `BatcherClosedError`; no caller is ever left waiting forever. A running inference thread cannot be stopped (Python limitation) and finishes in the background.
- **Used by the gRPC worker:** the M4.3 inference server calls `submit` from its `Predict` handler and logs one line per batch (`Running batch of N image(s).`). The RabbitMQ worker and `/v1/predict` do not use it.

## M4.3: gRPC worker server

**Status: complete.** The unit tests and the in-process gRPC tests pass with a fake model, and the manual smoke test (below) passed 5/5 checks against the real MobileNetV2 model; see [Verified end-to-end behaviour (M4.3)](#verified-end-to-end-behaviour-m43).

In M4 the scheduler sends each job's image to an inference worker over gRPC. M4.3 builds that worker: a separate process that owns the model and a `DynamicBatcher`, and serves the `Inference` service from `proto/inference.proto`. It never reads or writes Redis or RabbitMQ: it only classifies the image it is sent and echoes the `job_id`. Job state and results stay with the caller: on the M4.5 remote path that is `JobProcessor` in the scheduler process, through `RemoteClassifier` (see [M4.5](#m45-remote-inference-path)). The smoke-test client can also call it directly. Since M4.4 the worker also reports itself to the WorkerManager with a heartbeat; see [M4.4](#m44-worker-registry-and-heartbeats).

```text
gRPC client ──Predict(job_id, image)──▶ InferenceGrpcServicer ──validate──▶ DynamicBatcher.submit ──▶ predict_batch (worker thread)
            ◀─PredictResponse(job_id, predictions) / gRPC status──┘
```

**RPCs** (`app/workers/inference_server.py`, `InferenceGrpcServicer`):

- `Predict`: checks the request first (`job_id` must be a UUID; the image must be non-empty and at most `MAX_UPLOAD_BYTES`), then submits the image to the batcher and maps the result to `PredictResponse`: the same `job_id`, and one `Prediction(label, score)` per class, best first (five for MobileNetV2). The model's internal `class_id` is not sent.
- `Health`: `SERVING` while the worker accepts `Predict` calls; `NOT_SERVING` once shutdown has begun or the batcher is closed. It reports the process state only: a hung inference thread does not change it.

**Status codes.** Client-facing details are fixed, generic strings; exception text and stack traces go only to the worker log.

| Outcome | gRPC status |
|---|---|
| `job_id` not a UUID, empty image, image larger than `MAX_UPLOAD_BYTES` (checked before the batcher) | `INVALID_ARGUMENT` |
| image cannot be decoded (`InvalidImageError`, only this request fails) | `INVALID_ARGUMENT` |
| the whole batch failed (`InferenceServiceError`) | `INTERNAL` |
| worker shutting down, or batcher closed (`BatcherClosedError`) | `UNAVAILABLE` |
| any unexpected error | `INTERNAL` ("Internal worker error.") |
| more than `WORKER_MAX_CONCURRENT_RPCS` calls at once (rejected by gRPC itself) | `RESOURCE_EXHAUSTED` |
| a request message larger than the gRPC message limit (rejected by gRPC itself) | `RESOURCE_EXHAUSTED` |

**Configuration** (optional, in `.env`; defaults shown):

| Variable | Default | Meaning |
|---|---|---|
| `WORKER_GRPC_HOST` | `127.0.0.1` | Listen address (localhost only by default) |
| `WORKER_GRPC_PORT` | `50051` | Listen port |
| `WORKER_MAX_CONCURRENT_RPCS` | `16` | Calls handled at once; more get `RESOURCE_EXHAUSTED` |
| `WORKER_SHUTDOWN_GRACE_SECONDS` | `10` | How long shutdown waits for in-flight calls and the batcher |
| `DYNAMIC_BATCH_MAX_SIZE` / `DYNAMIC_BATCH_MAX_WAIT_MS` | `4` / `10` | Batcher limits (M4.2) |
| `TORCH_NUM_THREADS` | `4` | PyTorch CPU threads, set once before the model loads (M4.1) |

**Message-size limit.** gRPC refuses messages above 4 MB by default, which is smaller than the 10 MB upload limit. The worker therefore sets both its send and receive limits to `MAX_UPLOAD_BYTES + 1 MiB` (10 MiB + 1 MiB = 11,534,336 bytes by default; `Settings.grpc_max_message_bytes`). The extra 1 MiB leaves room for the `job_id` and protobuf framing, so a maximum-size image always fits, and the image size itself is still checked against `MAX_UPLOAD_BYTES`. Clients must use the same limits; `app/core/grpc_options.py` (`grpc_message_options`) provides them without importing torch.

**Startup** (in this order, so the worker never reports `SERVING` before it can answer):

1. Load and validate the settings; an invalid value stops the process with one clear error line, before the model is loaded.
2. Set the PyTorch thread count, then load MobileNetV2 (in a thread, so the event loop stays free).
3. Start the `DynamicBatcher`.
4. Build the gRPC server with the message limits and `WORKER_MAX_CONCURRENT_RPCS`, register the servicer, bind the address, start it, and log the actual address (`Inference worker serving on 127.0.0.1:50051 ...`).

If any step fails (for example the port is already in use), everything already started is closed again and the process exits with code 1.

**Graceful shutdown** (Ctrl+C or SIGTERM):

1. **Stop accepting:** `Health` turns `NOT_SERVING` and new `Predict` calls get `UNAVAILABLE` at once. Since M4.4 the worker then stops its periodic heartbeats and sends one final heartbeat with capacity 0 (DRAINING), bounded by its 2 s deadline.
2. **Drain:** the gRPC server keeps running for up to `WORKER_SHUTDOWN_GRACE_SECONDS` while calls already in progress finish, with the batcher still working. (Calling gRPC's own `stop(grace)` immediately would leave new calls hanging until their deadline instead of answering `UNAVAILABLE`, so the worker drains first.)
3. **Stop gRPC** with a short 1 s grace (calls still running after the drain are cancelled), then **close the batcher**: requests still waiting are run, or released after the grace period, so no batcher caller is left waiting.
4. Log `Inference worker stopped.`

With hung calls, shutdown can take up to about twice the grace period plus 1 s (about 21 s by default).

**Run the worker** (Command Prompt, virtual environment active; no Redis or RabbitMQ needed):

```cmd
python -m app.workers.inference_server
```

Stop the RabbitMQ worker (`app.workers.inference_worker`) first when testing on this laptop: each process loads its own copy of the model (about 340 MB).

Since M4.4 the worker sends heartbeats by default. Either start the WorkerManager first (see [M4.4](#m44-worker-registry-and-heartbeats); it needs Redis), or, to test the worker alone, turn heartbeats off for that terminal:

```cmd
set WORKER_HEARTBEAT_ENABLED=false
python -m app.workers.inference_server
```

Without a manager and with heartbeats on, the worker still starts and serves normally but logs a throttled warning (at most one every 30 s) that the manager is unreachable.

**Smoke test** (a second Command Prompt, with the worker running):

```cmd
python scripts\grpc_predict_smoke.py
python scripts\grpc_predict_smoke.py --host 127.0.0.1 --port 50051 --timeout 30
```

The client loads no model and never touches Redis or RabbitMQ. It uses deterministic Pillow-generated JPEGs (nothing is downloaded) and the project's message limits, prints PASS or FAIL for five checks, and always closes its channel:

1. `Health` returns `SERVING`.
2. One JPEG gets a response with its own `job_id` and five labelled predictions (scores in [0, 1], best first).
3. Eight concurrent `Predict` calls with different images each get their own `job_id`, and each top-1 label matches a one-at-a-time request for the same image (scores within 0.001, because batched kernels can change the last decimals). The worker log should show batches larger than one image.
4. Corrupt bytes are answered with `INVALID_ARGUMENT`.
5. `Health` is still `SERVING`.

Exit code 0 means every check passed, 1 that a check failed, 2 that the worker could not be reached.

**Limitations.**

- **Plaintext gRPC, no authentication or TLS.** Anyone who can reach the port can call the worker, which is why it listens on `127.0.0.1` by default. Do not bind it to a public address.
- **A hung inference thread cannot be forcibly terminated.** Python cannot stop a thread that is already running. After shutdown has given up on it, its result is discarded, but the process only exits once the thread finishes; a truly hung inference requires killing the process.
- **Connected to the job pipeline through the scheduler** (M4.5e): the scheduler's `RemoteClassifier` calls this worker. The worker registry and heartbeats were added in M4.4.

## M4.4: worker registry and heartbeats

**Status: implemented and verified on the real stack** (see [Verified end-to-end behaviour (M4.4)](#verified-end-to-end-behaviour-m44)). Since M4.5, `WorkerSelector` reads it to find healthy workers and pick the least loaded one (see [M4.5](#m45-remote-inference-path)).

Choosing a worker needs to know which gRPC inference workers exist, where they listen and how busy they are. M4.4 adds three pieces:

- **Worker registry** (`app/services/worker_registry.py`, `WorkerRegistry`): stores each worker's latest report in Redis (worker ID, address, active jobs, capacity, state, time of registration and of the last heartbeat) and classifies its health. Each heartbeat is written by one atomic Lua script, and all times come from Redis' own clock.
- **WorkerManager** (`app/workers/worker_manager.py`): a separate, small process serving the `WorkerManager.Heartbeat` RPC on `127.0.0.1:50052`. It validates each heartbeat and stores it in the registry. It loads no model and no PyTorch, and never connects to RabbitMQ.
- **Heartbeat sender** (`app/workers/worker_heartbeat.py`, `WorkerHeartbeatSender`): runs inside each gRPC inference worker. Once the worker is serving, it sends a heartbeat at once and then every 3 s, with:
  - a worker ID that is new for every process start (`<hostname>-<pid>-<8 random hex digits>`);
  - the worker's real address, including the real port when port 0 was used;
  - `active_jobs`: the number of `Predict` calls in progress at that moment;
  - `capacity`: `WORKER_MAX_CONCURRENT_RPCS` (16 by default), or 0 when shutting down.

```text
gRPC inference worker ──Heartbeat(worker_id, address, active_jobs, capacity) every 3 s──▶ WorkerManager ──Lua──▶ Redis registry
                                                                                                         (read by WorkerSelector, M4.5)
```

**Worker health** (decided from the last heartbeat's age on the Redis clock):

| Health | Meaning |
|---|---|
| `HEALTHY` | last heartbeat at most 10 s old, capacity above 0: can take new work |
| `DRAINING` | last heartbeat at most 10 s old, capacity 0: shutting down, finishing its calls, takes no new work |
| `UNRESPONSIVE` | last heartbeat more than 10 s old: crashed, hung, cut off, or the manager is down |

A record disappears 30 s after its last heartbeat. A heartbeat for a worker ID that is still live at a different address is refused (`accepted=False`); a new worker ID reporting an address that another ID owns replaces the old record (a restarted worker on the same port). Details are in [docs/architecture.md](docs/architecture.md) §13.

**Heartbeat RPC status codes** (WorkerManager):

| Outcome | Response |
|---|---|
| heartbeat stored (new or updated record) | `accepted=True` |
| worker ID already live at another address | `accepted=False` |
| invalid worker ID, address or load | `INVALID_ARGUMENT` |
| Redis unreachable or failing, or manager shutting down | `UNAVAILABLE` |
| any unexpected error | `INTERNAL` (generic message; details only in the manager log) |

**When the manager or Redis is unavailable,** the worker keeps starting and serving inference normally: heartbeats never block or stop it. Failed heartbeats are retried every 3 s and logged as a throttled warning, at most one every 30 s with a count of suppressed warnings, for example `Heartbeat to worker manager 127.0.0.1:50052 failed: gRPC UNAVAILABLE (manager unreachable or not serving); inference continues, retrying every 3 s.` When heartbeats succeed again, the worker logs `Worker manager reachable again after N failed heartbeat(s).` Meanwhile its registry record goes UNRESPONSIVE after 10 s and disappears after 30 s, so the worker cannot be discovered through the registry until the manager is back.

**Configuration** (optional, in `.env`; defaults shown):

| Variable | Default | Used by | Meaning |
|---|---|---|---|
| `WORKER_MANAGER_HOST` | `127.0.0.1` | manager and workers | Address the manager binds, and the host workers dial |
| `WORKER_MANAGER_PORT` | `50052` | manager and workers | Manager port |
| `WORKER_MANAGER_SHUTDOWN_GRACE_SECONDS` | `5` | manager | How long shutdown waits for heartbeats in progress |
| `WORKER_HEARTBEAT_INTERVAL_SECONDS` | `3` | manager and workers | Time between heartbeats |
| `WORKER_HEARTBEAT_TIMEOUT_SECONDS` | `10` | manager | Heartbeat age after which a worker is UNRESPONSIVE; must be more than twice the interval. The record TTL is 3 × this (30 s) |
| `WORKER_HEARTBEAT_ENABLED` | `true` | workers | Set `false` to run a worker without a manager |
| `WORKER_ADVERTISE_HOST` | empty | workers | Host the worker reports in its address; empty means `WORKER_GRPC_HOST`. Required if the worker binds a wildcard such as `0.0.0.0` |

Each heartbeat RPC has a deadline of 80 % of the interval, at most 2 s. Invalid values stop the process at startup with one clear error line (for a worker, before the model loads).

**Run it** (each in its own Command Prompt, virtual environment active; Redis must be running for the manager):

```cmd
python -m app.workers.worker_manager
python -m app.workers.inference_server
```

The manager logs `Worker manager serving on 127.0.0.1:50052`; the worker logs `Sending heartbeats as <worker_id> (address 127.0.0.1:50051, capacity 16) to 127.0.0.1:50052 every 3 s.` Ctrl+C stops either one gracefully. A stopping worker first reports DRAINING; a stopping manager answers new heartbeats with `UNAVAILABLE`, lets heartbeats in progress finish (up to 5 s), then closes its Redis connection.

**Limitations** (details in [docs/architecture.md](docs/architecture.md) §13.7):

- **The manager is a single point of failure.** If it is down, every record expires and no worker can be discovered, although the workers keep serving. It keeps no state of its own, so restarting it restores the registry within one heartbeat; a second instance is also safe, because the registry script is atomic.
- **Plaintext gRPC without authentication,** like the inference worker. Anything that can reach port 50052 can register or replace a worker, which is why it listens on `127.0.0.1` by default.
- **Address takeover trusts the reported address.** Two misconfigured live workers reporting the same address would keep replacing each other's record.
- **Redis Cluster is not supported:** the heartbeat script builds other workers' key names itself.
- **A long drain shows UNRESPONSIVE.** After its final DRAINING heartbeat a stopping worker sends no more, so if finishing its calls takes longer than 10 s, its record shows UNRESPONSIVE until it expires.
- **A slow manager can delay worker shutdown** by up to the 2 s heartbeat deadline, because the DRAINING heartbeat is sent before the drain.
- **Worker and manager timing are not cross-checked.** Both read the same `.env`, but nothing stops a worker's interval from being too long for the manager's timeout, which would make its health flip between HEALTHY and UNRESPONSIVE.
- **A manager bound to a wildcard address cannot be dialled:** workers dial `WORKER_MANAGER_HOST` itself, so it must be a concrete host such as `127.0.0.1`.
- **On Windows a stopped manager can be reported as `UNAVAILABLE` or `DEADLINE_EXCEEDED`:** Windows takes about 2 s to refuse a connection to a closed port, about the same as the 2 s heartbeat deadline. Both messages are accurate.
- **A hung inference thread still looks HEALTHY:** heartbeats run on the event loop, which keeps running. Only `active_jobs` staying high shows it.

## M4.5: remote inference path

**Status: complete.** The remote path runs in the separate scheduler process (`python -m app.workers.scheduler`, M4.5e). Unit tests cover each part; live in-process integration tests run it against real Redis, RabbitMQ and gRPC servers with fake predictors, including through the real `create_scheduler()` factory; and a separate-process run used the real MobileNetV2 worker (see [Verified end-to-end behaviour (M4.5d3)](#verified-end-to-end-behaviour-m45d3) and [(M4.5e)](#verified-end-to-end-behaviour-m45e)). `python -m app.workers.inference_worker` still runs inference locally for anyone who does not start the scheduler. Full details: [docs/architecture.md](docs/architecture.md) section 14.

M4.5 lets the job pipeline send each job's image to one of the registered gRPC inference workers instead of running the model itself:

- **Torch-free `JobProcessor` (M4.5a):** it now depends only on a small `Classifier` protocol (`classify(image_bytes, *, job_id)`), so it imports no torch, torchvision, PIL or FastAPI. The RabbitMQ worker wraps its local `InferenceService` in `LocalClassifier`, which runs it in a thread exactly as before.
- **gRPC client (M4.5b):** `InferenceClient` calls a worker's `Predict` with a 30 s deadline and turns gRPC status codes into errors (table below).
- **Worker connection timeout (T2):** each attempt to open a connection to a worker may take at most 5 s (`DEFAULT_CONNECT_TIMEOUT_MS = 5000`, set through the gRPC channel option `grpc.min_reconnect_backoff_ms`, which gRPC uses as its minimum connect timeout despite the name). Before T2, gRPC's default of 20 s applied. This is separate from the 30 s call deadline: the connection timeout only limits setting up the connection, and inference on a connected worker still has the full 30 s. A connection attempt that runs out of time fails with `UNAVAILABLE` before the request reaches any worker, so the job fails over in the same attempt. Local tests against a TCP server that accepts connections but never answers verify this: the call fails after about 5 s (measured 5.0 s), a job on that address completes on attempt 1 on the other worker after about 5.1 s, and a second call on the failed connection fails at once. Drill run #5 confirmed it against a killed Docker worker container: the one new connection attempt to the dead worker failed over after 5.003 s instead of 20 s (see [Verified end-to-end behaviour (M3 Compose fault drill)](#verified-end-to-end-behaviour-m3-compose-fault-drill)).
- **Least-loaded selection (M4.5c):** `WorkerSelector` reads the M4.4 registry (at most once per second) and picks a HEALTHY worker that is not full, lowest load relative to its limit first. Workers that tie for the lowest load are chosen between at random (M5B1; before that, the lowest worker ID won every tie). A worker's load is `max(reported active_jobs, calls this process has in flight)`, so nothing is counted twice. Each choice is a `Reservation` that is released when the call ends.
- **Remote classifier with failover (M4.5d1):** `RemoteClassifier` reserves a worker and calls it through `InferenceClientPool` (one reused client per worker address). If the worker is unreachable or overloaded, it tries one other worker within the same attempt (at most 2 calls).
- **Reserve before claim (M4.5d2):** `JobProcessor` reserves a worker *before* claiming the job in Redis, so a job never uses an attempt when no worker could run it. No free worker: the message is delayed (`JOB_BUSY_DELAY_MS`, 5 s by default) without claiming. Worker registry down: the message is requeued after 5 s, also without claiming. The reservation is released on every outcome.
- **Torch-free consumer (M4.5e):** the RabbitMQ consumer loop (`consume`, `handle_delivery`, the delayed-copy publishing) moved unchanged from `inference_worker.py` to `app/workers/job_consumer.py`, which imports no torch, torchvision, PIL or FastAPI. `inference_worker` re-exports the moved names, so existing imports keep working, and the local worker behaves exactly as before.
- **Scheduler process (M4.5e):** `python -m app.workers.scheduler` builds the remote stack with `create_scheduler()` (`JobStore`, the Redis `WorkerRegistry` the WorkerManager writes, `WorkerSelector`, `InferenceClientPool`, `RemoteClassifier`, `JobProcessor`) and runs the shared consumer. It reconnects after a lost RabbitMQ connection (every 5 s), refuses to start with invalid lease, registry or shutdown settings (`Scheduler failed to start: …`, exit code 1), and closes the client pool, the registry and the job store, in that order, when it stops. It loads no torch; the separate-process run confirmed that no torch DLL is loaded in its process.
- **Graceful shutdown (M4.5e):** on Ctrl+C or SIGTERM the scheduler stops taking messages. A job already being processed may finish (result stored, then ACK) for up to `SCHEDULER_SHUTDOWN_GRACE_SECONDS` (default 35 s: the 30 s gRPC call deadline plus a margin). After that it is cancelled and **never ACKed**: RabbitMQ redelivers it, and the usual lease and retry rules apply. A message that arrived as shutdown began is returned to the queue unprocessed. If the broker stops answering while the scheduler closes, a cancelled consumer gets a fixed 5 s cleanup window before it is cancelled a second time, so shutdown ends at most about 7 s after the grace period.

| gRPC outcome | Client error | Job outcome |
|---|---|---|
| `INVALID_ARGUMENT` (undecodable image) | `InvalidImageError` | permanent failure: FAILED, message to the DLQ |
| `UNAVAILABLE`, `CANCELLED`, client closed | `WorkerUnavailableError` | fail over to another worker, same attempt |
| `RESOURCE_EXHAUSTED` | `WorkerOverloadedError` | fail over to another worker, same attempt |
| `DEADLINE_EXCEEDED` | `InferenceTimeoutError` | temporary failure: attempt counted, retried after 5 s, then 15 s; FAILED after the third attempt |
| `INTERNAL` (e.g. a whole batch failed), other | `RemoteInferenceError` | temporary failure: attempt counted, retried after 5 s, then 15 s; FAILED after the third attempt |

The gRPC workers never touch Redis or RabbitMQ; claims, leases, attempts, results, retries and the DLQ work exactly as before (M2–M3.4).

**Fault tolerance (M3) on this path** (details in [docs/architecture.md](docs/architecture.md) §14.12):

- **Relation to the reference PDF:** as in the PDF's request flow, the scheduler consumes the RabbitMQ message without ACK and dispatches the inference over gRPC. The PDF's Fault Tolerance and MTTR text conflicts with that flow: it describes workers acknowledging RabbitMQ messages and the broker re-queuing a crashed worker's jobs. Here, **RabbitMQ redelivery** recovers a scheduler crash: the job is redelivered and, once the 30 s lease expires, run as the next attempt. **gRPC failover** recovers an inference-worker crash: another worker is called in the same attempt. RabbitMQ's `consumer_timeout` does not determine worker-crash recovery time.
- **Dead workers look HEALTHY for a while:** heartbeats every 3 s, UNRESPONSIVE after 10 s without one. A worker that just died can still be chosen for up to about 11 s (7–10 s plus the 1 s registry cache). Calls to it fail over, or, if no other worker is free, count as a failed attempt and are retried after 5 s, then 15 s. If the dead worker's address does not answer at all (as after its container is killed in the M3 drill), a new call waits for the 5 s connection timeout before it fails over (T2; before T2, 20 s). The 5 s figure is verified locally and, against a killed container, in drill run #5 (5.003 s). A worker's inference thread can hang while its heartbeats keep running on the event loop, so the worker stays HEALTHY; its calls end at the 30 s deadline and are retried as a new attempt, not failed over.
- **The WorkerManager is a single point of failure:** while it is down, workers keep serving, but within 10 s none is HEALTHY. New jobs are then delayed every 5 s without using an attempt, until the manager is back and the workers re-register (within 3 s).
- **RabbitMQ `consumer_timeout`:** not set by the project. The running broker (RabbitMQ 4.4.2) uses the default of 30 minutes (checked read-only on 2026-12-26). A scheduler holds a message for at most minutes, so normal operation never reaches it; it only affects a delivery that never finishes on a live connection. A killed process's message is requeued at once.
- **Verified** by live in-process tests (real Redis, RabbitMQ and gRPC, fake predictors): a worker stopped during a call, a consumer stopped while holding a job, and dead-lettering of malformed and missing-image jobs. The PDF's `docker kill` container drill **passed** on a GitHub-hosted runner (run #4 `52096571124`, and run #5 `52106235593` with T2): a worker and a scheduler were killed with `docker kill` during active jobs with no job lost, and both kinds of bad message were dead-lettered. See [Verified end-to-end behaviour (M3 Compose fault drill)](#verified-end-to-end-behaviour-m3-compose-fault-drill).

**Run it** (each in its own Command Prompt, virtual environment active, after Redis, RabbitMQ and the API; do **not** run `app.workers.inference_worker` at the same time):

```cmd
python -m app.workers.worker_manager
python -m app.workers.inference_server
python -m app.workers.scheduler
```

The scheduler logs `Scheduler started: consuming 'ml.jobs.image_classification', remote workers from the registry (...)`, then `Worker consuming from 'ml.jobs.image_classification' (prefetch=1).`, and one line per job (`Job <id>: attempt 1/3 started.`, `Job <id>: completed.`). More gRPC inference workers can be started on other ports (`set WORKER_GRPC_PORT=50061`), each loading its own model; the scheduler finds them through the registry. The scheduler reads the registry from Redis directly, so it must use the same `REDIS_HOST`/`REDIS_DB` as the WorkerManager, and it must use the API's `IMAGE_STORAGE_DIR`.

**Scheduler setting** (optional, in `.env`):

| Variable | Default | Meaning |
|---|---|---|
| `SCHEDULER_SHUTDOWN_GRACE_SECONDS` | `35` | How long a stopping scheduler lets the current job finish before cancelling it without ACK; must be a positive integer |

The scheduler otherwise uses the existing job settings (`JOB_MAX_ATTEMPTS`, `JOB_LEASE_SECONDS`, retry and busy delays, queue names) and the registry timing (`WORKER_HEARTBEAT_INTERVAL_SECONDS`, `WORKER_HEARTBEAT_TIMEOUT_SECONDS`). Worker selection (at most 8 calls per worker, registry read at most once per second), the 30 s call deadline, the 5 s worker connection timeout (T2) and the single failover use code defaults; they have no environment variables.

## Requirements

- Windows 11 with WSL2 (Ubuntu) and Docker Desktop (for Redis and RabbitMQ, or for the whole containerized stack)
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

`.env` is ignored by Git. Docker Compose reads `REDIS_PASSWORD`, `RABBITMQ_USER` and `RABBITMQ_PASSWORD` from it, and the API and worker load the same file. Optional settings (PyTorch threads, dynamic batching limits, gRPC worker server address, concurrency and shutdown grace, WorkerManager address and shutdown grace, worker heartbeat interval, timeout, on/off switch and advertised host, scheduler shutdown grace, upload limit, TTL, attempts, lease, heartbeat interval, processing cap, hosts, queue names, retry and busy delays, recovery sweep, API rate limit) are listed as comments in `.env.example`; the defaults match `docker-compose.yml`. The RabbitMQ user is created only when its data volume is first initialized. Containers do not read these optional settings from `.env`: Compose passes only the three credentials plus the values set under each service's `environment:` (see [docs/DOCKER.md](docs/DOCKER.md#3-configuration)).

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
   python -m uvicorn app.main:app --no-proxy-headers
   ```

   `--no-proxy-headers` keeps the rate limiter keyed on the real connection address (see [M3R](#m3r-api-rate-limiting)). With rate limiting on (the default), `POST /v1/jobs` and `POST /v1/predict` need Redis.

3. **Start job processing: choose one option.** Both consume the same job queue, so run **either** option 1 **or** option 2, never both together.

   **Option 1, local worker** (a second Command Prompt, virtual environment active):

   ```cmd
   python -m app.workers.inference_worker
   ```

   It logs `Worker consuming from 'ml.jobs.image_classification' (prefetch=1)`. More workers can be started the same way (each loads its own model, about 340 MB RAM). Ctrl+C stops a worker; a job it was processing is returned to the queue by RabbitMQ.

   **Option 2, scheduler with remote gRPC workers** (three more Command Prompts, virtual environment active):

   ```cmd
   python -m app.workers.worker_manager
   python -m app.workers.inference_server
   python -m app.workers.scheduler
   ```

   The scheduler consumes jobs from RabbitMQ and sends each one over gRPC to a registered inference worker; it loads no model. Ctrl+C stops it gracefully (see [M4.5](#m45-remote-inference-path)). Stop the scheduler before the workers and the manager, so no job is waiting on a worker that is going away.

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

The API starts even when Redis or RabbitMQ are down, and `/health` keeps working. With rate limiting on (the default), `POST /v1/predict` and `POST /v1/jobs` answer **503** while Redis is unavailable, because the limiter fails closed ([M3R](#m3r-api-rate-limiting)). `/v1/predict` itself needs no RabbitMQ, and with `RATE_LIMIT_ENABLED=false` it needs no Redis either. `POST /v1/jobs` also answers 503 while RabbitMQ is down. No restart is needed once the services are back.

## Run in Docker (M4 containerization)

Instead of the `.venv` processes above, the whole platform can run in containers. Two images are built from the `Dockerfile`:
- `ml-serving-core:m4`, torch-free, for the scheduler, WorkerManager and maintenance;
- `ml-serving-ml:m4`, with CPU-only PyTorch and the MobileNetV2 weights, for the API and the gRPC inference workers.

The C3–C5 steps used the tags `:c3`. Those images predate the metrics code; Compose now refers only to `:m4`.

Compose profiles:

| Profile | Starts | Note |
|---|---|---|
| (none) | `redis`, `rabbitmq` | a plain `docker compose up -d` |
| `app` | `api`, `scheduler`, `worker-manager`, `inference-worker`, `maintenance` | the application with one worker |
| `multi-worker` | `inference-worker-2` | only together with `app`; it advertises its own hostname, `inference-worker-2:50051` |
| `monitoring` | `prometheus` | UI on <http://127.0.0.1:9090> |

- Only the API (`127.0.0.1:8000`) and the Prometheus UI (`127.0.0.1:9090`) are published, both on localhost only; the gRPC and metrics ports stay inside the Compose network.
- `--scale scheduler=2` runs two scheduler replicas on the same queue; Prometheus finds both through DNS.
- The API and the scheduler share the named volume `image-data`.

From the project folder (PowerShell), build the images, then start the application with one worker:

```powershell
docker build --target core -t ml-serving-core:m4 .
docker build --target ml   -t ml-serving-ml:m4   .
docker compose --profile app up -d --wait
docker compose --profile app ps
curl.exe http://127.0.0.1:8000/health
```

Or start the monitored stack with two workers and two schedulers. This is the command verified in P6:

```powershell
docker compose --profile app --profile multi-worker --profile monitoring up -d --no-recreate --no-build --pull never --scale scheduler=2
```

- `--no-recreate` keeps the existing Redis and RabbitMQ containers as they are. On the development laptop they were created from WSL, so from PowerShell Compose sees a different `rabbitmq.conf` mount path and would otherwise **recreate (restart) the broker**.
- `--no-build` and `--pull never` make Compose use only images that are already present.
- Repeat `--scale scheduler=2` on later `up` commands, or Compose goes back to one scheduler.

To stop only the five `app` services (with the monitored stack, `inference-worker-2` and `prometheus` keep running; the command for all profiles is in [docs/DOCKER.md](docs/DOCKER.md#4-running-the-system) and has not been run yet):

```powershell
docker compose --profile app down api scheduler worker-manager inference-worker maintenance
```

Before the first containerized start, run `docker compose --profile app --dry-run up -d --wait`. If it shows `Recreate` for `redis` or `rabbitmq` (for example because they were created from WSL, so the `rabbitmq.conf` mount path differs), add `--no-recreate` to keep them as they are.

`docker compose --profile app down` also removes the Redis and RabbitMQ containers. Their volumes are kept. Plain `docker compose down` removes only Redis and RabbitMQ and leaves the application containers running.

Run **either** the containerized stack **or** the `.venv` processes, not both: they would consume the same queue and both APIs want port 8000. Rebuild the images after code changes, because the code is copied into them.

### Monitoring (Prometheus)

- **Setup:**
  - Prometheus 3.13.7 (`prom/prometheus:v3.13.7`, pinned by digest), configured by `prometheus.yml` (mounted read-only).
  - It scrapes every 5 s: both workers (`:9100`), every scheduler replica (`:9101`, found through DNS), RabbitMQ's aggregated metrics and per-queue metrics (`:15692`), and itself.
  - Data is kept in the volume `prometheus-data` for 2 days or 256 MB.
  - The UI is bound to `127.0.0.1:9090`, so it is reachable only from this machine. Prometheus has no login.
- **Application metrics:**

  | Metric | Recorded by | Shows |
  |---|---|---|
  | `ml_inference_requests_total{code}`, `ml_inference_request_seconds{code}` | inference worker | gRPC `Predict` requests and their duration, including the batching wait |
  | `ml_inference_in_flight` | inference worker | requests being handled right now |
  | `ml_batch_size`, `ml_batch_wait_seconds`, `ml_batch_inference_seconds{outcome}` | inference worker | dynamic batches: size, queue wait, inference time |
  | `ml_job_deliveries_total{action}` | scheduler | delivery outcomes: `ACK`, `REQUEUE`, `DELAY`, `REJECT` |
  | `ml_job_processing_seconds{action}` | scheduler | time to process one message |
  | `ml_job_end_to_end_seconds` | scheduler | submission to the stored result, recorded once per completed job |

  RabbitMQ queue depth and consumers come from its plugin, for example `rabbitmq_detailed_queue_messages` and `rabbitmq_detailed_queue_consumers` per queue. The API, WorkerManager and maintenance have no metrics yet, so there are no HTTP request metrics.
- **Reading the metrics:**
  - Some series appear only after the first matching request or job. For example, `ml_inference_requests_total{code="OK"}` appears after a worker's first `Predict`.
  - Because every process shares the same metric definitions, some processes export zero-valued series for metrics they never record: the schedulers export the batch metrics and `ml_inference_in_flight`, and the workers export `ml_job_end_to_end_seconds`. Filter queries by `job`, for example `sum by (action) (increase(ml_job_deliveries_total{job="scheduler"}[15m]))`.
  - For local `.venv` runs the metrics servers are off by default (`METRICS_PORT=0`, `SCHEDULER_METRICS_PORT=0`).

Configuration, storage, resource limits, the full metric list and example queries, the C5 and P6 verification results and troubleshooting are in [docs/DOCKER.md](docs/DOCKER.md).

## Run tests

```cmd
python -m pytest -q
```

- Unit tests use in-memory fakes for Redis and RabbitMQ and a tiny fake network for MobileNetV2, so they need neither Docker nor the pretrained weights.
- `tests/test_job_infrastructure_integration.py` runs against the real Redis and RabbitMQ when they are reachable, using temporary keys and queues that it removes. Its tests that need the services are skipped automatically when they are down; the three tests that check behaviour against an unreachable server (a closed local port) always run.
- `tests/test_remote_pipeline_integration.py` (M4.5d3, M4.5e) runs the remote inference path against the real Redis and RabbitMQ and real gRPC servers in the test process, with fake predictors (no model weights); two of its tests run it through the real scheduler (`run_scheduler` with the `create_scheduler()` factory). It uses Redis DB 15, its own key prefixes and a uniquely named RabbitMQ topology with shortened, test-only delays, removes what it created and never flushes a database. It is skipped when Redis or RabbitMQ is unreachable.
- `tests/test_job_consumer.py` and `tests/test_scheduler.py` (M4.5e) cover the extracted consumer and the scheduler process with fakes (wiring, reconnects, graceful shutdown, cleanup order, invalid settings, and subprocess checks that neither imports torch); a few consumer tests use a temporary topology on the real RabbitMQ and are skipped when it is unreachable.

**Hosted full-suite result.** GitHub Actions run `52178960410` of [.github/workflows/full-test-suite.yml](.github/workflows/full-test-suite.yml) ran the complete suite on an `ubuntu-24.04` runner with real Redis and RabbitMQ service containers, so the integration tests ran instead of skipping.

- **Application commit tested:** `b584a02` (`b584a0260dcbd72cee1505915d24a041a5f538a2`), checked out by its exact SHA (`TARGET_SHA`).
- **Workflow commit:** `1444928` (`144492826a6f6b54b6dd04491ca71d81de52f7b8`). It changes only the workflow, not the code under test.
- **Result:** 1,433 tests collected from 42 test modules; **1,432 passed, 0 failed, 0 errors, 1 skipped**.
- **Expected skip:** `tests/test_benchmark_script.py::test_process_memory_reads_working_set_and_peak` reads the Windows process-memory API and is skipped on Linux.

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

## Verified end-to-end behaviour (M4.3)

Manual verification of the gRPC worker with the real MobileNetV2 model on the development laptop (Windows). Redis and RabbitMQ were not involved. These are functional checks, not performance measurements; no timings or throughput were recorded.

1. **Startup:** `.\.venv\Scripts\python.exe -m app.workers.inference_server` loaded the model and bound the server to `127.0.0.1:50051`.
2. **Smoke test:** `.\.venv\Scripts\python.exe scripts\grpc_predict_smoke.py` passed all 5 checks:
   - `Health` returned `SERVING`;
   - a single generated JPEG got a valid five-label prediction for its own `job_id`;
   - eight concurrent `Predict` calls each got their own `job_id` back, with predictions matching one-at-a-time requests for the same images;
   - corrupt image bytes were answered with `INVALID_ARGUMENT`;
   - `Health` was still `SERVING` afterwards.
3. **Dynamic batching:** the worker log (`Running batch of N image(s).`) showed batches of 2 and 4 images during the concurrent check, as well as single-image batches.
4. **Graceful shutdown** of the real worker was verified separately.

## Verified end-to-end behaviour (M4.4)

Isolated real-stack verification on the development laptop (Windows) on 2026-12-23. These are functional checks, not performance measurements. The WorkerManager and the real MobileNetV2 gRPC worker ran as separate processes in their own terminals. The manager used Redis database 15 (development data is in database 0, which was not touched), and a read-only observer script printed the registry once a second. Additional workers were a test harness that runs a toy `Inference` service with the real `WorkerHeartbeatSender`, so no second model was loaded. RabbitMQ was not involved, and no application code was changed for the tests. All times below are from the observer and are accurate to about 1 s.

- **Registration:** the real worker registered `HEALTHY` at `127.0.0.1:50051` with capacity 16, and its heartbeats arrived every 3 s.
- **Real model under load:** the M4.3 smoke test (`scripts\grpc_predict_smoke.py`) passed 5/5 against the registered worker. A heartbeat sent during the test reported `active_jobs=1`, the next one 0, and the worker stayed `HEALTHY`. (Batch-size log lines were not captured during this run.)
- **A second, independent worker:** a fake worker registered `HEALTHY` at its own OS-assigned port with capacity 4, as a separate record; the real worker's record was unchanged.
- **Active-job reporting:** two concurrent 8 s calls to the fake worker were reported as `active=2` by two heartbeats in a row, then `active=0` after the calls finished. Both calls succeeded with their own `job_id`.
- **Graceful shutdown (fake worker):** stopped while two calls were running, it reported `DRAINING` with `active=2` and capacity 0, both calls completed successfully, and the process exited cleanly. Its record became `UNRESPONSIVE` about 10.6 s after its last heartbeat and disappeared about 30.4 s after it.
- **Abrupt crash (fake worker, force-killed):** no `DRAINING` stage; the record went from `HEALTHY` straight to `UNRESPONSIVE` about 10.7 s after the last heartbeat (8.2 s after the kill) and disappeared about 29.4 s after the last heartbeat (26.9 s after the kill).
- **Restart:** every new worker process registered with a fresh worker ID; expired IDs never reappeared.
- **Address takeover (port 50061):** a fake worker on a fixed port was stopped (its record showed `DRAINING`), and a new fake worker was started on the same port within a few seconds. Its first heartbeat registered the new ID, and the old record disappeared in the same observer tick, about 27 s before its TTL would have removed it. Exactly one record owned the address afterwards. This was confirmed by the observer's events; the manager's `took over address` log line appeared in the manager terminal but was not saved, so its exact text is not reproduced here.
- **Manager outage:** with the manager stopped, all three registered workers' records became `UNRESPONSIVE` and then disappeared, while every worker kept running and serving. The fake workers logged throttled warnings (one per 30 s, with a count of suppressed ones).
- Afterwards Redis database 15 was empty again (every record expired through its TTL; nothing was deleted), database 0 was still empty, and the existing DLQ message was untouched.

Not shown by these runs: the **real** worker's own `DRAINING` heartbeat on Ctrl+C was not observed, because the manager had already been stopped when the real worker was stopped. The same code path was observed with the fake workers (which use the real sender) and is covered by automated end-to-end tests.

## Verified end-to-end behaviour (M4.5d3)

These are results of **live in-process integration tests** (`tests/test_remote_pipeline_integration.py`): real Redis, real RabbitMQ, real gRPC inference worker servers and client, the real `consume()` loop and, in the main test, the real WorkerManager with real heartbeat senders, all in one test process. The predictors are fakes behind the real `DynamicBatcher`, so **this is not a real-model or separate-process verification**; that was done later for M4.5e (see [Verified end-to-end behaviour (M4.5e)](#verified-end-to-end-behaviour-m45e)). Delays were shortened for the isolated test topology only (retries 300 ms and 900 ms, no-worker delay 300 ms; production defaults are 5 s, 15 s and 5 s).

1. **Main flow:** `POST /v1/jobs` → RabbitMQ → `consume()` → a worker registered through the WorkerManager by its heartbeats → gRPC `Predict` → Redis → `GET /v1/jobs/{job_id}`: COMPLETED on attempt 1 with that worker's predictions; the message was ACKed, no reservation was left, the image was deleted.
2. **Failover:** a worker whose server had stopped but whose registry record was still HEALTHY failed with `WorkerUnavailableError`; the job moved to the second worker and completed on attempt 1.
3. **No worker, then recovery:** with no worker registered, the job cycled through the real delay queue without being claimed (QUEUED, 0 attempts); once a worker registered, it completed on attempt 1, claimed exactly once.
4. **Temporary remote error:** a whole-batch failure (gRPC `INTERNAL`) counted as attempt 1, sent the job back to QUEUED and through the retry delay queue, was not failed over although a second healthy worker was available, and the job completed on attempt 2.
5. **Isolation and cleanup:** the tests themselves assert that no test registry keys, job keys or test queues remain after cleanup. Separately, an external state inspection after each run confirmed that no test exchanges remained and the development dead-letter queue was untouched; the tests do not check those two directly.

Each of the four scenario tests passed 5 consecutive runs on its own, the five-test file passed its last 5 consecutive runs, and the full suite passed (849 tests). Before test-only reliability fixes, some runs failed when a Redis call exceeded the 2 s client timeout on this laptop; see [docs/architecture.md](docs/architecture.md) section 14.7. No performance figures were measured.

## Verified end-to-end behaviour (M4.5e)

Two different kinds of evidence; only the second one used the real model.

**e4: live in-process integration through the real scheduler factory** (`tests/test_remote_pipeline_integration.py`). Real Redis (DB 15), real RabbitMQ (a unique test topology), real gRPC inference worker servers with the real `DynamicBatcher`, and the scheduler's own `run_scheduler` with components built by the real `create_scheduler()` factory (only the registry key prefix is a test value), all in one test process. **The predictors are fakes; no real-model inference.**

1. **Main flow:** a worker registered through the real WorkerManager; `POST /v1/jobs` → RabbitMQ → scheduler → gRPC → Redis: COMPLETED on attempt 1 with that worker's predictions. The scheduler used the factory's `WorkerSelector`, `RemoteClassifier` and `InferenceClientPool` with their production defaults. A spy on the RabbitMQ ACK recorded that Redis already said COMPLETED when the message was ACKed. The image was deleted and no reservation or call was left. On shutdown the consumer ended before the client pool, registry and store were closed (in that order), and no queue, consumer, registry key or job key was left.
2. **Stop during a remote call:** the scheduler was told to stop while the worker was holding the job's call. It logged the drain, the call was then released, the job completed on attempt 1 and was ACKed after it was stored, and only then were the resources closed.

Both tests passed 5 consecutive runs on their own and the seven-test file passed 5 consecutive runs; the full suite passed with 922 tests. Failover, no-worker and `INTERNAL` retry behaviour are covered by the M4.5d3 tests above, which use the same classes the factory builds.

**e5: separate-process verification with the real model** (2026-12-24, development laptop, Windows). The API, the scheduler, the WorkerManager and one real MobileNetV2 gRPC inference worker ran as four separate OS processes; `app.workers.inference_worker` was not running. Isolation: a temporary RabbitMQ vhost with its own user, Redis DB 15, an isolated image folder and separate ports; retry, lease and timeout settings were the production defaults. These are functional checks, not performance measurements.

- **Registration and discovery:** the real worker registered `HEALTHY` through the WorkerManager (capacity 16), and the scheduler consumed the isolated queue (one consumer).
- **Real inference:** a JPEG submitted through `POST /v1/jobs` went QUEUED → PROCESSING → COMPLETED on attempt 1, and the image was deleted. The five predictions (labels and scores) were identical to `POST /v1/predict` for the same bytes, which runs the API's own local MobileNetV2. The worker logged a batch of one image, and the scheduler logged `attempt 1/3 started` and `completed.`
- **ACK after persistence:** RabbitMQ counted one publish, one delivery, no redelivery and one ACK for the job, with nothing left ready or unacknowledged. The scheduler's `completed.` line is written after the result is stored and before the ACK. (The exact "stored before ACK" moment was checked by the e4 ACK spy, not across processes.)
- **Torch-free scheduler:** a read-only Windows process-module inspection found no torch DLL among the scheduler process's 50 loaded modules, and none in the WorkerManager. As a positive control, the inference worker had `torch_cpu.dll`, `c10.dll`, `torch_python.dll` and other torch modules loaded. (A one-off snapshot showed a working set of about 50 MB for the scheduler; no comparison was made, so no memory saving is claimed.)
- **Graceful shutdown, idle:** Ctrl+C made the scheduler log `Scheduler stopped.` within about 1.2 s; it exited with code 0 and no consumer was left on the queue.
- **Graceful shutdown, active job:** Ctrl+C sent while a second job was PROCESSING: the scheduler logged the drain, the worker ran the batch, the job completed on attempt 1, and then the scheduler stopped (exit code 0). RabbitMQ counted two publishes, two ACKs and no redelivery for the two jobs.
- **Test launcher note:** processes started by an automated launcher inherited Windows' "ignore Ctrl+C" setting, so the first scheduler ignored Ctrl+C. The launcher had to clear that setting for its child processes; a process started from a normal terminal is not affected.
- **Cleanup:** the temporary vhost and user were deleted, the two test job keys were deleted by name and the worker registry keys expired by themselves (DB 15 empty, nothing flushed). The development vhost and its existing DLQ message were untouched.

## Verified end-to-end behaviour (M4 monitoring)

Real-stack verification on 2026-12-24 (P6), on the development laptop:
- All nine Compose services ran with the `:m4` images and two scheduler replicas, started with the command in [Run in Docker](#run-in-docker-m4-containerization).
- The stack used the default Redis DB 0 and RabbitMQ vhost `/`, not an isolated test environment.
- These are **functional checks, not a performance benchmark**. The 8 jobs used synthetic JPEGs from `make_test_image` in `scripts/grpc_predict_smoke.py`.

- **Startup:** every container ran, with 0 restarts and 0 OOM kills, and every health-checked service was healthy, including Prometheus, whose `wget` health check was verified. Redis and RabbitMQ kept their original containers (`--no-recreate`).
- **Discovery:** both workers registered as healthy with their own worker IDs and addresses. Prometheus reported **all 7 targets UP**: both workers, **two distinct scheduler targets** found through DNS, RabbitMQ aggregated and per-queue metrics, and itself. The main queue showed 2 consumers.
- **Jobs:** 4 jobs one at a time, then 4 with at most 2 in flight.
  - **8/8 COMPLETED** on attempt 1, each result persisted in Redis and identical to the API response.
  - **One ACK per job:** the scheduler's ACK counter and RabbitMQ's broker-wide ACK counter each rose by 1 after each of the 4 sequential jobs and by 4 in total for the 4 concurrent jobs (per-job increases were not measured there), 8 in total.
  - **No retries, redeliveries or duplicate completions**: `ml_job_end_to_end_seconds_count` was 8.
  - The existing DLQ message stayed untouched (1 message throughout).
- **Distribution:**
  - The two schedulers handled 4 jobs each.
  - **Worker 1 processed all 8 jobs and worker 2 none.** At the time of P6 the selector broke ties between equally loaded workers by worker ID; that is most likely what happened here (inferred from the code and the outcome; the registry values at selection time were not captured). So in P6 the second worker provided failover capacity, not demonstrated load balancing. M5B1 later changed only the tie-break, to a random choice among the equally least-loaded workers; P6 has not been repeated with it.
  - Twice, two jobs arriving together were batched into one inference call of 2 images, so worker 1 ran 6 batches for the 8 images.
- **Observations, not guarantees:**
  - Average batch wait was 12.8 ms. Average end-to-end latency was 1.24 s over 8 jobs, and the first, cold job took 4.78 s.
  - Total container memory was about 1,437.6 MiB after the jobs, in a Docker VM of about 3,850 MiB: worker 1 about 410 MiB, worker 2 about 306 MiB and Prometheus about 107.7 MiB.

Details, including what P6 did not verify, are in [docs/DOCKER.md](docs/DOCKER.md#9-verification-of-the-monitored-stack-with-two-workers-p6).

## Verified end-to-end behaviour (M3 Compose fault drill)

The reference PDF's M3 check (`docker kill` of a worker mid-inference, zero dropped jobs) was run on a GitHub-hosted runner, because the 8 GB development laptop cannot run the full stack plus the drill. It has passed twice: run #4 against application commit `8492793` (before T2) and run #5 against `0fb9d7e` (with T2). Run #4's results come first and are kept as recorded; run #5 follows.

**Run #4 (before T2)**

- **Run:** GitHub Actions run `52096571124`, started manually on 2026-12-27 (artifact `m3-compose-fault-drill-52096571124`). Overall result **PASS**. The run page reported a runtime of 6 min 38 s.
- **Two commits, kept apart:**
  - **Workflow commit `08fc5f0`** (`08fc5f08298268bea8a93a7f859798aea00c7a77`): the version of `.github/workflows/m3-compose-fault-drill.yml` that ran.
  - **Application commit tested `8492793`** (`84927932bf9ac5b4552871d5fcb01be5f7741b44`): the workflow checks out this exact commit, verifies it and builds the `core` and `ml` images from it. It includes M3R, so the API container ran the rate limiter. The drill paces its submissions and got no 429 responses; a 429 inside a container was not tested in this run (a later manual check did, see [M3R container check](#container-check-2026-12-27)).
- **Environment:** `ubuntu-24.04` runner with 4 vCPUs; RabbitMQ 4.4.2 and Redis 7.4.12, pulled by digest; two inference workers (profile `multi-worker`) and two scheduler replicas; per-run credentials, masked in the logs. The workflow's last steps upload the evidence and then remove the stack and its volumes.
- **Preliminary checks:** resource gate passed; both images built and checked (core image without torch, ml image with torch `2.14.1+cpu` and the M3R code); the 11 live integration tests in `tests/test_remote_pipeline_integration.py` passed (11 passed, 0 failed, 0 errors, 0 skipped) and left no test keys, queues or exchanges behind.
- **Phase 1, inference worker killed during active inference:**
  - 120 jobs submitted, **120 COMPLETED**, 0 FAILED, every job on attempt 1; DLQ 0; no image left behind; 0 HTTP 429.
  - `ml-serving-inference-worker-1` was killed while it had calls in flight and ended with exit code 137 and 0 restarts.
  - **2 mid-call failovers:** two calls that were running when the worker died failed over to the other worker in the same attempt. A failover counts as mid-call when its job started before Docker's recorded exit time and it failed over at or after the kill command.
  - **2 after-kill failovers:** two jobs that chose the dead worker just after the kill, because its last heartbeat was still recent. Each waited about 20 s (20.003 s) before it failed over and completed. While both schedulers waited, no job was processed. The 20 s matches gRPC's default connect timeout. Why the dead container's address gave no answer at all, rather than refusing the connection, has not been confirmed.
- **Phase 2, scheduler killed while holding a claimed job:**
  - Both inference workers were paused for 1.74 s so that each scheduler stayed inside its gRPC call. Before the kill the drill proved that scheduler 2 had exactly one consumer channel with one unacknowledged message, and that its job was PROCESSING on attempt 1 with a lease in Redis.
  - `ml-serving-scheduler-2` was then killed and ended with exit code 137 and 0 restarts. Its RabbitMQ connection closed, and the message was redelivered to scheduler 1.
  - Scheduler 1 logged the held job as BUSY ("another worker holds the lease") 6 times while the lease was valid, started **attempt 2 1.8 s after the lease expired**, and completed it **30.4 s after the kill**. Scheduler 2 never completed it.
  - 6 jobs submitted, **6 COMPLETED**, 0 FAILED; only the held job needed a second attempt; DLQ 0; no image left behind. Neither scheduler reported a missing worker or an unavailable registry during the pause.
- **Phase 3, dead-lettering:**
  - A job whose image was deleted before processing ended **FAILED** on attempt 1 with "Job image is no longer available." and no retry, and its message went to the DLQ.
  - A malformed job message (valid JSON, required fields missing), published like a real job, was rejected without creating a Redis record and went to the DLQ.
  - The DLQ then held exactly **2 messages**, both confirmed through RabbitMQ's dead-letter headers.
- **Secret scan:** the uploaded evidence contained none of the run's credentials.
- **Not covered:** a RabbitMQ or Redis restart, a WorkerManager crash, autoscaling and any performance measurement. These results are functional checks, not a benchmark.

**Run #5 (with T2): the 5 s connection timeout verified in containers**

- **Run:** GitHub Actions run `52106235593`, started manually on 2026-12-27 (artifact `m3-compose-fault-drill-52106235593`). Overall result **PASS**. The run page reported a runtime of 6 min 13 s.
- **Two commits, kept apart:**
  - **Workflow commit `7e2e43a`** (`7e2e43a0f33fbd77408436bd5f8928279628ad99`): the version of the workflow that ran. Compared with run #4's, it has a new target and two new guards, and every check is unchanged: it refuses to run unless T2 (`02892f3`) is in the checked-out history and the scheduler's `core` image has the 5 s connection timeout.
  - **Application commit tested `0fb9d7e`** (`0fb9d7ec8ac2aed26c29b80bf3c4372be080886f`): T2 (`02892f3`, the 5 s gRPC worker connection timeout) plus its documentation. Both images were built from it.
- **Preliminary checks:** resource gate passed (4 vCPUs); RabbitMQ 4.4.2 and Redis 7.4.12 pulled by digest; the 11 live integration tests passed (11 passed, 0 failed, 0 errors, 0 skipped) and left nothing behind.
- **Phase 1, inference worker killed during active inference:**
  - 120 jobs submitted, **120 COMPLETED**, 0 FAILED, every job on attempt 1; DLQ 0; no image left behind; 0 HTTP 429.
  - `ml-serving-inference-worker-1` was killed and ended with exit code 137 and 0 restarts.
  - **1 mid-call failover:** one call running when the worker died failed over in the same attempt.
  - **42 after-kill failovers**, of two different kinds:
    - **1 new connection attempt, 5.003 s:** a job that scheduler 2 started 0.12 s after the kill called the dead worker. The call waited **5.003 s** and then failed over, and the job completed. This is the same kind of call that waited 20.003 s in run #4. While it waited, scheduler 2 processed nothing.
    - **41 fast failovers, about 1 ms each:** all on scheduler 1, during the 1.8 s after the kill. That matches gRPC's behaviour, also seen in the local tests, of failing calls at once while a channel's connection is in the failed state. The logs do not show why scheduler 1's channel was already in that state when its first after-kill call was made.
  - Scheduler 1 handled the rest of the queue and completed its last job 1.8 s after the kill; scheduler 2 completed the job it had been waiting on and then had nothing left.
  - **What this confirms:** in the Docker Compose fault scenario, a call to a just-killed worker now fails over after the 5 s connection timeout instead of gRPC's 20 s default, with no job lost.
- **Phase 2, scheduler killed while holding a claimed job:**
  - Both inference workers were paused for 2.58 s. Before the kill the drill again proved that scheduler 2 held exactly one unacknowledged message for a job that was PROCESSING on attempt 1 with a lease.
  - `ml-serving-scheduler-2` was killed and ended with exit code 137 and 0 restarts. Scheduler 1 logged the redelivered job as BUSY 6 times while the lease was valid, started **attempt 2 2.6 s after the lease expired**, and completed it **30.4 s after the kill**. Scheduler 2 never completed it.
  - 6 jobs submitted, **6 COMPLETED**, 0 FAILED; only the held job needed a second attempt; DLQ 0; no image left behind; no side effects from the pause.
- **Phase 3, dead-lettering:** the missing-image job ended **FAILED** on attempt 1 with "Job image is no longer available." and no retry; the malformed message was rejected without creating a Redis record. The DLQ then held exactly **2 messages**, each with one dead-letter entry (reason `rejected`).
- **Secret scan:** PASS; the uploaded evidence contained none of the run's credentials.
- **Not covered:** the same as run #4 (broker or Redis restarts, a WorkerManager crash, autoscaling and performance).

## Verified end-to-end behaviour (M5 hosted Kind autoscaling demo)

The M5B4d backlog test ([k8s/README.md](k8s/README.md) step 8.4) needs more free memory than the 8 GB development laptop has. The manual workflow [.github/workflows/m5-kind-autoscaling-demo.yml](.github/workflows/m5-kind-autoscaling-demo.yml) therefore runs the same sequence on a GitHub-hosted runner, in a throwaway single-node Kind cluster that it creates and deletes. It builds both images from a pinned application commit, deploys the committed manifests unchanged, installs KEDA and drives the committed ScaledObject. The laptop's own Kind cluster was not used.

- **Run:** GitHub Actions run `52141151242`, started manually on 2026-12-27 (artifact `m5-kind-autoscaling-demo-52141151242`). Overall result **PASS**: all 12 checks passed.
- **Two commits, kept apart:**
  - **Workflow commit `8e35066`** (`8e35066e94f75e8486902f5d7408e35d2f4b485b`): the version of `.github/workflows/m5-kind-autoscaling-demo.yml` that ran.
  - **Application commit tested `ab43fe4`** (`ab43fe48f4467fac6f8dd5d09f255843417d87d5`): it contains M3R, T2, M5B1 and the `k8s/autoscaling/` files. The workflow checked out this exact commit, built the `core` and `ml` images from it, and confirmed that the 49 application files in the images match it.
- **Environment:** `ubuntu-24.04` runner with 4 CPUs, 15 GiB memory and 85 GiB free disk; Kind v0.33.0 with Kubernetes v1.36.4 on one node; RabbitMQ 4.4.2 and Redis 7.4.12 pulled by digest; KEDA 2.21.2 core from the official release file, SHA-256 checked; per-run credentials, masked in the logs. All four images were loaded into the node.
- **Deployment:** 9/9 application pods Running and Ready with 0 restarts, 1 HEALTHY worker in the registry, `/health` 200, and `kubectl diff -k k8s/` empty, so the cluster matched the committed manifests. The API ran with the M3R rate limiter on.
- **KEDA:** while paused, no HPA existed. Once unpaused, KEDA created `keda-hpa-inference-worker` (min 1, max 2), its external metric `s0-rabbitmq-ml-jobs-image_classification` read 0, and the worker stayed at 1. The operator restarted once, about 7 s after it was created and before the autoscaling objects were applied; the metrics server had 0 restarts. The operator's only ERROR lines were the `Webhook "keda-admission" not found` messages expected for the core variant.
- **Scale-up (1 → 2):** the schedulers were scaled to 0 so that the jobs waited as ready messages, and 20 jobs were submitted through `kubectl port-forward`, 0.55 s apart, with 0 HTTP 429. The HPA asked for 2 workers within 15 s of the first submission. The second worker was Ready, with both workers HEALTHY in the registry, within 25 s. The schedulers were held at 0 for 25 s and then returned to 3.
- **Jobs:** **20/20 COMPLETED**, all on attempt 1; 0 FAILED; the main and delay queues empty; DLQ 0; no job image left behind.
- **Distribution:** the per-worker counter `ml_inference_requests_total{code="OK"}` increased by **8** on one worker and **12** on the other, a sum of 20, so both workers processed jobs. The split is reported as measured; it is not a balance guarantee.
- **Scale-down (2 → 1):** the HPA returned to 1 worker without any manual step. Measured from when the workflow saw the queues idle, checked about every 3–5 s: HPA desired 1 within 51 s, the Deployment at 1/1 with the second pod gone within 55 s, and the registry back to 1 worker record within 83 s. The removed worker shut down gracefully: it reported draining with 0 active jobs, then stopped. The 20 jobs stayed COMPLETED, and the timeline never showed more than 2 replicas.
- **Final job with 1 worker:** COMPLETED on attempt 1, with 1 worker throughout.
- **Restore:** the ScaledObject was paused again at 1 worker (`Paused=True`, worker 1/1, no HPA), and `kubectl diff` of `k8s/` and `k8s/autoscaling/` were both empty.
- **Secret scan:** PASS; the uploaded evidence contained none of the run's credentials.
- **Not covered:**
  - the PDF's 1 → 3 scaling: the committed maximum is 2 workers, chosen for this project's 8 GB laptop, so 2 is the limit tested;
  - the laptop's Kind cluster: M5B4d was not run there, and it still holds images built before M3R;
  - performance or capacity: 20 jobs on one hosted runner is a functional check, not a load test or benchmark, and the timings depend on the runner and on KEDA and HPA polling;
  - failure paths in Kubernetes (a worker crash during scaling, broker or Redis restarts), autoscaling of the schedulers, and multi-node clusters.

## M6: benchmark results (hosted run)

The full report, with methodology, every run and its limitations, is [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

- **Run:** GitHub Actions run `52170024708` (attempt 1) of [.github/workflows/m6-benchmark.yml](.github/workflows/m6-benchmark.yml). Workflow commit `b136754` (`b1367547872913592939f52e7acdb0176f5773a1`); application commit benchmarked `ecc3eee` (`ecc3eee07348b938fe448940ceef28cc2d0b55e8`). Overall result **PASS**: all 13 checks passed. Artifact `m6-benchmark-52170024708.zip`.
- **Environment:** one `ubuntu-24.04` runner with 4 CPUs and 15.6 GiB RAM, shared by every service, the load generators and the sampler.
- **S1, dynamic batching** (gRPC worker with 2 CPUs, 16 concurrent clients, medians of 3 runs):
  - batch size **4** was best, at **100.4 req/s** and p50 **153.6 ms**;
  - batch size 1 reached 49.3 req/s at 321.6 ms;
  - batch sizes 8 and 16 were slower (66.7 and 55.7 req/s), because their inference cost per image was higher.
- **S2, sustained jobs:** 2, 4 and 8 jobs/s were all sustained.
  - At 8 jobs/s: **480/480** measured jobs completed, every job on attempt 1, server p95 **41.9 ms**.
  - 8 jobs/s is the highest rate tested, not a capacity limit.
  - Client latency (about 519 ms) is mostly the 0.5 s poll interval.
- **S3, rate limiter** (default 10 tokens, 2/s):
  - a burst of 30 submissions in 1 s got **11 accepted** and **19 HTTP 429**, with 0 HTTP 5xx;
  - 11/11 accepted jobs completed, and 3/3 jobs completed after a 6 s refill wait.
- **S4, synchronous `POST /v1/predict`** (API on 1 CPU, one image per call):
  - **39.30 req/s** at concurrency 1 (p50 24.8 ms);
  - **49.10 req/s** at concurrency 2 (p50 18.7 ms);
  - 48.87 req/s at concurrency 4 (p99 136.7 ms);
  - 0 errors throughout.
  - The plateau near 49 req/s coincides with the load generator's 50 req/s cap and the API's CPU limit.
  - S4 and S1 measure different paths and are not comparable.
- **Not covered:** production capacity, multi-node scaling, behaviour under faults (see the [M3 fault drill](#verified-end-to-end-behaviour-m3-compose-fault-drill)), and job rates above 8 jobs/s.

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
- **The gRPC worker has no TLS or authentication** (M4.3): it listens on `127.0.0.1` by default and must not be exposed on a network. The same applies to the WorkerManager (M4.4).
- **Worker discovery depends on the WorkerManager** (M4.4): while it is down, registry records expire and no worker can be discovered, although workers keep serving. Other M4.4 limitations are listed in [M4.4](#m44-worker-registry-and-heartbeats).
- **One job at a time per scheduler** (M4.5e): the scheduler uses `prefetch=1` and handles messages one after another, like the local worker. Several scheduler processes can run in parallel against the same queue, but nothing starts or stops them automatically (no autoscaling).
- **Run either the local worker or the scheduler** against a job queue, not both: both consume it, so jobs would be split between local and remote inference.
- **Shared image folder** (M4.5e): the scheduler reads each job's image from `IMAGE_STORAGE_DIR`, so it must run on the same machine as the API (or share its folder). The gRPC inference workers receive the image bytes and need no access to it.
- **The API still loads MobileNetV2** for the synchronous `POST /v1/predict`, even when jobs are processed remotely.
- **No forced stop on a second Ctrl+C** (M4.5e): a second Ctrl+C during the scheduler's drain has no effect; the drain ends with the grace period. If RabbitMQ stops answering, shutdown can take up to about 7 s longer than `SCHEDULER_SHUTDOWN_GRACE_SECONDS` (a 5 s cleanup window plus about 2 s to close the connection).
- **Windows launchers and Ctrl+C:** a process started by an automated launcher can inherit Windows' "ignore Ctrl+C" setting and then ignores Ctrl+C. Such launchers must clear that setting for their child processes (as in the M4.5e verification).
- **An intermittent test result is still under observation:** the live Redis test `test_live_heartbeat_keeps_lease_through_inference_longer_than_the_lease` has occasionally failed (for example `redis_now < renewed_expiry`) and passed in other runs. Its cause is not known; no lease logic was changed.
- **No worker means repeated delays** (M4.5): while no inference worker is available, every message on the remote path, including duplicates of finished jobs, cycles through the 5 s delay queue unclaimed until a worker returns.
- **Worker reservations are per process** (M4.5): several scheduler processes would see each other's load only through the workers' heartbeats (up to about 4 s old), so together they could briefly exceed a worker's per-scheduler limit; the worker's own concurrency limit and failover still apply.
- **`/health` is liveness only;** it does not report Redis or RabbitMQ status.
- **Rate limiting is per visible peer address** (M3R): clients behind one address (a port-forward, a Docker port mapping, a NAT) share one 10-token bucket, and proxy headers are deliberately not trusted, so there is no per-user limit behind a proxy. The limiter fails closed: without Redis, `POST /v1/jobs` and `POST /v1/predict` answer 503.
- **Containerized stack** (M4): one Docker host only; one inference worker by default, two with the `multi-worker` profile (more need separately named services, not `--scale`); local images that must be rebuilt after code changes; plaintext internal gRPC and metrics endpoints. A real RabbitMQ container restart and maintenance's publish-after-reconnect were not verified. See [docs/DOCKER.md](docs/DOCKER.md#11-limitations-of-the-containerized-stack).
- **Equal loads are spread at random, not balanced** (M5B1): the `WorkerSelector` still ranks workers by load (ratio, then load) and draws at random only among workers that tie for the lowest load; a more loaded worker is never chosen over a less loaded one. With `prefetch=1` plus 3 s heartbeats such ties are most likely common, so jobs should now reach every idle worker, but the split is random (short runs on one worker can happen) and schedulers see each other's calls only through heartbeats, so this is not live-load balancing. It is verified by unit tests only. In P6, still with the earlier worker-ID tie-break, the first worker ran all 8 jobs.
- **Monitoring is partial** (M4): only the inference workers and the scheduler export application metrics. There is no alerting and no dashboard, Prometheus keeps 2 days or 256 MB of history, and its UI has no login (it is bound to `127.0.0.1` only).
