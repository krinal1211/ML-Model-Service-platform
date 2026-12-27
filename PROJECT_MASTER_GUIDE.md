# ML Model Serving Platform — Project Master Guide

**A Scalable, Fault-Tolerant, and Autoscaling Inference System**

Personal technical handbook. Repository state described: branch `main`, commit `144492826a6f6b54b6dd04491ca71d81de52f7b8` (2026-12-28).

---

## How to read this guide

This guide explains the whole project from its first commit to its current state: what each part does, why it exists, how the parts talk to each other, what happens under load and during failures, how it is tested, and how to run it again.

All facts were checked against the repository's code, configuration and recorded evidence (GitHub Actions runs and their artifacts). Where something is a calculation or an expectation rather than a measurement, it says so.

### Status labels used everywhere

| Label | Meaning |
|---|---|
| **[VERIFIED]** | Implemented, and verified by automated tests and/or a recorded run (the run ID is given). |
| **[PARTIAL]** | Implemented, but only part of its behaviour was verified, or it was verified only in one environment. |
| **[NOT IMPLEMENTED]** | Does not exist in the code. |
| **[THEORETICAL]** | A calculation from configuration values. It was never measured. |

### The most important numbers at a glance

| What | Value | Source |
|---|---|---|
| Tracked files | 132 | `git ls-files` |
| Automated tests | 1,433 collected in 42 modules; 1,432 passed, 0 failed, 1 expected skip | GitHub Actions run `52178960410` |
| Fault drill | PASS, 120/120 jobs survived a worker kill; a killed scheduler's job recovered after 30.4 s | Run `52106235593` |
| Autoscaling | PASS, 1 → 2 → 1 inference workers, 20/20 jobs | Run `52141151242` |
| Benchmarks | PASS (13/13 checks); best batch size 4 (100.4 req/s) | Run `52170024708` |

---

## Part 1 — Introduction

### 1.1 What this project is

The project is a small but complete **machine-learning model serving platform**. A user sends an image over HTTP. The platform classifies it with a pretrained **MobileNetV2** image model (1,000 ImageNet classes) and returns the five most likely labels with their scores.

It offers two ways to ask for a prediction:

1. **Synchronous:** `POST /v1/predict`. The API runs the model itself and answers in the same HTTP response.
2. **Asynchronous (jobs):** `POST /v1/jobs`. The API saves the image, records a job in **Redis**, puts a message on a **RabbitMQ** queue and answers with HTTP 202 and a `job_id` without waiting for inference. Background processes (schedulers) take jobs from the queue and send the images over **gRPC** to separate **inference workers**, which run the model. The client asks `GET /v1/jobs/{job_id}` until the job is `COMPLETED` or `FAILED`.

Around these two paths the project adds what a real serving system needs: rate limiting, retries, a dead-letter queue, crash recovery with leases, a worker registry with heartbeats, dynamic batching, Prometheus metrics, Docker images, Docker Compose, Kubernetes manifests, KEDA autoscaling, hosted GitHub Actions experiments and benchmarks.

### 1.2 The problem it solves

Training a model is only half of machine learning. The other half is **serving** it: letting many clients use it at the same time, reliably and at a predictable speed. Serving has problems of its own:

- **The model is slow and heavy compared with normal web code.** One MobileNetV2 inference on a CPU takes tens of milliseconds and the model takes hundreds of MB of memory. A normal JSON endpoint takes well under a millisecond.
- **Load is uneven.** Many requests can arrive in the same second and then none for a while.
- **Things fail.** A worker process can crash in the middle of an inference, a container can be killed, a broker can be restarted.
- **The hardware is shared.** You cannot start one model copy per request; memory runs out.

### 1.3 What happens when many users ask at once

Imagine 200 users each upload a photo in the same second.

- With **one plain FastAPI endpoint** that runs the model inside the request, the CPU can only run a few inferences at a time. Requests queue up inside the web server, their response times grow to many seconds, clients time out, and a memory spike can kill the process. Every request in flight is lost with it.
- With **this platform's job path**, the API only does cheap work for each request (save the file, write a Redis record, publish a message and wait for the broker's confirm). It normally accepts a valid job and returns HTTP 202 quickly (about 6 ms at p50 in the M6 S2 benchmark); inference happens asynchronously. Requests over the rate limit get 429, and the API answers 503 if Redis or RabbitMQ is unavailable. The 200 jobs wait safely in a durable RabbitMQ queue. Schedulers take them one by one and send them to inference workers, which group concurrent requests into small batches. If a worker crashes, the job is retried elsewhere. If the queue grows, KEDA can start a second worker. Clients that send too fast get HTTP 429 instead of overloading the system.

### 1.4 Why a plain FastAPI endpoint is not enough

| Plain FastAPI endpoint | This platform |
|---|---|
| The model runs inside the web process; slow inferences block request handling. | The job path separates accepting work (API) from doing work (workers). |
| No memory of a request once the process dies. | Jobs live in Redis and RabbitMQ; they survive process crashes. |
| No limit on how fast clients send. | A Redis token bucket limits each client (HTTP 429). |
| One image per model call. | Dynamic batching groups concurrent images into one model call. |
| Scaling means copying the whole API, including the model. | Only the inference workers are scaled (KEDA), based on queue length. |
| Failures are invisible. | Prometheus metrics, DLQ, retry counters, recorded fault drills. |

### 1.5 What makes it different from a basic ML app

- **Distributed:** seven separate process types talk over HTTP, AMQP (RabbitMQ), the Redis protocol and gRPC.
- **Fault tolerant:** retries with delays, a dead-letter queue, leases with heartbeats, a recovery sweep and verified crash drills.
- **Autoscaling:** KEDA watches the queue and scales the inference workers.
- **Measured:** hosted benchmarks with honest methodology and limitations.
- **Tested:** 1,433 automated tests, including live tests against real Redis, RabbitMQ and gRPC servers.

### 1.6 Objectives (from the project roadmap PDF)

The reference roadmap (the project PDF, kept locally and not tracked in Git) defines six milestones:

| Milestone | Roadmap objective |
|---|---|
| M1 | FastAPI service with MobileNetV2, Redis and RabbitMQ |
| M2 | gRPC inference workers with dynamic batching |
| M3 | Rate limiting and fault tolerance |
| M4 | Multiple workers and observability |
| M5 | Kubernetes deployment and autoscaling (the PDF's example: 1 → 3 workers) |
| M6 | Benchmarks and documentation |

> The project kept its own internal numbering (M0–M6 with sub-steps such as M4.5 or M5B4). Part 4 maps each to the roadmap.

### 1.7 A real-world example

A photo-sharing app wants to tag every uploaded photo ("beach", "dog", "car"). Users upload thousands of photos in the evening and very few at night. The app calls `POST /v1/jobs` for each photo and gets a `job_id` back immediately, so the upload screen never waits for the model. A background page polls `GET /v1/jobs/{job_id}` and shows the tags when they are ready. In the evening the queue grows and a second inference worker is started. At night it is removed again. If a worker machine crashes during an inference, the photo is still tagged, only a few seconds later.

---

## Part 2 — Complete architecture

### 2.1 The components

| Component | What it is | Runs as | Talks to |
|---|---|---|---|
| **API** | FastAPI application (`app/main.py`) | `uvicorn app.main:app` (image `ml-serving-ml:m4`) | Redis (jobs, rate limit), RabbitMQ (publish), image folder; runs its own model copy for `/v1/predict` |
| **Scheduler** | Torch-free job consumer (`app/workers/scheduler.py`) | `python -m app.workers.scheduler` (image `ml-serving-core:m4`) | RabbitMQ (consume), Redis (job store, worker registry), image folder, inference workers over gRPC |
| **Inference worker (gRPC)** | Model server with dynamic batching (`app/workers/inference_server.py`) | `python -m app.workers.inference_server` (image `ml-serving-ml:m4`) | Receives gRPC `Predict`; sends heartbeats to the WorkerManager. Never touches Redis or RabbitMQ. |
| **WorkerManager** | Worker registry service (`app/workers/worker_manager.py`) | `python -m app.workers.worker_manager` (core image) | Receives worker heartbeats over gRPC; writes the Redis worker registry |
| **Maintenance** | Recovery sweep (`app/workers/maintenance.py`) | `python -m app.workers.maintenance` (core image) | Redis (scan jobs), RabbitMQ (republish) |
| **Local inference worker** | Older, in-process consumer (`app/workers/inference_worker.py`) | `python -m app.workers.inference_worker` | RabbitMQ and Redis; runs the model itself. An alternative to scheduler + gRPC worker, never used together with them. |
| **Redis** | In-memory data store | `redis:7-alpine` (Compose), `redis:7.4.12-alpine` (Kubernetes) | Job records, worker registry, rate-limit buckets |
| **RabbitMQ** | Message broker | `rabbitmq:4-management` (Compose), `rabbitmq:4.4.2-management` (Kubernetes) | Job queue, delay queues, dead-letter queue |
| **Prometheus** | Metrics database (optional) | `prom/prometheus` v3.13.7, Compose profile `monitoring` | Scrapes workers, schedulers and RabbitMQ |
| **Docker / Compose** | Container images and a one-host stack | `Dockerfile`, `docker-compose.yml` | — |
| **Kubernetes / Kind** | Cluster deployment | `k8s/*.yaml` | — |
| **KEDA / HPA** | Queue-based autoscaler | KEDA 2.21.2, `k8s/autoscaling/` | Reads RabbitMQ queue length; scales the inference-worker Deployment |
| **GitHub Actions** | Hosted experiments | `.github/workflows/*.yml` (all manual) | Builds images, runs drills, autoscaling demo, benchmarks, full test suite |

> **There is no separate SQL database.** Redis is the job store (each job is a Redis hash with a 1-hour TTL). **There is no frontend.** Users call the HTTP API directly, or use the built-in Swagger UI at `/docs`.

### 2.2 Architecture diagram

<!-- diagram: overview -->
```mermaid
flowchart LR
    C[Client] -->|HTTP| API[FastAPI API]
    API -->|token bucket| R[(Redis)]
    API -->|job record| R
    API -->|save image| F[(Image folder)]
    API -->|publish job| Q[[RabbitMQ ml.jobs]]
    Q -->|deliver, prefetch 1| S[Scheduler x N]
    S -->|claim, lease, result| R
    S -->|read image| F
    S -->|gRPC Predict| W[Inference worker x M]
    W -->|gRPC heartbeat every 3 s| WM[WorkerManager]
    WM -->|worker registry| R
    S -->|read registry| R
    MT[Maintenance] -->|scan stuck jobs| R
    MT -->|republish| Q
    K[KEDA] -->|queue length| Q
    K -->|scale 1..2| W
    P[Prometheus] -.->|scrape| W
    P -.->|scrape| S
```

### 2.3 Request-to-response flow (asynchronous job path)

This is the flow as implemented in `app/api/routes/jobs.py`, `app/services/job_service.py`, `app/workers/job_consumer.py`, `app/workers/job_processor.py`, `app/services/remote_classifier.py` and `app/workers/inference_server.py`.

1. **Client → API:** `POST /v1/jobs` with a multipart image (`file`).
2. **Rate limit:** `RateLimitMiddleware` (`app/api/rate_limit.py`) runs an atomic Lua token-bucket script in Redis for key `rate_limit:{client_ip}`. No token → HTTP **429** with `Retry-After`. Redis down → HTTP **503** (fail-closed).
3. **Validation:** content type must be bmp, gif, jpeg, png, tiff or webp (else **415**); at most 10 MB (`MAX_UPLOAD_BYTES`, else **413**); empty → **400**.
4. **Save image:** `ImageStorage` writes `<job_id>.<ext>` into `IMAGE_STORAGE_DIR`.
5. **Create record:** `JobStore` creates Redis hash `job:{job_id}` with status `QUEUED`, `attempts` 0 and a TTL of 3,600 s (`JOB_TTL_SECONDS`).
6. **Publish:** a persistent `JobMessage` (schema_version 1, job_id, image_ref, content_type, submitted_at) is published to exchange `ml.jobs` with routing key `image_classification`, waiting for the broker's **publisher confirm** (5 s timeout).
   - Publish definitely failed → the image and record are deleted and the client gets **503**.
   - Outcome unknown (timeout) → nothing is deleted (the message may exist), and the client gets **503**. The maintenance sweep republishes the job later if needed.
7. **Response:** HTTP **202** with `job_id`, `status` (`QUEUED`) and `status_url`.
8. **Queue → scheduler:** RabbitMQ delivers the message to one scheduler. Each scheduler has `prefetch_count = 1`, so it holds at most one unacknowledged message.
9. **Reserve a worker:** `RemoteClassifier` asks `WorkerSelector` for the least-loaded **HEALTHY** worker from the Redis registry (fresh heartbeat, capacity > 0, not draining). Ties are broken at random. No eligible worker → the message is copied to the 5 s delay queue and the job is **not** charged an attempt.
10. **Claim:** an atomic Redis Lua script sets `PROCESSING`, increments `attempts` and stores a random `lease_token` with `lease_expires_at` = now + 30 s.
11. **Heartbeat the lease:** `LeaseHeartbeat` renews the lease every 10 s while the inference runs.
12. **gRPC Predict:** the scheduler reads the image bytes and calls the worker's `Predict` (deadline 30 s, connection timeout 5 s).
13. **Batching on the worker:** `DynamicBatcher` waits up to 10 ms to collect up to 4 concurrent requests, then runs one `predict_batch` (one forward pass) in a thread.
14. **Response:** the worker returns the top-5 labels and scores.
15. **Store result:** an atomic script writes `COMPLETED` and the predictions, checking that the lease token still matches.
16. **ACK:** only now does the scheduler acknowledge the RabbitMQ message. The message is removed from the queue.
17. **Client polls:** `GET /v1/jobs/{job_id}` returns `COMPLETED` with up to 5 predictions (or `FAILED` with an error, or **404** after the TTL).

<!-- diagram: sequence -->
```mermaid
sequenceDiagram
    participant C as Client
    participant A as API
    participant R as Redis
    participant Q as RabbitMQ
    participant S as Scheduler
    participant W as Inference worker
    C->>A: POST /v1/jobs (image)
    A->>R: token bucket (Lua)
    A->>R: job:{id} = QUEUED
    A->>Q: publish + confirm
    A-->>C: 202 job_id
    Q->>S: deliver (prefetch 1)
    S->>R: pick HEALTHY worker, claim (lease 30 s)
    S->>W: gRPC Predict(image bytes)
    W-->>S: top-5 labels
    S->>R: COMPLETED + result
    S->>Q: ACK
    C->>A: GET /v1/jobs/{id}
    A->>R: read job
    A-->>C: COMPLETED + predictions
```

### 2.4 The synchronous path

`POST /v1/predict` (`app/api/routes/prediction.py`) is rate limited like `/v1/jobs`. It reads the image, converts it to RGB, runs MobileNetV2's own preprocessing and runs the API's **own** model copy, which is loaded once at startup in the FastAPI lifespan (`app/main.py`). It returns the top 5 labels directly. It does not use RabbitMQ, the schedulers or the gRPC workers. Errors: 415 (type), 400 (undecodable or empty), 500 (inference error), 503 (model not ready, or rate limiter's Redis down).

### 2.5 Who talks to whom, how and why

| From → To | Protocol | Why |
|---|---|---|
| Client → API | HTTP (FastAPI, port 8000) | Universal, easy for any client |
| API → Redis | Redis protocol (`redis.asyncio`) | Fast shared state: jobs, rate-limit buckets |
| API → RabbitMQ | AMQP 0-9-1 (`aio-pika`) with publisher confirms | Durable hand-off of work |
| RabbitMQ → Scheduler | AMQP consume, manual ACK | At-least-once delivery; redelivery if a consumer dies |
| Scheduler → Redis | Redis protocol + Lua scripts | Atomic claim/complete/fail with leases; read registry |
| Scheduler → Inference worker | gRPC (protobuf, HTTP/2, port 50051) | Fast binary RPC with deadlines and status codes |
| Inference worker → WorkerManager | gRPC heartbeat every 3 s (port 50052) | Workers announce address, capacity and active jobs |
| WorkerManager → Redis | Redis protocol | Stores the registry (`worker:{id}` hash, `workers:index` sorted set) |
| Maintenance → Redis / RabbitMQ | Redis SCAN + Lua; AMQP publish | Finds stuck jobs and republishes them |
| KEDA → RabbitMQ | AMQP (queue length) | Decides how many workers are needed |
| Prometheus → workers / schedulers | HTTP `/metrics` (ports 9100 / 9101 in Compose and Kubernetes) | Observability |

### 2.6 Why the API and the inference workers are separate processes

- The API must stay responsive. A heavy model call inside the API would delay every other request.
- Workers can be scaled independently: more workers when the queue grows, without copying the API.
- A crashing worker does not take the API down.
- The scheduler is **torch-free** (the core image is 199 MB, the ML image 1.22 GB), so job consumers are cheap to run in numbers.

> Note: the API still loads its own MobileNetV2 copy because `POST /v1/predict` needs it. This is a documented limitation.

---

## Part 3 — Folder and file structure

### 3.1 The tracked tree (132 files)

```text
ML_model_serving_platform/
├── app/                      application code (Python package)
│   ├── main.py               FastAPI app, lifespan, middleware, routers
│   ├── api/
│   │   ├── rate_limit.py     RateLimitMiddleware (M3R)
│   │   └── routes/           health.py, prediction.py, jobs.py
│   ├── core/                 config.py, clock.py, grpc_options.py, media_types.py, metrics.py
│   ├── generated/            inference_pb2.py, inference_pb2_grpc.py (generated from proto/)
│   ├── models/               image_classification_model.py (MobileNetV2 wrapper)
│   ├── schemas/              health.py, job.py, prediction.py (Pydantic models)
│   ├── services/             business logic: jobs, queue, store, storage, rate limiter,
│   │                         gRPC client, worker registry/selector, recovery
│   └── workers/              long-running processes: scheduler, inference_server,
│                             worker_manager, maintenance, inference_worker, and helpers
├── proto/inference.proto     gRPC contract (Inference + WorkerManager services)
├── scripts/                  benchmark and smoke-test tools (5 files)
├── tests/                    42 test modules + conftest.py + job_fakes.py
├── k8s/                      Kubernetes manifests, Kind config, README
│   └── autoscaling/          KEDA ScaledObject + TriggerAuthentication
├── docs/                     architecture.md, DOCKER.md, BENCHMARKS.md
├── .github/workflows/        4 manual GitHub Actions workflows
├── Dockerfile                multi-stage build: core and ml images
├── docker-compose.yml        Redis, RabbitMQ and the application stack
├── prometheus.yml            Prometheus scrape configuration
├── rabbitmq.conf             RabbitMQ settings mounted into its container
├── requirements*.txt         requirements.txt, requirements-core.txt, requirements-ml.txt
├── .env.example              template for the untracked .env (credentials + optional settings)
├── .gitignore, .dockerignore
└── README.md
```

### 3.2 Root files

| File | Type | What it does / why it exists | Used by |
|---|---|---|---|
| `README.md` | docs | Status, install, run, verified behaviour, limitations | You |
| `Dockerfile` | config | Multi-stage build. Stages `base`, `core-builder`, `ml-builder`, `runtime`, then targets **`core`** (torch-free venv; default `CMD` scheduler) and **`ml`** (CPU torch 2.14.1 + torchvision 0.29.1 and the MobileNetV2 weights, SHA-256 checked, baked into `/opt/torch-cache`; default `CMD` uvicorn with `--no-proxy-headers`). Runs as non-root user `app`. | `docker build`, workflows |
| `docker-compose.yml` | config | Defines redis, rabbitmq, api, worker-manager, inference-worker, inference-worker-2, scheduler, maintenance, prometheus with profiles, limits and health checks | `docker compose` |
| `prometheus.yml` | config | Scrapes `inference-worker:9100`, `inference-worker-2:9100`, schedulers on 9101 (DNS discovery), RabbitMQ on 15692, every 5 s | Prometheus container |
| `rabbitmq.conf` | config | RabbitMQ server settings | RabbitMQ container |
| `requirements.txt` | config | Local development dependencies | `pip install -r` |
| `requirements-core.txt`, `requirements-ml.txt` | config | Split dependencies for the core and ml images | Dockerfile |
| `.env.example` | config | Template: `REDIS_PASSWORD`, `RABBITMQ_USER`, `RABBITMQ_PASSWORD` plus commented optional settings | Copy to `.env` |
| `.gitignore` | config | Keeps `.env`, `.venv`, `data/`, model files, logs, keys, bundles and others out of Git | Git |
| `.dockerignore` | config | Keeps those files out of the Docker build context | Docker |

### 3.3 `app/` — application code

#### `app/main.py` (app)
- **What:** creates the FastAPI app. Its **lifespan** loads the classifier, creates the async Redis client, job store, job queue and rate limiter, and closes them on shutdown. It adds `RateLimitMiddleware` and includes the health, prediction and jobs routers.
- **Called by:** uvicorn (`app.main:app`).
- **Input / output:** HTTP requests / HTTP responses.

#### `app/api/` (app)

| File | What / why | Input → output | Connects to |
|---|---|---|---|
| `rate_limit.py` | ASGI middleware. Limits only `POST /v1/jobs` and `POST /v1/predict`. Client identity = connection peer address. | request → 429/503 or pass-through | `services/rate_limiter.py`, Redis |
| `routes/health.py` | `GET /health` liveness | → `{"status": ...}` (200) | nothing else |
| `routes/prediction.py` | `POST /v1/predict` synchronous classification | image → top-5 predictions | `services/inference_service.py`, the API's model |
| `routes/jobs.py` | `POST /v1/jobs` (202) and `GET /v1/jobs/{job_id}` | image → job_id; job_id → status | `services/job_service.py`, `job_store.py` |

#### `app/core/` (app, shared helpers)

| File | What / why |
|---|---|
| `config.py` | `Settings` (pydantic-settings): every environment variable with its default and validation; reads `.env` locally. Secrets are `SecretStr`. |
| `clock.py` | Time helpers (timezone-aware UTC). |
| `grpc_options.py` | Shared gRPC channel options, including the T2 connection timeout (`grpc.min_reconnect_backoff_ms` 5,000 ms). |
| `media_types.py` | Allowed image types: bmp, gif, jpeg (stored as `.jpg`), png, tiff, webp. |
| `metrics.py` | Prometheus metric definitions and the metrics HTTP server start/stop. |

#### `app/generated/` (generated code)
`inference_pb2.py` and `inference_pb2_grpc.py` are generated from `proto/inference.proto` by `grpcio-tools`. Do not edit them by hand; they are exempt from the docstring rule.

#### `app/models/image_classification_model.py` (app)
- **What:** `MobileNetV2Classifier`. Loads `torchvision.models.mobilenet_v2` with `MobileNet_V2_Weights.DEFAULT`, uses `weights.transforms()` for preprocessing, runs `predict` (one image) and `predict_batch` (one forward pass for N images, `[N, 3, 224, 224]`) under `torch.inference_mode()`, returns the top 5. Sets `torch.set_num_threads(TORCH_NUM_THREADS)` once.
- **Called by:** the API lifespan, `inference_server.py`, `inference_worker.py`.

#### `app/schemas/` (app)
- `job.py`: `JobStatus` (QUEUED, PROCESSING, COMPLETED, FAILED), `JobSubmissionResponse`, `JobStatusResponse`, and `JobMessage` (the RabbitMQ message contract, schema version 1, extra fields forbidden).
- `prediction.py`: a prediction item (label, score 0–1) and the response (up to 5 items).
- `health.py`: health response.

#### `app/services/` (app, business logic)

| File | What it does | Called by | Talks to |
|---|---|---|---|
| `job_service.py` | Submission order: save image → create QUEUED record → publish with confirm; safe cleanup on failure | `routes/jobs.py` | storage, store, queue |
| `job_store.py` | Redis job records + Lua scripts: create, claim (lease), renew, complete, fail, requeue, mark for recovery | API, processor, maintenance | Redis |
| `job_queue.py` | RabbitMQ topology declaration and publishing (persistent messages, confirms, delayed copies) | API, consumer, maintenance | RabbitMQ |
| `image_storage.py` | Save/read/delete `<job_id>.<ext>` in `IMAGE_STORAGE_DIR` | job service, processor | file system |
| `image_preprocessing.py` | Decode bytes with Pillow, convert to RGB, apply the model's transforms | classifier | Pillow, torch |
| `image_errors.py` | Exceptions such as `InvalidImageError` | many | — |
| `inference_service.py` | Wraps the model for the synchronous API | `routes/prediction.py` | model |
| `classifier.py` | Torch-free `Classifier` protocol and `LocalClassifier` | processor | — |
| `inference_client.py` | gRPC client: deadline 30 s, connect timeout 5 s, maps gRPC status codes to errors | `remote_classifier.py` | inference worker |
| `remote_classifier.py` | Reserves a worker, calls it, fails over once (max 2 tries) on unavailable/overloaded | scheduler's processor | selector, client |
| `worker_registry.py` | Redis registry: `worker:{id}`, `workers:index`, `worker_address:{address}`; states HEALTHY / DRAINING / UNRESPONSIVE | WorkerManager, selector | Redis |
| `worker_selector.py` | Picks the least-loaded HEALTHY worker; limit min(capacity, 8); random tie-break (M5B1) | remote classifier | registry |
| `job_recovery.py` | `JobRecoverySweep`: finds stuck QUEUED / PROCESSING jobs and republishes | maintenance | Redis, RabbitMQ |
| `rate_limiter.py` | Atomic Redis Lua token bucket using Redis `TIME` | middleware | Redis |

#### `app/workers/` (app, processes and their parts)

| File | What it does | Started as |
|---|---|---|
| `scheduler.py` | Torch-free job consumer using remote gRPC workers; graceful shutdown; metrics on `SCHEDULER_METRICS_PORT` (off by default; 9101 in Compose and Kubernetes) | `python -m app.workers.scheduler` |
| `job_consumer.py` | RabbitMQ consume loop shared by scheduler and local worker: `prefetch_count=1`; ACK / REQUEUE / REJECT / DELAY; reconnects after 5 s | (library) |
| `job_processor.py` | The decision logic for one message (claim, classify, retry, fail, delay) | (library) |
| `lease_heartbeat.py` | Renews the 30 s lease every 10 s during inference; stops after 300 s | (library) |
| `inference_server.py` | gRPC `Inference` service (`Predict`, `Health`), max 16 concurrent RPCs, graceful drain, metrics on `METRICS_PORT` (off by default; 9100 in Compose and Kubernetes) | `python -m app.workers.inference_server` |
| `batcher.py` | `DynamicBatcher`: flush at 4 images or 10 ms | (library) |
| `worker_heartbeat.py` | Sends worker heartbeats (address, active_jobs, capacity) every 3 s | (library, inside the worker) |
| `worker_manager.py` | gRPC `WorkerManager` service on 50052; writes heartbeats to Redis | `python -m app.workers.worker_manager` |
| `maintenance.py` | Runs the recovery sweep at start and every 60 s | `python -m app.workers.maintenance` |
| `inference_worker.py` | Local (in-process model) consumer from M2/M3 | `python -m app.workers.inference_worker` |

### 3.4 `proto/inference.proto`
The gRPC contract: service `Inference` (`Predict`, `Health`) and service `WorkerManager` (heartbeat). Both sides use the generated code in `app/generated/`.

### 3.5 `scripts/` (tooling, not part of the running platform)

| Script | Purpose | Used in |
|---|---|---|
| `benchmark_batch_inference.py` | Measures `predict_batch` speed on this CPU | M4.1 |
| `grpc_predict_smoke.py` | Sends images to a running gRPC worker | M4.3 checks |
| `load_test.py` | Bounded asyncio HTTP load generator (jobs and predict modes; ≤ 300 s, ≤ 50 req/s, ≤ 64 in flight, polls ≤ 100/s) | M6 S2–S4 |
| `benchmark_dynamic_batching.py` | Benchmarks one gRPC worker at batch sizes 1, 4, 8, 16 | M6 S1 |
| `sample_resources.py` | Samples CPU and memory of containers and processes | M6 |

### 3.6 `tests/`
42 test modules plus `conftest.py` (shared fixtures) and `job_fakes.py` (in-memory Redis and RabbitMQ stand-ins). Part 12 describes every module.

### 3.7 `k8s/` (config)

| File | Resource |
|---|---|
| `kind-cluster.yaml` | Kind cluster `ml-serving`, one control-plane node, `kindest/node:v1.36.4` pinned by digest |
| `namespace.yaml` | Namespace `ml-serving` |
| `config.yaml` | ConfigMap `ml-serving-config` (Redis/RabbitMQ host, port, DB, vhost) |
| `redis.yaml`, `rabbitmq.yaml` | StatefulSets + headless Services + PVCs |
| `image-data.yaml` | PVC `image-data` (1 Gi, ReadWriteOnce) shared by API and schedulers |
| `api.yaml`, `scheduler.yaml`, `inference-worker.yaml`, `worker-manager.yaml`, `maintenance.yaml` | Deployments (+ Services where needed) |
| `kustomization.yaml` | Lists all resources for `kubectl apply -k k8s/` |
| `autoscaling/inference-worker-scaler.yaml`, `autoscaling/kustomization.yaml` | KEDA TriggerAuthentication `rabbitmq-auth` and ScaledObject `inference-worker` |
| `README.md` | The Kubernetes runbook |

### 3.8 `.github/workflows/` (tooling)

| Workflow | Confirmation input | What it does |
|---|---|---|
| `m3-compose-fault-drill.yml` | `RUN-M3-DRILL` | Builds images, runs the Compose stack, kills a worker and a scheduler, checks dead-lettering |
| `m5-kind-autoscaling-demo.yml` | `RUN-M5-AUTOSCALE` | Throwaway Kind cluster, KEDA, 1 → 2 → 1 scaling |
| `m6-benchmark.yml` | `RUN-M6-BENCHMARK` | Benchmarks S1–S4 with resource sampling |
| `full-test-suite.yml` | `RUN-FULL-TESTS` | Full pytest suite against real Redis and RabbitMQ |

All four are `workflow_dispatch` only (never automatic), `contents: read`, pin actions by commit SHA, pin the application commit (`TARGET_SHA`), use per-run masked credentials, scan their evidence for secrets and upload an artifact.

### 3.9 `docs/`
- `architecture.md`: the detailed design record (job lifecycle, retries, DLQ, leases, recovery, gRPC path, rate limiter, fault tolerance).
- `DOCKER.md`: building images and running the Compose stack.
- `BENCHMARKS.md`: the M6 benchmark report.

### 3.10 File-to-component dependency map

<!-- diagram: deps -->
```mermaid
flowchart TB
    main[app/main.py] --> rl[api/rate_limit.py] --> rls[services/rate_limiter.py]
    main --> jobs[routes/jobs.py] --> js[services/job_service.py]
    js --> st[services/image_storage.py]
    js --> store[services/job_store.py]
    js --> q[services/job_queue.py]
    main --> pred[routes/prediction.py] --> inf[services/inference_service.py] --> model[models/image_classification_model.py]
    sched[workers/scheduler.py] --> cons[workers/job_consumer.py] --> proc[workers/job_processor.py]
    proc --> store
    proc --> rc[services/remote_classifier.py] --> sel[services/worker_selector.py] --> reg[services/worker_registry.py]
    rc --> cli[services/inference_client.py] --> srv[workers/inference_server.py]
    srv --> bat[workers/batcher.py] --> model
    srv --> hb[workers/worker_heartbeat.py] --> wm[workers/worker_manager.py] --> reg
    maint[workers/maintenance.py] --> rec[services/job_recovery.py] --> store
    rec --> q
```

---

## Part 4 — Milestones M0 to M6

### 4.1 How the project numbering maps to the roadmap PDF

The project grew in small, reviewed steps, so its numbering differs from the PDF's.

| Roadmap (PDF) | Implemented in project milestones |
|---|---|
| M1: FastAPI + MobileNetV2 + Redis/RabbitMQ | M0, M1 (API and model), M2 (Redis + RabbitMQ jobs) |
| M2: gRPC workers + dynamic batching | M4.0–M4.3 |
| M3: rate limiting + fault tolerance | M3.1–M3.4, M3R, M3 tests and Compose fault drill, T2 |
| M4: multiple workers + observability | M4.4, M4.5, M4 containerization, M4 monitoring, M5B1 |
| M5: Kubernetes + autoscaling | M5B0–M5B4, M5 hosted demo |
| M6: benchmarks + documentation | M6a–M6f, the full test-suite workflow, this guide |

### 4.2 M0 — Project skeleton [VERIFIED]

- **Objective:** a modular FastAPI application with `GET /health`.
- **Problem solved:** a clean structure (`app/api`, `app/core`, `app/schemas`, …) that later milestones can extend without rewriting.
- **Files:** `app/main.py`, `app/api/routes/health.py`, `app/schemas/health.py`, `app/core/config.py`, `tests/test_health.py`.
- **Technologies:** Python 3.11, FastAPI, uvicorn, pydantic-settings, pytest.
- **Result:** `GET /health` returns 200 (`tests/test_health.py`). Commit `bb4af6a`.

### 4.3 M1 — Model and synchronous prediction [VERIFIED]

- **Objective:** classify an uploaded image with MobileNetV2.
- **Part 1** (`786f060`): `MobileNetV2Classifier` and image preprocessing (`app/models/image_classification_model.py`, `app/services/image_preprocessing.py`).
- **Part 2** (`78d55b3`): `POST /v1/predict`. The model is loaded **once** in the FastAPI lifespan, not per request.
- **Why:** loading the model per request would take seconds and waste memory.
- **Tests:** `test_image_classification.py`, `test_prediction_api.py` (real preprocessing with a tiny injected model, so no weights are downloaded).
- **Limitation:** one image per call; the API's CPU is shared with request handling.

### 4.4 M2 — Asynchronous jobs with Redis and RabbitMQ [VERIFIED]

- **Objective:** accept work quickly and process it in the background.
- **Implemented** (`641a6ec`): `POST /v1/jobs`, `GET /v1/jobs/{job_id}`, image storage, the Redis job store, the RabbitMQ queue and the local `inference_worker`. Atomic claiming, three attempts, duplicate-delivery handling and worker-crash recovery.
- **Connections:** API → Redis + RabbitMQ → worker → Redis.
- **Tests:** `test_jobs_api.py`, `test_job_service.py`, `test_job_schemas.py`, `test_inference_worker.py`, `test_image_storage.py`, `test_job_infrastructure_integration.py` (live).
- **Problem found later:** when M3.1 added dead-letter arguments to the queue, an existing M2 queue had to be deleted once and recreated, because RabbitMQ does not allow queue arguments to change (`docs/architecture.md` §4.6).

### 4.5 M3 — Fault tolerance

| Step | What was added | Status |
|---|---|---|
| M3.1 | Dead-letter exchange `ml.jobs.dlx` and queue `ml.jobs.dead`; malformed messages and FAILED jobs go there instead of being dropped | [VERIFIED] unit + live tests; drill Phase 3 |
| M3.2 | Delay queues `ml.jobs.delay.5000ms` and `ml.jobs.delay.15000ms`: retries wait in RabbitMQ, not in a sleeping worker | [VERIFIED] |
| M3.3 | Leases with heartbeats: 30 s lease renewed every 10 s; a crashed consumer's job is reclaimed after the lease expires | [VERIFIED] drill Phase 2 (30.4 s) |
| M3.4 | Maintenance process with the recovery sweep for stuck jobs | [PARTIAL] unit tests; publish after a real RabbitMQ restart not verified |
| M3R | Redis token-bucket rate limiter (10 tokens, 2/s), 429 + `Retry-After`, 503 fail-closed, `--no-proxy-headers` | [PARTIAL] local uvicorn + container; see Part 14 |
| M3 tests | Live tests: worker dies during `Predict`, scheduler crash redelivery, dead-lettering (`tests/test_remote_pipeline_integration.py`, commit `8492793`) | [VERIFIED] |
| M3 drill | `.github/workflows/m3-compose-fault-drill.yml` | [VERIFIED] runs #4 `52096571124`, #5 `52106235593` |
| T2 | gRPC connection timeout 5 s instead of gRPC's 20 s default (`02892f3`) | [VERIFIED] run #5: 5.003 s instead of 20.003 s |

**Problems and fixes during M3:**

- **Lua timestamp precision (M3R):** storing microsecond timestamps with `tostring()` could lose digits. Fixed with `string.format('%.0f', ts)`.
- **Forged `X-Forwarded-For` (M3R):** uvicorn could trust proxy headers, so a client could change its rate-limit identity. Fixed with `--no-proxy-headers` in every API start command, guarded by `tests/test_deployment_commands.py`.
- **Drill Phase 2 race (run #2, INCONCLUSIVE):** when scheduler 2 was killed it held no unacknowledged message; the chosen job was already COMPLETED. The workflow was fixed so that the job is held deterministically before the kill (`a5a1794`).
- **Drill Phase 1 analysis (run #3):** calls were classified by the kill command's time instead of the container's real exit time. Fixed by using `docker wait` and `.State.FinishedAt` (`08fc5f0`).
- **20 s stall (run #4):** two calls to the just-killed worker waited 20.003 s, gRPC's default connection timeout. T2 set it to 5 s; run #5 measured 5.003 s.

### 4.6 M4 — gRPC workers, batching, multiple workers, containers, monitoring

| Step | What was added | Files |
|---|---|---|
| M4.0 | gRPC contract | `proto/inference.proto`, `app/generated/` |
| M4.1 | Batch inference (`predict_batch`), `TORCH_NUM_THREADS` | model, `scripts/benchmark_batch_inference.py` |
| M4.2 | `DynamicBatcher` (4 images or 10 ms) | `app/workers/batcher.py` |
| M4.3 | gRPC inference worker server (`Predict`, `Health`, graceful shutdown) | `app/workers/inference_server.py` |
| M4.4 | WorkerManager + heartbeats + Redis worker registry | `worker_manager.py`, `worker_heartbeat.py`, `worker_registry.py` |
| M4.5 | Torch-free scheduler using remote workers: `Classifier` seam (a), `InferenceClient` (b), `WorkerSelector` (c), `RemoteClassifier` with failover (d), scheduler process (e) | `scheduler.py`, `job_consumer.py`, `job_processor.py`, `remote_classifier.py`, `inference_client.py`, `worker_selector.py` |
| C1–C5 | Multi-stage Dockerfile (core + ml), Compose stack | `Dockerfile`, `docker-compose.yml` |
| Monitoring | Prometheus metrics in workers and schedulers; Prometheus under profile `monitoring` | `app/core/metrics.py`, `prometheus.yml` |

- **Result:** [VERIFIED] by unit tests and the hosted runs; the Compose stack ran in the M3 drill and M6 benchmarks.
- **Problem found:** in the P6 multi-worker check, all 8 jobs went to one worker because equal loads always chose the same worker. **M5B1** (`b5ebe18`) broke ties at random. The hosted M5 run then showed a split of 8/12, but that run did not isolate the tie-break.
- **Limitations:** no metrics for the API, WorkerManager or maintenance; no dashboards or alerts.

### 4.7 M5 — Kubernetes and autoscaling

| Step | What | Status |
|---|---|---|
| M5B0 | Kind v0.33.0 installed; `k8s/kind-cluster.yaml` (one node, Kubernetes v1.36.4) | Done |
| M5B1 | Random tie-break in `WorkerSelector` | [VERIFIED] unit tests |
| M5B2 | Redis and RabbitMQ StatefulSets with persistent volumes | Done in the laptop cluster |
| M5B3 | All application Deployments; end-to-end job in the laptop cluster (9/9 pods Running) | Done |
| M5B3f | Manual 1 → 2 → 1 scaling in the laptop cluster | [PARTIAL]: the second worker became Ready, then Windows free memory fell to 364 MB (below the 400 MB safety limit) and it was scaled back |
| M5B4a–c | KEDA 2.21.2 installed; ScaledObject applied paused; activated with an empty queue (metric 0, 1 worker) | Done in the laptop cluster |
| M5B4d | Backlog scaling test | Could not run on the laptop (needs ≥ 1,100 MB free) → run on GitHub: [VERIFIED] run `52141151242` |

**Problems and fixes:**
- `kind load docker-image` failed for the multi-platform Redis/RabbitMQ images; `docker save --platform linux/amd64` + `kind load image-archive` worked.
- Scheduler pods were `Pending` (`persistentvolumeclaim "image-data" not found`) because the staged label selector did not include the PVC. Applying the PVC fixed it.
- The KEDA operator restarted during installation (2 times on the laptop; once in the hosted run, before the autoscaling objects were applied). The cause was not investigated further; a later stability check showed no further restarts.

### 4.8 M6 — Benchmarks and verification

| Step | What | Commit |
|---|---|---|
| M6a | `scripts/load_test.py`, a bounded load generator | `dae5a34` |
| M6b | `scripts/benchmark_dynamic_batching.py` | `910d60a` |
| M6c | `scripts/sample_resources.py` | `ecc3eee` |
| M6d | `.github/workflows/m6-benchmark.yml` + offline tests of its analysis | `b136754` |
| M6f | `docs/BENCHMARKS.md` | `98bef36` |
| Full suite | `.github/workflows/full-test-suite.yml`; two test fixes; final run PASS | `5d13081`, `b584a02`, `1444928` |

- **Result:** run `52170024708` PASS (13/13 checks); full-suite run `52178960410` PASS.
- **Problems and fixes:**
  - The benchmark workflow's timeouts were reviewed until every helper command had a strict upper bound (`timeout --kill-after`).
  - S2/S4 were made to fail on any HTTP error or timeout.
  - In the first full-suite run (`52176813297`), two metrics tests failed on Linux because a plain `bind()` is refused while a closed connection is in TIME_WAIT (a test defect, not an application defect), and the JUnit analyzer split IPv6 test IDs at `::` (an analyzer defect). Both were fixed (`b584a02`).

---

## Part 5 — Queues and job processing in depth

### 5.1 The RabbitMQ topology (declared in `app/services/job_queue.py`)

| Object | Type | Settings | Purpose |
|---|---|---|---|
| `ml.jobs` | exchange, direct, durable | — | Entry point for job messages |
| `ml.jobs.image_classification` | queue, classic, durable | dead-letter exchange `ml.jobs.dlx`, routing key `image_classification.dead` | The main job queue |
| `ml.jobs.dlx` | exchange, direct, durable | — | Receives rejected messages |
| `ml.jobs.dead` | queue, durable | max length 10,000, oldest dropped | Dead-letter queue (DLQ) for inspection |
| `ml.jobs.delay.5000ms` | queue, durable | message TTL 5,000 ms, **no consumers**; on expiry dead-letters back to `ml.jobs` / `image_classification` | Delayed retry #1 and "busy" re-checks |
| `ml.jobs.delay.15000ms` | queue, durable | message TTL 15,000 ms, same return route | Delayed retry #2 |

Routing key for normal jobs: `image_classification`. Messages are published **persistent** (`DeliveryMode.PERSISTENT`) with publisher confirms.

<!-- diagram: queues -->
```mermaid
flowchart LR
    API -->|publish image_classification| EX[ml.jobs exchange]
    EX --> MQ[ml.jobs.image_classification]
    MQ -->|deliver| SCH[Scheduler]
    SCH -->|ACK: done| X((removed))
    SCH -->|DELAY copy| D5[ml.jobs.delay.5000ms]
    SCH -->|DELAY copy| D15[ml.jobs.delay.15000ms]
    D5 -->|TTL expires| EX
    D15 -->|TTL expires| EX
    SCH -->|REJECT| DLX[ml.jobs.dlx] --> DLQ[ml.jobs.dead]
```

### 5.2 The Redis job record

Key `job:{job_id}`, a hash with a TTL of 3,600 s. Fields: `job_id`, `status`, `image_ref`, `content_type`, `created_at`, `updated_at`, `attempts`, `lease_token`, `lease_expires_at`, `result`, `error`, `last_error`, `recovered_at`, `recovery_count`. Every state change is an atomic **Lua script**, so two consumers can never both claim, complete or fail the same job.

<!-- diagram: states -->
```mermaid
stateDiagram-v2
    [*] --> QUEUED: POST /v1/jobs
    QUEUED --> PROCESSING: claim (attempt+1, lease 30 s)
    PROCESSING --> COMPLETED: result stored, then ACK
    PROCESSING --> QUEUED: temporary error, retry after 5 s / 15 s
    PROCESSING --> FAILED: permanent error or attempt 3 failed
    FAILED --> [*]: message REJECTed to DLQ
    COMPLETED --> [*]
```

### 5.3 What the consumer decides for each message

`JobProcessor` (`app/workers/job_processor.py`) returns one of four actions to `job_consumer.py`:

| Situation | Action | Attempt counted? |
|---|---|---|
| Message is not a valid `JobMessage` | **REJECT** → DLQ | — (no record) |
| Worker registry cannot be read | **REQUEUE** after 5 s | No |
| No HEALTHY inference worker with free capacity | **DELAY** 5 s | No |
| Another consumer holds a valid lease (BUSY) | **DELAY** 5 s | No |
| Job record missing (expired) or already finished | **ACK** (drop duplicate) | — |
| Image missing or undecodable | FAILED → **REJECT** | Yes, permanent |
| Temporary error (worker error, timeout, I/O), attempts left | back to QUEUED → **DELAY** 5 s after attempt 1, 15 s after attempt 2 | Yes |
| Temporary error on attempt 3 (`JOB_MAX_ATTEMPTS`) | FAILED → **REJECT** → DLQ | Yes |
| Success | COMPLETED → **ACK** | Yes |
| Unexpected internal error | **REQUEUE** after 5 s | — |

**DELAY** means: publish a confirmed copy to the delay queue, then ACK the original. If the copy cannot be confirmed, the consumer falls back to a requeue.

### 5.4 Key differences explained

**API request vs background job.** An API request (`/v1/predict`) holds the HTTP connection until the answer exists. A background job (`/v1/jobs`) gets a receipt (`job_id`) at once; the work happens later in another process, and the client fetches the result separately.

**Queue vs database.** The queue (RabbitMQ) holds *work to be done* and hands each message to one consumer; a message disappears once it is acknowledged. The database (here Redis) holds the *state of each job* (status, attempts, result) and can be read any time by anyone. The platform needs both: the queue to distribute work fairly and survive consumer crashes, Redis for status queries and atomic ownership.

**Scheduler vs worker.** A **scheduler** takes a job from the queue, decides where it runs, owns it (lease) and stores the result. It loads no model. An **inference worker** only runs the model on images it receives over gRPC; it knows nothing about jobs, queues or Redis.

**Prefetch vs concurrency.** **Prefetch** (`prefetch_count = 1`) is how many unacknowledged messages RabbitMQ gives one consumer at a time. **Concurrency** is how many things run at the same time. Here, each scheduler handles exactly one job at a time, so total job concurrency = number of schedulers. A worker accepts up to 16 concurrent RPCs (`WORKER_MAX_CONCURRENT_RPCS`) and batches up to 4 images, but it only receives as many calls as there are busy schedulers.

**ACK vs completion.** **Completion** is when the result is stored in Redis (status COMPLETED). The **ACK** is when the scheduler tells RabbitMQ it may delete the message. The scheduler ACKs *after* completion. If it crashes between the two, the message is redelivered, the next consumer sees the job is already finished and simply ACKs.

**Retry vs redelivery.** A **retry** is the platform's own decision after a temporary error: the attempt is counted, and a copy goes to a delay queue. A **redelivery** is RabbitMQ giving an unacknowledged message to another consumer because the first one's connection died. A redelivered job may be BUSY (lease still valid) until the old lease expires.

**DLQ.** The dead-letter queue `ml.jobs.dead` keeps messages that cannot or should not be processed again (malformed, or the job FAILED). It is for humans to inspect; nothing consumes it automatically. (The development laptop's DLQ contains one old message that is intentionally kept.)

**At-least-once vs exactly-once.** RabbitMQ with manual ACK guarantees **at-least-once delivery**: a message is never lost while unacknowledged, but it may be delivered twice. The platform does **not** promise exactly-once *execution*: after a crash or lease takeover, inference can run twice. It does give **exactly one stored result**, because the Lua scripts accept the result only from the lease holder and finished jobs are never processed again. Classification is deterministic, so a duplicate inference only costs CPU.

### 5.5 Lease and heartbeat timeline

- Claim → lease expires 30 s later (`JOB_LEASE_SECONDS`).
- `LeaseHeartbeat` renews every 10 s (`JOB_LEASE_RENEW_INTERVAL_SECONDS`), but stops renewing after 300 s (`JOB_MAX_PROCESSING_SECONDS`), so a hung job cannot hold a lease forever.
- If the scheduler dies, RabbitMQ redelivers the message. The next scheduler sees BUSY and delays 5 s at a time until the lease expires, then claims attempt 2. Measured in drill run #5: attempt 2 started 2.6 s after the lease expired; the job completed **30.4 s after the kill**.

### 5.6 Example: 100 and 200 jobs arriving at once

**Do not assume 100 jobs means 100 workers.** The number of processes is fixed by configuration; jobs simply wait in the queue.

**Configuration that matters (Kubernetes deployment):** 3 schedulers × prefetch 1; 1 inference worker (KEDA can raise it to 2); worker batches up to 4 images or 10 ms; KEDA target 5 ready messages per worker.

**Step 1 — submission is limited first.** With the default rate limiter (10 tokens, refill 2/s per client address), **one client** can submit 10 jobs at once and then 2 per second. 200 jobs from one client therefore take about (200 − 10) ÷ 2 = **95 s just to be accepted** [THEORETICAL]; the extra requests get HTTP 429 and must be retried after `Retry-After`. Many different clients, or a raised limit (as in the M6 benchmark: 1,000 tokens, 100/s), can submit faster.

**Step 2 — the queue.** Suppose all 200 jobs are in the queue. RabbitMQ gives one message to each scheduler: **3 unacknowledged, 197 ready**.

**Step 3 — processing.** Each scheduler runs one job at a time, so at most **3 Predict calls** are in flight. The worker can batch at most those 3 images together.

**Step 4 — autoscaling.** KEDA sees 197 ready messages. Desired workers = ceil(197 ÷ 5) = 40, capped at **max 2**. A second worker pod is created; it needs model loading time (measured: Ready within 25 s in the hosted run, about 35 s on the laptop). Note: a second worker does **not** add schedulers; there are still only 3 jobs in flight. It helps only when the single worker's CPU is the bottleneck.

**Step 5 — drain time [THEORETICAL].** Drain time ≈ jobs ÷ processing rate. The processing rate for a large backlog was **never measured**. **Measured anchor:** the hosted S2 benchmark sustained **8 jobs/s** with no backlog growth (the highest rate *tested*, not the maximum; 4 schedulers). S2 also measured a server latency of about 33–34 ms (p50) per job at those low rates.

**Illustrative estimate only, not a measurement:** if one scheduler could finish one job every ~34 ms back to back, it would reach about 1 ÷ 0.034 s ≈ 29 jobs/s. Latency is **not** proof of sustainable throughput: under a backlog, Redis, RabbitMQ, the worker's CPU and batching all interact, and no backlog drain rate was measured. Treat 29 jobs/s as a theoretical sketch for one scheduler, never as a capacity figure.

| Assumed processing rate | 100 jobs | 200 jobs | Basis |
|---|---|---|---|
| 8 jobs/s | 12.5 s | 25 s | highest rate tested (S2) |
| 25 jobs/s | 4 s | 8 s | assumption |
| 50 jobs/s | 2 s | 4 s | assumption |

**Docker Compose (default `app` profile):** 1 scheduler and 1 worker → only **1 job in flight**; batches have size 1; the worker is mostly idle while the scheduler talks to Redis and RabbitMQ.

**The 1-hour TTL:** a job whose record expires while still in the queue is dropped (`GET` → 404). Backlogs must drain well within an hour.

### 5.7 How a 200-job backlog drains, step by step [THEORETICAL]

Using an assumed rate of 25 jobs/s and 3 schedulers:

| Time | Ready | Unacked | Completed | Workers |
|---|---|---|---|---|
| 0 s | 197 | 3 | 0 | 1 (KEDA asks for 2) |
| 2 s | 147 | 3 | 50 | 1 |
| 4 s | 97 | 3 | 100 | 1 |
| 6 s | 47 | 3 | 150 | 1 |
| 8 s | 0 | 0 | 200 | 1 (second worker may still be starting) |

At this rate the backlog is gone **before** the second worker is Ready. The HPA then scales back to 1 after the project's 60 s scale-down stabilization window, which the ScaledObject sets in place of the Kubernetes default of 300 s (measured in the hosted run: desired 1 within 51 s of the queues going idle, the pod gone within 55 s). Autoscaling pays off for backlogs that last longer than a worker's start-up time.

---

## Part 6 — Workers, schedulers and scaling

### 6.1 How many of each process runs

| Deployment mode | Schedulers | Inference workers | Notes |
|---|---|---|---|
| Local Python (README "Run the platform") | as many as you start (normally 1) | as many as you start (normally 1) | or the local `inference_worker` instead of both |
| Compose, profile `app` | 1 | 1 | `docker compose --profile app up -d --wait` |
| Compose, + `multi-worker` | 1 (`--scale scheduler=2` in DOCKER.md's full-stack command) | 2 (`inference-worker`, `inference-worker-2`) | a second worker is a separately named service, not `--scale` |
| M3 fault drill (hosted) | 2 | 2 | |
| M6 benchmark (hosted) | 4 (`--scale scheduler=4`) | 1 | |
| Kubernetes (`k8s/`) | 3 | 1, KEDA 1–2 | ScaledObject paused at 1 by default |

**Processes vs containers vs pods.** Each scheduler or worker is one Python **process**. In Compose each process runs in its own **container**; in Kubernetes each runs in its own **pod** (one container per pod). The local mode runs plain processes without containers.

### 6.2 Why several schedulers

- Each scheduler processes one job at a time (prefetch 1), so more schedulers = more jobs in flight.
- If one scheduler crashes, the others keep consuming; the crashed one's job is redelivered.
- Schedulers are cheap (about 41 MiB each in M6; core image, no torch).
- Limitation: schedulers are not autoscaled; their number is fixed.

### 6.3 What the WorkerManager does
It receives a heartbeat from every gRPC worker every 3 s (worker ID `{hostname}-{pid}-{8 hex}`, address, active jobs, capacity) and stores it in the Redis registry. A worker whose heartbeat is older than 10 s is UNRESPONSIVE; a draining worker reports capacity 0. Schedulers read the registry (cached for 1 s) to choose workers. If the WorkerManager is down, registry entries expire and schedulers find no workers (jobs are delayed, not lost), even though the workers are still running.

### 6.4 How the worker is chosen
`WorkerSelector`: only HEALTHY workers; limit per worker = min(capacity, 8); load = max(reported active jobs, this scheduler's own in-flight calls); lowest load ratio wins; ties are broken at random. Failover: if the call fails with UNAVAILABLE or RESOURCE_EXHAUSTED, `RemoteClassifier` tries one other worker (2 tries in total) without counting an attempt. Timeouts and remote errors are not failed over; they become a normal retry.

### 6.5 How autoscaling decides

KEDA's RabbitMQ scaler reads the **ready** message count of `ml.jobs.image_classification` every 5 s (`pollingInterval`). It exposes that as an external metric to a Kubernetes HPA named `keda-hpa-inference-worker`. The HPA computes `desired = ceil(ready ÷ 5)` and clamps it to **min 1, max 2**. Scale-down waits for a stabilization window of **60 s**. This is the project's own setting: `k8s/autoscaling/inference-worker-scaler.yaml` sets `advanced.horizontalPodAutoscalerConfig.behavior.scaleDown.stabilizationWindowSeconds: 60`. Without it, the Kubernetes HPA would use its usual scale-down default of 300 s. The window is a minimum wait, not an exact removal time: the actual removal happens later, after HPA reconciliation and the worker's graceful drain.

### 6.6 M5 result vs the PDF target

| | Value |
|---|---|
| PDF example | 1 → 3 workers |
| Committed configuration | min 1, max 2 (chosen for the 8 GB laptop) |
| Verified | **1 → 2 → 1** on a GitHub-hosted Kind cluster, run `52141151242` |
| Not verified | 1 → 3; multi-worker scaling on the laptop; failures during scaling |

### 6.7 Configured vs tested vs theoretical capacity

| Kind | Statement |
|---|---|
| **Configured** | K8s: 3 schedulers, 1–2 workers, 16 concurrent RPCs per worker, batches up to 4 |
| **Tested** | 8 jobs/s sustained for 60 s (S2); 100.4 req/s for a standalone worker at batch size 4 with 16 concurrent clients (S1); about 49 req/s through `/v1/predict` (S4; the plateau coincided with the load generator's 50 req/s cap and the API's 1-CPU limit; the actual bottleneck was not isolated) |
| **Theoretical** | Larger rates from more schedulers or workers; never measured. 8 jobs/s is **not** a maximum. |

---

## Part 7 — Failure scenarios

How to read the table: **Detect** is how the system notices; **Job** is what happens to the job being processed; **Recovery** is who fixes it; **Evidence** is how it was verified.

| # | Scenario | What fails and how it is detected | The current job | Who recovers / manual action | Evidence and remaining risk |
|---|---|---|---|---|---|
| 1 | **One job fails** (temporary error) | The gRPC call or I/O raises an error in `JobProcessor` | Back to QUEUED; retried after 5 s, then 15 s; FAILED after attempt 3 → DLQ | Automatic. Manual: inspect `ml.jobs.dead` | [VERIFIED] unit + live tests |
| 1b | One job fails permanently (image missing or undecodable) | `ImageNotFoundError` / `InvalidImageError` | FAILED at once, no retry → DLQ | Automatic | [VERIFIED] drill Phase 3 |
| 2 | **One worker crashes mid-job** | gRPC UNAVAILABLE; heartbeats stop → UNRESPONSIVE after 10 s | Failover to another worker in the **same** attempt; if none is available, a normal retry | Automatic; Compose/Kubernetes restart the container | [VERIFIED] drill run #5: 120/120 completed, 1 mid-call failover; new connections fail over after 5 s (T2) |
| 3 | **All workers crash** | No HEALTHY worker in the registry | Messages cycle through the 5 s delay queue **without** using attempts | Restart policy (Compose `unless-stopped`; Kubernetes Deployment) brings workers back | [PARTIAL] unit tests; not drilled with all workers down. Risk: a long outage can exceed the 1 h TTL |
| 4 | **One scheduler crashes** | RabbitMQ sees the AMQP connection close | Message redelivered; BUSY until the 30 s lease expires; attempt 2 by another scheduler | Automatic | [VERIFIED] drill run #5: completed 30.4 s after the kill |
| 5 | **All schedulers crash** | No consumers on the queue | Messages stay in the queue (unacked ones return to ready). PROCESSING leases expire | When a scheduler restarts it reclaims them; the maintenance sweep republishes stuck jobs | [PARTIAL] single-scheduler crash tested; all-down not drilled |
| 6 | **Redis down** | Connection errors (2 s timeout) | API: `POST` endpoints answer **503** (rate limiter fails closed), `GET /v1/jobs` 503; schedulers REQUEUE after 5 s; nothing is claimed | Automatic reconnect when Redis returns | [PARTIAL] 503 verified locally and in a container (`docker pause`); a real Redis restart was not drilled. With `appendonly yes`, data survives a clean restart |
| 7 | **RabbitMQ down** | Publish/connect errors (3 s connect timeout) | API: `POST /v1/jobs` → 503 (image and record removed if the publish definitely failed); consumers reconnect every 5 s | Automatic reconnect; maintenance republishes jobs left QUEUED | [PARTIAL] unit tests; a real RabbitMQ container restart was **not** verified. Durable queues + persistent messages should survive a broker restart |
| 8 | **Database down** | There is no separate database; Redis is the job store | See #6 | — | — |
| 9 | **API crashes** | Compose health check / Kubernetes probes; client sees connection errors | Jobs already published are unaffected. A crash between "record written" and "published" leaves a QUEUED job with no message | Restart policy; maintenance republishes it after ~5–6 min (300 s stale + sweep interval) | [PARTIAL] unit tests for the sweep. In-flight `/v1/predict` requests are lost; clients must retry |
| 10 | **Container restarts** | Docker restart policy `unless-stopped` (Compose); the Deployment/StatefulSet controller (Kubernetes) | Same as the crash case of that process type (rows 2, 4, 9) | Automatic restart of a process that exits by itself | [PARTIAL] the policy is configured, but an automatic restart after a real crash was not measured. In the drill, containers stopped with `docker kill` stayed exited (exit code 137, 0 restarts), so the *other* processes had to recover the jobs — see the note below |
| 11 | **Pod killed** | Kubernetes Deployment controller | Same as the process crash case; a new pod is created | Automatic | [NOT VERIFIED] no Kubernetes failure path was tested; graceful removal on scale-down **was** verified |
| 12 | **Duplicate delivery** | Claim script sees FINISHED or a valid lease | FINISHED → ACK (dropped); BUSY → DELAY | Automatic | [VERIFIED] unit + live tests |
| 13 | **Job takes too long** | gRPC deadline 30 s → `InferenceTimeoutError`; lease renewal stops after 300 s | Timeout = temporary error → retried (max 3 attempts) | Automatic | [VERIFIED] unit tests. Risk: Python cannot stop a running inference thread; a truly hung worker must be killed |
| 14 | **Worker unhealthy** (alive but not serving) | Heartbeats stop or report draining → not selected; Compose health check marks it `unhealthy`; Kubernetes liveness probe restarts it | New jobs go to other workers | Kubernetes: automatic restart. Compose: Docker does **not** restart a merely unhealthy container — manual `docker compose restart <service>` | [PARTIAL] selection logic unit-tested |
| 15 | **Host goes down** | Everything stops | Unacked messages return to ready after the broker restarts; leases expire | Restart the host and the stack; jobs resume if Redis and RabbitMQ data volumes survived | [NOT VERIFIED]. Single host only: no replication of Redis or RabbitMQ |

> **Note on scenario 10:** the drill required each killed container to show exit code 137 and **0 restarts**, which proves the job was recovered by the remaining schedulers and workers, not by a restarted copy of the killed one. Whether and when Docker restarts a container after a real crash (rather than a `docker kill`) was not measured.

### 7.1 What is not handled

- **Recovery exhaustion [NOT IMPLEMENTED]:** a job that keeps being republished but never processed is retried every 300 s until its TTL; `recovery_count` is recorded but not acted on.
- **Orphaned images [NOT IMPLEMENTED]:** some crash sequences leave an image file behind; there is no cleanup task.
- **Multi-host failover [NOT IMPLEMENTED]:** Redis and RabbitMQ are single instances.

---

## Part 8 — Docker from scratch

### 8.1 The concepts

- **Image:** a read-only package of a file system plus start instructions (for example `ml-serving-ml:m4`). Built once, copied anywhere.
- **Container:** a running (or stopped) instance of an image, with its own processes, network address and writable layer.
- **Dockerfile:** the recipe for building images. **docker-compose.yml:** the recipe for running several containers together.
- **Multi-stage build:** one Dockerfile with several stages; later stages copy only what they need from earlier ones, so the final images stay small. Here: `core` (199 MB, no torch) and `ml` (1.22 GB, CPU torch + weights).
- **Network:** Compose creates one network; containers reach each other by service name (`redis`, `rabbitmq`, `inference-worker`).
- **Environment variables:** how settings reach the code. Compose passes only the three credentials from `.env` plus each service's `environment:` block; everything else uses code defaults.
- **Secrets:** here, passwords in the untracked `.env`. They are never baked into images.
- **Volume:** storage that outlives containers: `redis-data`, `rabbitmq-data`, `image-data`, `prometheus-data`.
- **Health check:** a command Docker runs to decide whether a container is healthy (for example `redis-cli ping`).
- **Restart policy:** `unless-stopped` for every service: restart after a crash, but not after you stopped it yourself.

### 8.2 The Compose services

| Service | Image | Profile | Host port (127.0.0.1 only) | Memory / CPU limit | Health check |
|---|---|---|---|---|---|
| `redis` | `redis:7-alpine` | (always) | 6379 | 256 MB / 0.5 | `redis-cli ping` |
| `rabbitmq` | `rabbitmq:4-management` | (always) | 5672, 15672 (UI) | 512 MB / 1.0 | port connectivity |
| `api` | `ml-serving-ml:m4` | `app` | 8000 | 768 MB / 1.0 | `/health` |
| `worker-manager` | `ml-serving-core:m4` | `app` | — | 128 MB / 0.25 | gRPC channel ready |
| `inference-worker` | `ml-serving-ml:m4` | `app` | — | 1 GB / 2.0 | gRPC Health = SERVING |
| `inference-worker-2` | `ml-serving-ml:m4` | `multi-worker` | — | 1 GB / 2.0 | same |
| `scheduler` | `ml-serving-core:m4` | `app` | — | 256 MB / 0.5 | none |
| `maintenance` | `ml-serving-core:m4` | `app` | — | 128 MB / 0.25 | none |
| `prometheus` | `prom/prometheus` v3.13.7 | `monitoring` | 9090 | 256 MB / 0.5 | `/-/ready` |

Only `redis` and `rabbitmq` have fixed container names (`ml-serving-redis`, `ml-serving-rabbitmq`); others are named `ml-serving-<service>-<n>`.

### 8.3 Project commands

All need **Docker Desktop** running. Building the `ml` image downloads PyTorch (large network download) and the MobileNetV2 weights; the full application stack needs several GB of free RAM.

```powershell
# Build the two application images (network download for ml)
docker build --target core -t ml-serving-core:m4 .
docker build --target ml -t ml-serving-ml:m4 .

# Start Redis and RabbitMQ only
docker compose up -d
docker compose ps

# Start the application stack (needs the images above)
docker compose --profile app up -d --wait

# Status, logs, resource use
docker compose --profile app ps
docker compose logs -f scheduler
docker stats --no-stream

# Restart or stop one service
docker compose restart scheduler
docker compose stop api scheduler worker-manager inference-worker maintenance

# Check the configuration without printing secrets
docker compose config --quiet
```

**Careful:**
- `docker compose --profile app down` **removes** the containers but keeps the volumes.
- `docker compose down -v` **deletes the volumes**: all Redis jobs, the RabbitMQ queues and messages (including the DLQ), uploaded images and Prometheus history are lost. Do not use it unless you really want to erase that data.
- `docker compose config` without `--quiet` prints the credentials.
- The RabbitMQ user is created only on the first start with an empty volume; changing `.env` later does not change the existing login.

---

## Part 9 — Kubernetes and autoscaling

### 9.1 Concepts

- **Cluster:** a set of machines (nodes) managed by Kubernetes. **Kind** runs a whole cluster inside Docker containers; here one container, `ml-serving-control-plane`.
- **Node:** a machine that runs pods. **Pod:** the smallest unit; one or more containers sharing a network address.
- **Deployment:** keeps N identical pods running and replaces failed ones. **StatefulSet:** like a Deployment but with stable names and its own volumes (used for Redis and RabbitMQ).
- **Service:** a stable DNS name for pods (all Services here are headless ClusterIP; nothing is exposed outside the cluster).
- **ConfigMap / Secret:** configuration and credentials injected as environment variables.
- **PVC (PersistentVolumeClaim):** a request for storage.
- **Probes:** startup, readiness (receive traffic?) and liveness (restart?) checks.
- **HPA (Horizontal Pod Autoscaler):** changes a Deployment's replica count from a metric.
- **KEDA:** adds event-driven metrics (here the RabbitMQ queue length) to the HPA and can scale to and from idle.

### 9.2 The manifests

| Resource | Kind | Replicas | Image | Resources |
|---|---|---|---|---|
| `redis` | StatefulSet + volume | 1 | `redis:7.4.12-alpine` | — |
| `rabbitmq` | StatefulSet + volume | 1 | `rabbitmq:4.4.2-management` | ports 5672, 15672, 15692 |
| `worker-manager` | Deployment | 1 | `ml-serving-core:m4` | TCP probes on 50052 |
| `inference-worker` | Deployment | 1 (KEDA 1–2) | `ml-serving-ml:m4` | requests 512Mi / 250m, limits 1Gi / 2 |
| `scheduler` | Deployment | 3 | `ml-serving-core:m4` | 96Mi request / 256Mi limit |
| `maintenance` | Deployment | 1 | `ml-serving-core:m4` | — |
| `api` | Deployment | 1 | `ml-serving-ml:m4` | 384Mi request / 768Mi limit; `/health` probes |

Plus: Namespace `ml-serving`; ConfigMap `ml-serving-config`; PVC `image-data` (1 Gi, ReadWriteOnce, storage class `standard`); Secret `ml-serving-secrets` (created from `.env`, never committed). All application images use `imagePullPolicy: Never` (they must be loaded into Kind).

**Autoscaling** (`k8s/autoscaling/inference-worker-scaler.yaml`): TriggerAuthentication `rabbitmq-auth` (reads the Secret) and ScaledObject `inference-worker`: `minReplicaCount 1`, `maxReplicaCount 2`, `pollingInterval 5`, trigger `rabbitmq`, mode `QueueLength`, value `5`, queue `ml.jobs.image_classification`, HPA scale-down stabilization window 60 s (the project's setting; the Kubernetes default is 300 s), and the annotation `autoscaling.keda.sh/paused-replicas: "1"`, so it is **paused at 1 worker by default** and must be unpaused deliberately.

### 9.3 The verified hosted experiment (run `52141151242`)

- **Environment:** GitHub-hosted `ubuntu-24.04`, 4 CPUs, 15 GiB RAM; throwaway Kind v0.33.0 cluster, Kubernetes v1.36.4; KEDA 2.21.2 core (SHA-256 checked). Application commit `ab43fe4`, workflow commit `8e35066`.
- **Deploy:** 9/9 pods Ready, 0 restarts; `kubectl diff -k k8s/` empty.
- **Scale-up:** schedulers scaled to 0 so jobs waited as ready messages; 20 jobs submitted 0.55 s apart (0 HTTP 429). The HPA asked for 2 workers within 15 s; the second worker was Ready within 25 s. Schedulers back to 3.
- **Jobs:** 20/20 COMPLETED on attempt 1; split **8 / 12** between the workers.
- **Scale-down:** desired 1 within 51 s of the queues going idle; second pod gone within 55 s; registry back to 1 worker within 83 s; the removed worker drained gracefully.
- **Restore:** paused again at 1 worker; `kubectl diff` empty for `k8s/` and `k8s/autoscaling/`.

**Not tested:** 1 → 3; failures during scaling; the laptop's cluster (it could not hold two workers); performance (20 jobs is a functional test, not a load test); multi-node clusters; scheduler autoscaling.

---

## Part 10 — Redis and RabbitMQ

### 10.1 Redis responsibilities

| Key pattern | Type | Written by | Purpose |
|---|---|---|---|
| `job:{job_id}` | hash, TTL 3,600 s | API, schedulers, maintenance | Job state, attempts, lease, result |
| `worker:{worker_id}` | hash, TTL | WorkerManager | Worker address, capacity, active jobs, last heartbeat |
| `workers:index` | sorted set, TTL | WorkerManager | Index of known workers |
| `worker_address:{address}` | string, TTL | WorkerManager | Maps an address to its current worker ID |
| `rate_limit:{client_ip}` | hash (`tokens`, `ts_us`), with TTL | API middleware | Token bucket |

Settings: `REDIS_HOST`, `REDIS_PORT` (6379), `REDIS_DB` (0; live tests use DB 15), password from `REDIS_PASSWORD`, 2 s timeout. Compose runs Redis with `appendonly yes`, `maxmemory 128mb` and `noeviction` (Redis refuses writes instead of silently evicting job records when full).

### 10.2 RabbitMQ responsibilities

The exchanges and queues in Part 5.1. Connection settings: `RABBITMQ_HOST`, `RABBITMQ_PORT` (5672), `RABBITMQ_VHOST` (`/`), user and password from `.env`, connect timeout 3 s, publish confirm timeout 5 s. The management UI is at `http://127.0.0.1:15672` (Compose). RabbitMQ also exposes Prometheus metrics on 15692.

### 10.3 Outage behaviour and tests
See Part 7, rows 6 and 7. Tests: `test_job_infrastructure_integration.py` and `test_remote_pipeline_integration.py` run against the real services (skipped if unreachable); `test_job_topology.py`, `test_job_store.py`, `test_rate_limiter.py` cover the logic.

---

## Part 11 — ML inference

### 11.1 The pipeline

1. **Model loading:** `torchvision.models.mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)`, switched to evaluation mode, once per process. Locally, torchvision downloads the weights (about 13.6 MB) on the first real load and caches them. In the `ml` Docker image they are downloaded at build time, checked by SHA-256 and stored in `/opt/torch-cache`, so containers need no network.
2. **Preprocessing** (`app/services/image_preprocessing.py`): decode the bytes with Pillow, convert to RGB, then apply `weights.transforms()` (resize, center-crop to 224 × 224, convert to a tensor, normalize with ImageNet mean and standard deviation).
3. **Inference:** stack N images into a tensor `[N, 3, 224, 224]` and run one forward pass under `torch.inference_mode()` (no gradient bookkeeping).
4. **Postprocessing:** softmax → the 5 highest scores (`TOP_K = 5`) → `{label, score}` pairs using the ImageNet class names.

### 11.2 CPU vs GPU
The project is **CPU-only**: the CPU wheels of torch 2.14.1 / torchvision 0.29.1, no CUDA. `TORCH_NUM_THREADS` sets PyTorch's thread count once (default 4; Compose uses 1 for the API and 2 for workers). A GPU would make each batch much faster and make larger batches worthwhile, but it was neither needed nor available.

### 11.3 Memory
One process with the model uses roughly 300–340 MB of RAM (M6: inference-worker container about 300 MiB; API about 284–373 MiB). Larger batches need more memory (S1 batch 16: up to about 690 MiB). This is why the 8 GB laptop could not hold two workers alongside everything else.

### 11.4 Why inference is separate from the API
See Part 2.6: responsiveness, independent scaling, isolation of crashes, and cheap torch-free schedulers.

### 11.5 Dynamic batching
`DynamicBatcher` (`app/workers/batcher.py`) collects concurrent requests: the first request starts a timer; the batch is sent to the model when it has **4 images** (`DYNAMIC_BATCH_MAX_SIZE`) or after **10 ms** (`DYNAMIC_BATCH_MAX_WAIT_MS`), whichever comes first. Only one batch runs at a time, in a thread, so the gRPC event loop keeps accepting requests. A bad image in a batch fails only its own request.

**Trade-offs (measured in M6 S1, standalone worker, 2 CPUs, 16 concurrent clients):**

Two different times appear in this table; do not confuse them:

- **End-to-end request latency** is what the benchmark client measured for each gRPC `Predict` call, from sending it to receiving the answer. It includes waiting in the batcher queue behind other requests, the whole batch's inference, and gRPC overhead. With 16 clients always waiting, most of it is queueing.
- **Model inference time per image** is derived from the worker's metrics: the total time spent in batch inference ÷ the 864 images processed. It is only the model's own compute share per image, not what a client waits.

| Batch size | Median throughput | Median p50 end-to-end request latency | Mean batcher queue wait per run | Model inference time per image (derived) |
|---|---|---|---|---|
| 1 | 49.3 req/s | 321.6 ms | 291.2–295.1 ms | 20.1 ms |
| **4** | **100.4 req/s** | **153.6 ms** | 110.3–113.9 ms | **9.9 ms** |
| 8 | 66.7 req/s | 239.4 ms | 111.3–113.1 ms | 15.1 ms |
| 16 | 55.7 req/s | 286.8 ms | 1.2–1.3 ms | 17.7 ms |

- Batching amortizes per-call overhead, so the model inference time per image fell from 20.1 ms to 9.9 ms at batch size 4, and the end-to-end request latency (p50) fell from 321.6 ms to 153.6 ms.
- Larger batches were **slower per image** on this 2-CPU runner (likely cache and memory effects; not investigated further), and a request waits for the whole batch.
- The 10 ms wait adds latency when traffic is light; it costs little when traffic is heavy because batches fill immediately.
- The PDF suggests 8 images / 20 ms; the project's defaults (4 / 10 ms) match this measurement.

---

## Part 12 — Testing

### 12.1 Tools and terms

- **pytest:** the test runner. `python -m pytest` finds `tests/test_*.py` and runs every `test_*` function.
- **Fixture:** a reusable setup function (`tests/conftest.py`), for example a test client or a temporary folder.
- **Fake / mock:** a stand-in object. `tests/job_fakes.py` provides in-memory Redis and RabbitMQ so most tests need no services. A tiny fake network replaces MobileNetV2, so no weights are downloaded.
- **Test client:** FastAPI's `TestClient` calls the app in-process without a real server.
- **Integration test:** uses real Redis, RabbitMQ or gRPC servers; **skipped automatically** if a service is unreachable. Live tests use Redis DB 15 and uniquely named queues, and clean up after themselves.
- **Parametrized test:** one function run with several inputs; each counts as a separate test in the 1,433.
- **Collection:** pytest's discovery step (`--collect-only` lists tests without running them).
- **JUnit XML:** a machine-readable results file (`--junitxml`) analysed by the full-suite workflow.
- **Skip:** a test that deliberately did not run (for example a Windows-only check on Linux).
- **Focused run:** `python -m pytest tests/test_rate_limiter.py -v`; **full run:** `python -m pytest`.

### 12.2 Every test module

| Module | Component | Type | Protects against |
|---|---|---|---|
| `test_health.py` | `/health` | unit | broken liveness endpoint |
| `test_config.py` | `Settings` | unit | wrong defaults, leaked secrets in reprs |
| `test_image_classification.py` | preprocessing, classifier output | unit | wrong tensor shapes, bad top-5 |
| `test_prediction_api.py` | `/v1/predict` | API | wrong status codes, broken preprocessing |
| `test_batch_inference.py` | `predict_batch`, thread setting | unit | batch mixing, bad-image isolation |
| `test_benchmark_script.py` | `scripts/benchmark_batch_inference.py` | tooling | broken benchmark (1 Windows-only skip on Linux) |
| `test_image_storage.py` | image storage | unit | path traversal, lost files |
| `test_job_schemas.py` | job schemas, `JobMessage` | unit | contract drift |
| `test_job_service.py` | submission order and cleanup | unit | deleting data after an uncertain publish |
| `test_jobs_api.py` | `/v1/jobs` routes | API | wrong 202/404/413/415/503 behaviour |
| `test_job_store.py` | lease renewal, recovery marking | unit | lease bugs |
| `test_job_topology.py` | RabbitMQ topology, delayed copies | unit | wrong queue arguments, lost retries |
| `test_inference_worker.py` | local worker: claim/ACK, retries, duplicates | unit | double processing, wrong ACK |
| `test_lease_heartbeat.py` | `LeaseHeartbeat` | unit | leases expiring during long inference |
| `test_job_recovery.py` | recovery sweep | unit | stuck jobs, duplicate republishing |
| `test_maintenance.py` | maintenance process | unit | crash loops, bad settings |
| `test_job_infrastructure_integration.py` | real Redis + RabbitMQ | integration | real Lua/AMQP behaviour |
| `test_classifier.py` | torch-free classifier seam | unit | torch leaking into schedulers |
| `test_grpc_contract.py` | proto + generated code | unit | contract drift |
| `test_dynamic_batcher.py` | `DynamicBatcher` | unit | lost requests, wrong flush timing |
| `test_inference_server.py` | gRPC servicer | unit | wrong status codes |
| `test_inference_server_lifecycle.py` | worker start/stop | unit | unclean shutdown |
| `test_grpc_smoke_client.py` | `scripts/grpc_predict_smoke.py` | tooling | broken smoke tool |
| `test_worker_registry.py` | Redis worker registry | unit | wrong HEALTHY/UNRESPONSIVE states |
| `test_worker_heartbeat.py` | heartbeat sender | unit | missing heartbeats |
| `test_worker_manager.py` | WorkerManager process | unit | registry not updated |
| `test_worker_selector.py` | `WorkerSelector` + random tie-break | unit | always choosing one worker, overloading |
| `test_inference_client.py` | gRPC client, 5 s connect timeout | unit | 20 s stalls, wrong error mapping |
| `test_remote_classifier.py` | failover, reservations | unit | double failover, leaked reservations |
| `test_job_processor_remote.py` | processor with remote classifier | unit | wrong DELAY/attempt accounting |
| `test_job_consumer.py` | consumer loop | unit + some live | lost messages on reconnect |
| `test_scheduler.py` | scheduler process | unit | bad shutdown, torch import, metrics server |
| `test_remote_pipeline_integration.py` | full remote path, M3 crash tests | integration | worker death, scheduler crash, DLQ handling |
| `test_metrics.py` | metrics module | unit | metrics server not releasing its port |
| `test_job_metrics.py` | job metrics | unit | wrong counters |
| `test_rate_limiter.py` | token bucket (live Redis DB 15) | unit + live | spending one token twice, wrong refill |
| `test_rate_limit_middleware.py` | middleware + wiring | API | unlimited routes, 503 handling |
| `test_deployment_commands.py` | start commands in deployment files | config | missing `--no-proxy-headers` |
| `test_load_test.py` | `scripts/load_test.py` | tooling | wrong percentiles, pacing, exit codes |
| `test_dynamic_batching_benchmark.py` | `scripts/benchmark_dynamic_batching.py` | tooling | wrong batch analysis |
| `test_sample_resources.py` | `scripts/sample_resources.py` | tooling | wrong CPU/memory parsing |
| `test_m6_benchmark_workflow.py` | the M6 workflow's embedded analysis | tooling | false PASS, unbounded timeouts |

### 12.3 The final verified result

| Item | Value |
|---|---|
| Workflow | `.github/workflows/full-test-suite.yml`, run **`52178960410`** |
| Tested commit | `b584a0260dcbd72cee1505915d24a041a5f538a2` |
| Workflow commit | `144492826a6f6b54b6dd04491ca71d81de52f7b8` |
| Environment | GitHub-hosted `ubuntu-24.04`, 4 CPUs, 15 GiB; Python 3.11.18, pytest 8.4.2, torch 2.14.1+cpu; real RabbitMQ 4.4.2 and Redis 7.4.12 |
| Collected | **1,433** tests from **42/42** modules |
| Result | **1,432 passed, 0 failed, 0 errors, 1 skipped**, exit code 0, about 2.5 minutes |
| The skip | `test_benchmark_script.py::test_process_memory_reads_working_set_and_peak` — uses the Windows memory API, so it is skipped on Linux (expected) |
| After the run | Redis DB 15 empty; DLQ 0 |
| Verdict | **PASS** |

**What this proves:** every unit, API, tooling and live integration test passes on a clean Linux machine against real Redis and RabbitMQ, from an exact commit.

**What it does not prove:** behaviour of the Docker images or the Compose stack (covered by the drill and benchmarks), Kubernetes behaviour (covered by the M5 run), performance, long-running stability, or that the Windows-only test passes on Windows in this run.

---

## Part 13 — M6 benchmarking

All figures are from run **`52170024708`** (application `ecc3eee`, workflow `b136754`), GitHub-hosted runner with 4 CPUs (AMD EPYC) and 15.6 GiB RAM. Overall: **PASS, 13/13 checks**.

**Job accounting (asynchronous `POST /v1/jobs` jobs only):** **994** jobs were created across S2 and S3, and all 994 ended COMPLETED on attempt 1. This counts every job the server created, warm-up included:

| Scenario | Jobs created | Of which measured / accepted | Evidence in the artifact |
|---|---|---|---|
| S2 at 2 / 4 / 8 jobs/s | 140 + 280 + 560 = **980** | 120 + 240 + 480 = **840** measured (the other 140 were sent during the 10 s warm-up at each rate) | `s2/s2-rate{2,4,8}.ids` and `.states.tsv`; the `phase` column of `s2/s2-rate{2,4,8}.csv` (20 / 40 / 80 `warmup` rows); `summary.md` column "jobs created / not finished" |
| S3 burst + recovery | 11 + 3 = **14** | 14 accepted (HTTP 202) | `s3/s3-burst.ids`, `s3/s3-recovery.ids` and their `.states.tsv` |
| **Total** | **994** | **854** measured or accepted | every `.states.tsv` line reads `COMPLETED 1` |

S1 (gRPC requests to a standalone worker) and S4 (synchronous `POST /v1/predict` requests) are **inference requests**, not jobs, and are not part of these counts.

### 13.1 Scenarios

| Scenario | What | Load model |
|---|---|---|
| S1 | Standalone gRPC worker, batch sizes 1, 4, 8, 16; 3 runs each | closed loop, 16 concurrent clients |
| S2 | Jobs at 2, 4, 8 jobs/s for 60 s each, full Compose stack, 4 schedulers | open loop (fixed arrival rate) |
| S3 | Default limiter, burst of 30 submissions in 1 s, then recovery | open loop |
| S4 | Synchronous `/v1/predict` at concurrency 1, 2, 4 | closed loop |

### 13.2 S1 results
See Part 11.5. **Batch size 4 was best:** 100.4 req/s median, p50 153.6 ms.

### 13.3 S2 results

| Rate | Completed | Errors | Server p50 / p95 | Client p50 | Backlog max |
|---|---|---|---|---|---|
| 2 jobs/s | 120/120 | 0 | 33.3 / 42.6 ms | 518.5 ms | 1 |
| 4 jobs/s | 240/240 | 0 | 33.1 / 40.9 ms | 519.0 ms | 2 |
| 8 jobs/s | 480/480 | 0 | 34.0 / 41.9 ms | 519.0 ms | 4 |

- **Server latency** = `updated_at − created_at` in Redis (job created → result stored).
- **Client latency** (about 519 ms) is dominated by the 0.5 s polling interval, not by the server.
- 8 jobs/s is the highest rate **tested**, not the system's maximum.

### 13.4 S3 results

| Phase | Requests | Accepted (202) | HTTP 429 | HTTP 5xx | Jobs |
|---|---|---|---|---|---|
| Burst (30/s for 1 s) | 30 | 11 | 19 | 0 | 11/11 completed |
| Recovery (after 6 s, 1/s for 3 s) | 3 | 3 | 0 | 0 | 3/3 completed |

The 19 HTTP 429 responses are the **expected** rate-limiter rejections (10 tokens + about 1 refilled during the second).

### 13.5 S4 results

| Concurrency | Throughput | p50 | p95 | Errors |
|---|---|---|---|---|
| 1 | 39.30 req/s | 24.8 ms | 28.9 ms | 0 |
| 2 | 49.10 req/s | 18.7 ms | 30.3 ms | 0 |
| 4 | 48.87 req/s | 18.2 ms | 43.6 ms | 0 |

The plateau at about 49 req/s **coincides** with the load generator's own 50 req/s cap and the API container's 1-CPU limit; it is not a measured API limit.

### 13.6 Limitations of these benchmarks
- One shared, virtualized GitHub runner; other tenants can affect timings.
- Short runs (60 s per rate); no soak test.
- The load generator caps itself (50 starts/s, 100 polls/s).
- One worker in S2–S4; no multi-worker capacity curve.
- Not a production benchmark and not a comparison with other serving systems.

---

## Part 14 — Rate limiting

### 14.1 Token bucket
Each client address has a bucket of up to **10 tokens** (`RATE_LIMIT_CAPACITY`) that refills at **2 tokens per second** (`RATE_LIMIT_REFILL_PER_SECOND`). Every limited request takes one token. An empty bucket → HTTP **429** `Rate limit exceeded. Retry after N second(s).` with a `Retry-After: N` header (whole seconds, at least 1). So a client can burst 10 requests and then sustain 2 per second.

### 14.2 Why Redis, and why atomic
The API may run as several processes or pods; a bucket in local memory would let each process allow 10. In Redis the bucket is shared. One **Lua script** reads, refills, takes a token and writes back as one step, so two concurrent requests can never spend the same token. Time comes from Redis's own clock (`TIME`), so API hosts' clocks do not matter. An idle bucket key expires once it would be full again (capacity ÷ refill + 1 s = 6 s), so idle clients cost no memory.

### 14.3 Behaviour details
- Only `POST /v1/jobs` and `POST /v1/predict` are limited; `GET` endpoints and `/health` are not.
- **Client identity** = the connection's peer address. `--no-proxy-headers` stops clients from faking it with `X-Forwarded-For`. Consequence: everything behind one NAT, port-forward or Docker port mapping shares one bucket.
- **Redis down → 503 (fail-closed)**: `Rate limiting is temporarily unavailable. Please retry.` With the limiter on (the default), `/v1/predict` also needs Redis.
- `RATE_LIMIT_ENABLED=false` disables it (the API logs a warning at startup).

### 14.4 How it was tested
- Unit and live tests: `test_rate_limiter.py` (real Redis DB 15), `test_rate_limit_middleware.py`, `test_deployment_commands.py`. [VERIFIED]
- Local uvicorn: 429 with `Retry-After`, 503 with Redis down. [VERIFIED]
- Compose container (2026-12-27): 429 after the bucket emptied, 503 with Redis paused (`docker pause`), recovery after unpause, key `rate_limit:172.18.0.1` observed. [PARTIAL] — `Retry-After` and `X-Forwarded-For` behaviour were **not** verified in the container.
- Hosted S3 burst: 11 accepted / 19 × 429 / 0 × 5xx. [VERIFIED]
- Kubernetes 429/503: **not** tested.

### 14.5 Normal vs benchmark settings

| Setting | Normal (default) | M6 S2 and S4 |
|---|---|---|
| Capacity | 10 | 1,000 |
| Refill | 2 per second | 100 per second |
| Why | protect the platform from one client | measure the system, not the limiter (0 HTTP 429 in S2/S4) |

S3 restored the defaults (the workflow checked the API reported `True 10 2`) to test the limiter itself.

---

## Part 15 — How to run it again

Legend: **[Docker]** needs Docker Desktop running · **[Kind]** needs Kind + kubectl · **[RAM]** needs several GB of free memory · **[NET]** downloads from the internet · **[CRED]** needs credentials (`.env`, GitHub login).

Run every command from the project folder `E:\projects\ML_model_serving_platform` in **Windows PowerShell**. The commands call the virtual environment's Python directly, so the venv does not need to be activated.

### 15.1 Mode 1 — Local Python development

```powershell
# One-time setup [NET]
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Credentials [CRED]: create .env, then edit the three placeholder passwords (avoid $)
Copy-Item .env.example .env

# Fast unit tests (no Docker needed; live tests are skipped if services are down)
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pytest tests/test_rate_limiter.py -v   # one focused module
```

To run the platform itself you need Redis and RabbitMQ (Mode 2 below, infrastructure only) **[Docker]**, then, each in its own PowerShell window:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --no-proxy-headers     # API on 127.0.0.1:8000
.\.venv\Scripts\python.exe -m app.workers.worker_manager                  # registry on 50052
.\.venv\Scripts\python.exe -m app.workers.inference_server                # gRPC worker on 50051 [NET first time: weights]
.\.venv\Scripts\python.exe -m app.workers.scheduler                       # job consumer
.\.venv\Scripts\python.exe -m app.workers.maintenance                     # recovery sweep (optional)
```

Instead of `worker_manager` + `inference_server` + `scheduler` you may run `python -m app.workers.inference_worker` (local model), but **never both** against the same queue.

Try it:

```powershell
curl.exe -F "file=@C:/path/to/image.jpg;type=image/jpeg" http://127.0.0.1:8000/v1/jobs
$jobId = "paste-the-job_id-here"
curl.exe "http://127.0.0.1:8000/v1/jobs/$jobId"
curl.exe -F "file=@C:/path/to/image.jpg;type=image/jpeg" http://127.0.0.1:8000/v1/predict
# Swagger UI: http://127.0.0.1:8000/docs
```

(In PowerShell, a literal `<job_id>` placeholder fails because `<` is reserved; use a variable as above.)

### 15.2 Mode 2 — Docker Compose [Docker]

```powershell
docker compose up -d                                   # Redis + RabbitMQ only
docker compose ps                                      # both "(healthy)"

docker build --target core -t ml-serving-core:m4 .     # [NET]
docker build --target ml -t ml-serving-ml:m4 .         # [NET] [RAM] large download

docker compose --profile app up -d --wait              # [RAM] API, scheduler, worker, manager, maintenance
docker compose --profile app ps
docker compose logs -f scheduler

# Optional: second worker and Prometheus [RAM]
docker compose --profile app --profile multi-worker --profile monitoring up -d --no-recreate --no-build --pull never --scale scheduler=2
# Prometheus UI: http://127.0.0.1:9090   RabbitMQ UI: http://127.0.0.1:15672

# Stop the application, keep all data
docker compose stop api scheduler worker-manager inference-worker maintenance
```

The images must be **rebuilt after code changes**. On an 8 GB laptop, stop other heavy programs first and watch free memory.

### 15.3 Mode 3 — Kubernetes with Kind [Docker] [Kind] [RAM] [NET] [CRED]

Follow `k8s/README.md` step by step; the short version:

```powershell
kind create cluster --config k8s/kind-cluster.yaml                    # once; [NET] ~1.3 GB node image
kind load docker-image ml-serving-core:m4 --name ml-serving
kind load docker-image ml-serving-ml:m4 --name ml-serving
# Redis/RabbitMQ: tag and load with docker save --platform linux/amd64 + kind load image-archive (k8s/README.md step 1)

kubectl apply -f k8s/namespace.yaml
kubectl create secret generic ml-serving-secrets -n ml-serving --from-env-file=.env
kubectl kustomize k8s/                                                # offline validation
kubectl apply -k k8s/
kubectl get pods -n ml-serving
kubectl port-forward -n ml-serving svc/api 8000:8000                  # API at http://127.0.0.1:8000

# Autoscaling (after installing KEDA 2.21.2 core, k8s/README.md step 8.1) [NET]
kubectl apply -k k8s/autoscaling/                                     # paused at 1 worker
kubectl annotate scaledobject inference-worker -n ml-serving autoscaling.keda.sh/paused-replicas-                       # unpause
kubectl annotate scaledobject inference-worker -n ml-serving autoscaling.keda.sh/paused-replicas="1" --overwrite        # pause again
```

> **Warning:** `kubectl delete -k k8s/` deletes the namespace with its Secret and all volumes; `kind delete cluster --name ml-serving` deletes the whole cluster. Both erase data. To free memory, scale Deployments to 0 instead (`k8s/README.md` step 7).

### 15.4 Mode 4 — GitHub-hosted runs [CRED: GitHub login]

1. Open the repository on GitHub → **Actions**.
2. Choose the workflow (for example "Full test suite").
3. **Run workflow** on branch `main`, type the confirmation input (`RUN-FULL-TESTS`, `RUN-M3-DRILL`, `RUN-M5-AUTOSCALE` or `RUN-M6-BENCHMARK`).
4. Wait for the result, then download the evidence artifact from the run page.

Each workflow tests the commit pinned in its `TARGET_SHA`. To test newer code, change `TARGET_SHA` in a reviewed commit first. These runs use GitHub's included minutes (the repository is private), not the laptop.

---

## Part 16 — If files are deleted or you change computers

### 16.1 What Git keeps
All 132 tracked files: code, tests, Dockerfile, Compose file, manifests, workflows and documentation. The full history is on GitHub (`https://github.com/krinal1211/ML-Model-Service-platform`, private).

### 16.2 What Git does not keep (`.gitignore`)
`.env` (credentials), `.venv/` (the virtual environment), `__pycache__/`, `/data/` (uploaded job images), model files (`*.pt`, `*.pth`, `*.onnx`, `/models/`), the reference roadmap PDF, `.vscode/`, logs, local databases, keys (`*.pem`, `*.key`), `kubeconfig`, `*.bundle` and `.claude/`.

### 16.3 Rebuilding on a new computer

```powershell
git clone https://github.com/krinal1211/ML-Model-Service-platform.git ML_model_serving_platform   # [CRED]
cd ML_model_serving_platform
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env        # then set new passwords
.\.venv\Scripts\python.exe -m pytest -q
```

Then install Docker Desktop (and Kind v0.33.0 for Kubernetes) and follow Part 15.

### 16.4 What cloning cannot restore
- **Credentials:** `.env` must be recreated. A new RabbitMQ password only takes effect on a fresh RabbitMQ volume.
- **Data in Docker volumes:** Redis jobs, RabbitMQ queues and messages (including the DLQ), uploaded images, Prometheus history.
- **Docker images:** must be rebuilt (and Redis/RabbitMQ pulled).
- **Model weights:** downloaded again by torchvision or the image build.
- **The Kind cluster and its Secret:** must be recreated.
- **GitHub Actions artifacts:** stored on GitHub with a retention limit, not in Git.
- **The roadmap PDF:** keep your own copy; it is intentionally untracked.

---

## Part 17 — Limitations and future work

| Item | Status | Why it matters | Essential? | What is needed |
|---|---|---|---|---|
| API, WorkerManager and maintenance metrics | [NOT IMPLEMENTED] | No request rate or latency per endpoint | Optional for a demo, essential for production | `prometheus_client` metrics + `/metrics` endpoints |
| Dashboards and alerts | [NOT IMPLEMENTED] | Nobody is notified of failures | Production | Grafana dashboards, Prometheus alert rules |
| Scaling to 3 workers (PDF's 1 → 3) | [NOT IMPLEMENTED] (max is 2) | Roadmap target | Optional | Raise `maxReplicaCount` to 3 and rerun the hosted demo |
| Multi-worker scaling on the laptop | [PARTIAL] | Not enough RAM | No | More RAM |
| Scheduler autoscaling | [NOT IMPLEMENTED] | Fixed job concurrency | Optional | A second ScaledObject or HPA |
| Kubernetes failure tests | [NOT IMPLEMENTED] | Crash paths verified only in Compose | Optional | Kill pods during the hosted demo |
| Real broker/Redis restart drill | [NOT IMPLEMENTED] | Reconnect paths not proven in containers | Recommended | Restart containers in the drill |
| Recovery exhaustion | [NOT IMPLEMENTED] | Unprocessable jobs retried until TTL | Optional | Give up after N recoveries → DLQ |
| Orphaned-image cleanup | [NOT IMPLEMENTED] | Disk slowly fills after rare crashes | Optional | Periodic cleanup task |
| Live load balancing across schedulers | [PARTIAL] | Random tie-break only | Optional | Shared in-flight counters |
| Multi-host / high availability | [NOT IMPLEMENTED] | Single Redis, single RabbitMQ, local image folder | Production | Clustered brokers, object storage |
| Soak tests | [NOT IMPLEMENTED] | Memory leaks would go unnoticed | Recommended | Hours-long run with resource sampling |
| Production security | [NOT IMPLEMENTED] | Plaintext gRPC, no API authentication, Prometheus UI without login | Production | TLS, authentication, network policies |
| Frontend | [NOT IMPLEMENTED] | Only the API and Swagger UI exist | Optional | A small web page |
| Priority routing, TorchScript/quantization | [NOT IMPLEMENTED] | PDF ideas | Optional | — |
| `/health` checks dependencies | [NOT IMPLEMENTED] (liveness only) | Readiness cannot see Redis/RabbitMQ outages | Recommended | A readiness endpoint |

---

## Part 18 — Glossary

| Term | Meaning (simple English) |
|---|---|
| **API** | The HTTP interface clients call (FastAPI here). |
| **Inference** | Running a trained model on new input to get a prediction. |
| **Worker** | A process that does the heavy work; here the gRPC inference worker running MobileNetV2. |
| **Scheduler** | The process that takes jobs from the queue, picks a worker and stores the result. |
| **Broker** | A server that receives and delivers messages (RabbitMQ). |
| **Queue** | An ordered list of messages waiting to be processed. |
| **Prefetch** | How many unacknowledged messages a consumer may hold (1 here). |
| **Concurrency** | How many tasks run at the same time. |
| **ACK** | "Acknowledge": the consumer tells the broker a message is done and may be deleted. |
| **Retry** | Trying a failed job again, by the platform's own decision, after a delay. |
| **Redelivery** | The broker sending an unacknowledged message again because its consumer disappeared. |
| **DLQ** | Dead-letter queue: where messages go when they cannot be processed (`ml.jobs.dead`). |
| **Lease** | Time-limited ownership of a job (30 s), proven by a random token. |
| **Heartbeat** | A periodic "I am alive" signal: lease renewal every 10 s; worker heartbeats every 3 s. |
| **Idempotency** | Doing something twice has the same effect as once. Finished jobs are never processed again, and the result is stored once. |
| **Throughput** | Work completed per second (req/s or jobs/s). |
| **Latency** | Time for one request or job. |
| **p95** | 95 % of requests were at least this fast (p50 = median, p99 = 99 %). |
| **Batching** | Running several inputs through the model in one call. |
| **Container** | A running instance of an image, isolated from others. |
| **Image** | A packaged file system + start command used to create containers. |
| **Pod** | The smallest Kubernetes unit: one or more containers sharing an address. |
| **Deployment** | Kubernetes object that keeps N copies of a pod running. |
| **Node** | A machine (here one Docker container) in a Kubernetes cluster. |
| **Cluster** | A group of nodes managed by Kubernetes. |
| **HPA** | Horizontal Pod Autoscaler: changes the number of pods from a metric. |
| **KEDA** | Kubernetes Event-Driven Autoscaling: feeds metrics such as queue length to the HPA. |
| **Redis** | An in-memory key-value store; here the job store, worker registry and rate-limit store. |
| **RabbitMQ** | A message broker; here the job queue, delay queues and DLQ. |
| **Observability** | Seeing what a system does from outside: metrics, logs, traces. |
| **Fault tolerance** | Continuing to work correctly when parts fail. |
| **Autoscaling** | Automatically changing the number of workers with the load. |
| **CI/CD** | Continuous integration / delivery: automated build and test pipelines (GitHub Actions here; this project's runs are manual, not automatic). |

---

## Part 19 — Interview revision: simple English answers

**60-second introduction.**
"I built a small distributed ML serving platform. Clients upload an image to a FastAPI service and get MobileNetV2 predictions, either directly or as a background job. Jobs go through RabbitMQ to schedulers, which send them over gRPC to inference workers that batch requests dynamically. Redis stores job state, worker heartbeats and rate-limit buckets. I added retries, a dead-letter queue and leases for crash recovery, ran it in Docker Compose and Kubernetes, and used KEDA to scale workers from the queue length. I verified it with 1,433 automated tests and recorded GitHub Actions runs: a fault drill, an autoscaling demo and benchmarks."

**2-minute explanation.** Add to the above: the API normally accepts a valid job and returns HTTP 202 quickly; inference happens asynchronously; each scheduler holds one message (prefetch 1) and owns its job with a 30 s lease renewed every 10 s; temporary errors are retried after 5 s and 15 s, then the job fails into the DLQ; a crashed worker's call fails over to another worker, a crashed scheduler's job is reclaimed after its lease (measured 30.4 s); batch size 4 doubled worker throughput compared with no batching (100.4 vs 49.3 req/s); the system sustained 8 jobs/s in the hosted test, the highest rate tested.

**Architecture.** API → Redis + RabbitMQ → schedulers → gRPC workers; WorkerManager keeps a worker registry in Redis; maintenance republishes stuck jobs; Prometheus scrapes metrics; KEDA scales workers.

**Why Redis and RabbitMQ?** RabbitMQ distributes work and redelivers it if a consumer dies. Redis holds state that anyone can read quickly and change atomically with Lua scripts. A queue alone cannot answer "what is the status of job X?"; Redis alone does not give delivery guarantees.

**Why separate the API and workers?** So slow inference never blocks the API, workers scale independently, and a worker crash does not take the API down.

**What happens with 200 jobs?** They wait in the queue. With 3 schedulers, 3 are processed at a time and the worker batches them. KEDA sees about 197 ready messages and asks for 2 workers (the maximum). The default rate limit means one client needs about 95 s just to submit 200 jobs. I measured 8 jobs/s sustained; a larger drain rate is not measured.

**What if a worker crashes?** The scheduler gets gRPC UNAVAILABLE and fails over to another worker in the same attempt; new connections to the dead worker give up after 5 s. The drill killed a worker during 120 jobs: all 120 completed.

**What if a scheduler crashes?** RabbitMQ redelivers its message. The job's lease is still valid, so other schedulers wait (BUSY, 5 s delays) and claim it as attempt 2 after the lease expires. Measured: completed 30.4 s after the kill.

**Retry and DLQ?** Temporary errors: retry after 5 s, then 15 s, max 3 attempts, then FAILED and dead-lettered. Permanent errors (missing or broken image) fail at once. Malformed messages go straight to the DLQ.

**Dynamic batching?** The worker waits up to 10 ms to collect up to 4 requests and runs them in one forward pass. Measured with 16 concurrent clients: the model's inference time per image fell from 20.1 ms to 9.9 ms, and the end-to-end request latency (p50) fell from 321.6 ms to 153.6 ms. The first is model compute per image; the second is what a client waits, including queueing.

**Why Docker?** Reproducible images (a small core image and a model image), one command to start the stack, health checks and limits.

**Why Kubernetes and KEDA?** Kubernetes keeps the right number of pods running and replaces failed ones; KEDA scales workers on queue length, which reflects demand better than CPU.

**How did you test fault tolerance?** Live integration tests (worker dies during `Predict`, scheduler crash, dead-lettering), plus a GitHub Actions drill that kills real containers in the Compose stack and checks job outcomes, the DLQ and leftover files.

**What did M6 prove?** On one hosted runner: batch size 4 was best; the stack sustained 2, 4 and 8 jobs/s with no errors and server p95 around 41–43 ms; the limiter rejected a burst correctly (11 accepted, 19 HTTP 429). It did **not** measure maximum capacity.

**Limitations?** Max 2 workers tested (PDF: 3); single host; no API metrics, dashboards or alerts; no authentication or TLS; Kubernetes failure paths untested; not production-ready.

**Hardest problem solved?** Making crash recovery provably correct: leases with heartbeats and atomic Lua scripts so a job has exactly one stored result, plus a drill that had to be made deterministic (the first runs were inconclusive because of timing races), and finding a 20 s gRPC connection stall that I reduced to 5 s.

**Next improvements?** 1 → 3 scaling, API metrics and alerts, a broker-restart drill, Kubernetes failure tests, recovery exhaustion, authentication and TLS.
