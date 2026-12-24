# Running the platform in Docker (M4 containerization)

This guide covers the containerized stack: two images built from the root
`Dockerfile`, and seven services in `docker-compose.yml`. The design and failure
handling of each component are in [architecture.md](architecture.md); this page
covers only building, configuring, running and checking the containers.

Commands are written for PowerShell on Windows with Docker Desktop. They also work
unchanged in a WSL terminal opened in the project folder.

## 1. Architecture

| Service | Image | Command | Talks to | Image volume |
|---|---|---|---|---|
| `api` | `ml-serving-ml:c3` | `python -m uvicorn app.main:app --host 0.0.0.0 --port 8000` | Redis, RabbitMQ | `image-data` (writes) |
| `scheduler` | `ml-serving-core:c3` | `python -m app.workers.scheduler` | Redis, RabbitMQ, `inference-worker` (gRPC) | `image-data` (reads, deletes) |
| `worker-manager` | `ml-serving-core:c3` | `python -m app.workers.worker_manager` | Redis | – |
| `inference-worker` | `ml-serving-ml:c3` | `python -m app.workers.inference_server` | `worker-manager` (gRPC heartbeats) | – |
| `maintenance` | `ml-serving-core:c3` | `python -m app.workers.maintenance` | Redis, RabbitMQ | – |
| `redis` | `redis:7-alpine` | `redis-server --appendonly yes …` | – | – |
| `rabbitmq` | `rabbitmq:4-management` | image default | – | – |

- **API gateway (`api`):** accepts `POST /v1/jobs` and saves the image to `/data/images`.
  It then records the job as QUEUED in Redis and publishes it to RabbitMQ. It answers
  `GET /v1/jobs/{job_id}` from Redis, and also serves the synchronous `POST /v1/predict`,
  so it loads MobileNetV2 itself.
- **Scheduler (`scheduler`):** consumes jobs from RabbitMQ one at a time (`prefetch=1`).
  For each job it:
  1. reserves the least-loaded HEALTHY worker from the Redis registry;
  2. claims the job in Redis;
  3. reads the image and sends its bytes to that worker over gRPC;
  4. stores the result;
  5. deletes the image;
  6. ACKs the message.

  It loads no model and has no PyTorch installed.
- **Worker Manager (`worker-manager`):** a gRPC server that receives a heartbeat from
  each inference worker every 3 s and writes it to the Redis worker registry.
- **Inference worker (`inference-worker`):** loads MobileNetV2 and serves the gRPC
  `Predict` and `Health` calls, grouping concurrent requests with the dynamic batcher.
  It registers itself as `inference-worker:50051`. It receives image bytes in the call,
  so it needs neither the image volume nor Redis/RabbitMQ credentials.
- **Maintenance (`maintenance`):** a recovery sweep every 60 s. It republishes jobs that
  are stuck in QUEUED or PROCESSING. It passes image references only.
- **Redis:** job records, leases, results and the worker registry.
- **RabbitMQ:** job delivery, the 5 s and 15 s delay queues and the dead-letter queue.

```mermaid
flowchart LR
    client([HTTP client]) -- "127.0.0.1:8000" --> api

    subgraph net["Compose network ml-serving_default"]
        api["api<br/>(ml image)"]
        scheduler["scheduler<br/>(core image)"]
        manager["worker-manager<br/>(core image)"]
        worker["inference-worker<br/>(ml image)"]
        maintenance["maintenance<br/>(core image)"]
        redis[("redis")]
        rabbitmq[("rabbitmq")]
        images[["volume image-data<br/>/data/images"]]
    end

    api -- "job record" --> redis
    api -- "publish job" --> rabbitmq
    api -- "save image" --> images
    rabbitmq -- "deliver job" --> scheduler
    scheduler -- "read + delete image" --> images
    scheduler -- "claim, result, registry" --> redis
    scheduler -- "gRPC Predict :50051" --> worker
    worker -- "gRPC Heartbeat :50052" --> manager
    manager -- "worker registry" --> redis
    maintenance -- "scan jobs" --> redis
    maintenance -- "republish" --> rabbitmq
```

**Networking:**
- All services share the default Compose network and reach each other by service name
  (`redis`, `rabbitmq`, `worker-manager`, `inference-worker`), not by `127.0.0.1`.
- Only these ports are published on the host, all bound to `127.0.0.1`:
  - API: `8000`
  - Redis: `6379`
  - RabbitMQ: `5672` (AMQP) and `15672` (management UI)
- The gRPC ports `50051` and `50052` are only declared with `expose`, so they are
  reachable inside the Compose network and not from the host. They are plaintext gRPC
  with no authentication.

**Shared image storage:**
- `api` and `scheduler` mount the same named volume, `image-data`, at `/data/images`.
  The API writes `<job_id>.<ext>`; the scheduler reads it, sends the bytes to the
  worker, and deletes it once the result is stored.
- Because the volume is shared through Docker, both containers must run on the same
  Docker host.

## 2. Building the images

Build both targets from the project folder:

```powershell
docker build --target core -t ml-serving-core:c3 .
docker build --target ml   -t ml-serving-ml:c3   .
```

Compose uses these exact tags with `pull_policy: never`, so it never tries Docker Hub and
never builds them itself. **The application code is copied into the images**, with no
bind mounts, so rebuild both images after any change under `app/` or to the requirements
files.

| Image | Contents | Used by | Size (`docker image inspect`) |
|---|---|---|---:|
| `ml-serving-core:c3` | Python 3.11 slim, `requirements-core.txt`, `app/` | scheduler, worker-manager, maintenance | 295.8 MB |
| `ml-serving-ml:c3` | the same plus CPU-only PyTorch/torchvision, FastAPI/uvicorn, Pillow, the MobileNetV2 weights | api, inference-worker | 1,677.5 MB |

**Why there are two images:**
- Three services never run a model: the scheduler, the WorkerManager and maintenance.
  Since M4.5 their code is torch-free, so their image doesn't install `torch`,
  `torchvision`, Pillow, numpy or FastAPI at all. A smaller image is the only measured
  difference; no memory saving at runtime is claimed.
- The build's checks confirmed that none of those packages can be found and that the
  three services' modules import without them.

**How the `ml` image stays CPU-only and works offline.** The `ml-builder` stage:
1. installs `torch==2.14.1+cpu` and `torchvision==0.29.1+cpu` from the official CPU index
   only, `https://download.pytorch.org/whl/cpu`;
2. installs `requirements-ml.txt` from PyPI with a constraints file that pins those
   `+cpu` builds, so nothing can swap them for the CUDA wheels;
3. **fails the build** if any `nvidia-*`, `cuda-*` or `triton` package is installed, or if
   `torch.version.cuda` is not `None`;
4. downloads the MobileNetV2 weights into `/opt/torch-cache` (`TORCH_HOME`) and checks
   their full SHA-256 (`7ebf99e0…e86e8f`).

Because the weights are in the image, the API and the worker load them without network
access.

**Other image properties:**
- Both images run as the non-root user `app` (UID/GID 10001), in `WORKDIR /app`.
- Both set `IMAGE_STORAGE_DIR=/data/images`.
- Neither contains `.env`, `data/`, `tests/` or any credentials (see `.dockerignore`).
- Every service's command is in exec form, so Python receives SIGTERM directly and runs
  its own graceful shutdown.

The first build on the development laptop took 57.5 s (`core`) and 486.8 s (`ml`, of
which about 175 s was the torch download). Later builds reuse the BuildKit pip cache and
unchanged layers.

## 3. Configuration

Create the local `.env` from the template and replace the placeholder values:

```powershell
Copy-Item .env.example .env
```

- **Required:** `REDIS_PASSWORD`, `RABBITMQ_USER` and `RABBITMQ_PASSWORD`.
  - Compose refuses to start without them, for example:
    `required variable REDIS_PASSWORD is missing a value: Set REDIS_PASSWORD in .env`.
  - The RabbitMQ user is created only when the `rabbitmq-data` volume is first
    initialized, so changing these values later doesn't change the existing user.
- **Never commit `.env`.** Git ignores it, `.dockerignore` keeps it out of every image,
  and none of the images contain credentials.
- **Compose prints secrets:** `docker compose config` prints the interpolated values,
  passwords included. Use `docker compose --profile app config --quiet` to validate
  without printing them.
- **Containers don't read `.env` for application settings.** Compose passes only the
  variables listed under each service's `environment:` in `docker-compose.yml`. The three
  credentials are the only ones taken from `.env`. The optional settings commented in
  `.env.example` (batch size, leases, recovery intervals and so on) apply to processes
  started from the local `.venv`, not to containers; inside a container the code
  defaults apply. To change a setting for a container, add it to that service's
  `environment:` in `docker-compose.yml` or in an override file.

The settings that `docker-compose.yml` sets explicitly:

| Variable | Set on | Value | Why |
|---|---|---|---|
| `REDIS_HOST` / `REDIS_PORT` | api, scheduler, worker-manager, maintenance | `redis` / `6379` | Compose service name |
| `RABBITMQ_HOST` / `RABBITMQ_PORT` | api, scheduler, maintenance | `rabbitmq` / `5672` | Compose service name |
| `REDIS_PASSWORD`, `RABBITMQ_USER`, `RABBITMQ_PASSWORD` | as above | from `.env` | credentials |
| `IMAGE_STORAGE_DIR` | api, scheduler | `/data/images` | the shared volume |
| `TORCH_NUM_THREADS` | api / inference-worker | `1` / `2` | matches each container's CPU limit |
| `WORKER_MANAGER_HOST` / `WORKER_MANAGER_PORT` | worker-manager | `0.0.0.0` / `50052` | bind address inside the network |
| `WORKER_GRPC_HOST` / `WORKER_GRPC_PORT` | inference-worker | `0.0.0.0` / `50051` | bind address inside the network |
| `WORKER_ADVERTISE_HOST` | inference-worker | `inference-worker` | the address registered for the scheduler; `0.0.0.0` would be refused |
| `WORKER_MANAGER_HOST` / `WORKER_MANAGER_PORT` | inference-worker | `worker-manager` / `50052` | where heartbeats go |

Everything else uses the code defaults:
- Redis DB 0 and RabbitMQ vhost `/`;
- 30 s leases, 3 attempts, and 5 s / 15 s retry delays;
- a 35 s scheduler shutdown grace;
- a 60 s recovery sweep.

## 4. Running the system

There are two ways to run the platform. **Use one or the other against the same queue,
not both.** The containerized scheduler and a local `inference_worker` or scheduler
would consume the same jobs, and both APIs want `127.0.0.1:8000`.

**1. Redis and RabbitMQ only** (for running the API and workers from the local `.venv`,
as described in the README):

```powershell
docker compose up -d
```

The application services are in the Compose profile `app`, so a plain `up` never
starts them.

**2. The complete application:**

```powershell
docker compose --profile app up -d --wait
```

> **Check first that Redis and RabbitMQ will not be recreated.** Compose recreates a
> container whose configuration differs from the one it was created with. This includes
> a bind-mount path that differs between shells: `./rabbitmq.conf` resolves to
> `/mnt/e/…` in WSL but to `E:\…` in PowerShell.
>
> On the development laptop the RabbitMQ container had been created from WSL. A dry-run
> from PowerShell showed `ml-serving-rabbitmq Recreate`, which means its broker would
> restart. The data volume would be kept, but it is still a restart.
>
> Look before starting:
>
> ```powershell
> docker compose --profile app --dry-run up -d --wait
> ```
>
> If it shows `Recreate` for `redis` or `rabbitmq` and you don't want that, start with
> `--no-recreate` (as C5 did), or run Compose from the shell that created them:
>
> ```powershell
> docker compose --profile app up -d --wait --no-recreate
> ```
>
> `--no-recreate` also keeps any *existing* application containers as they are. After
> rebuilding an image or changing `docker-compose.yml`, recreate just those services, for
> example `docker compose --profile app up -d --force-recreate --no-deps scheduler`.

- `--wait` returns once every service with a health check is healthy and the others are
  running.
- Start-up order comes from `depends_on`:
  - `api`, `scheduler` and `maintenance` wait for healthy Redis and RabbitMQ;
  - `worker-manager` waits for healthy Redis;
  - `inference-worker` waits for a healthy `worker-manager`.
- The scheduler does not wait for the worker. If no worker is registered yet, it delays
  jobs by 5 s without claiming them.
- In C5 the whole stack was ready in 64 s.

**3. Status and health:**

```powershell
docker compose --profile app ps
docker inspect --format "{{.State.Health.Status}}" ml-serving-api-1
docker inspect --format "{{json .State.Health}}" ml-serving-inference-worker-1
```

Container names follow the pattern `ml-serving-<service>-1`; only `ml-serving-redis` and
`ml-serving-rabbitmq` have fixed names.

| Service | Health check |
|---|---|
| `api` | HTTP `GET /health` returns a 2xx status |
| `worker-manager` | the gRPC port completes a connection handshake (it has no Health RPC) |
| `inference-worker` | `Inference.Health` returns `SERVING`, which happens only after the model is loaded |
| `redis` | `redis-cli ping` (authenticated) |
| `rabbitmq` | `rabbitmq-diagnostics check_port_connectivity` |
| `scheduler`, `maintenance` | none: they listen on no port; `restart: unless-stopped` restarts them if they exit |

**4. Logs:**

```powershell
docker compose --profile app logs -f scheduler
docker compose --profile app logs --since 10m inference-worker
docker compose --profile app logs api worker-manager maintenance
```

What a healthy start-up logs:
- worker-manager: `Worker manager serving on 0.0.0.0:50052`
- inference-worker: `Model loaded`, then `Sending heartbeats as … (address inference-worker:50051 …)`
- scheduler: `Worker consuming from 'ml.jobs.image_classification' (prefetch=1)`
- maintenance: `Recovery sweep: scanned …`

**5. Using the API** at <http://127.0.0.1:8000> (Swagger UI at <http://127.0.0.1:8000/docs>):

```powershell
curl.exe http://127.0.0.1:8000/health
curl.exe -F "file=@C:/path/to/image.jpg;type=image/jpeg" http://127.0.0.1:8000/v1/jobs
curl.exe http://127.0.0.1:8000/v1/jobs/<job_id>
```

`POST /v1/jobs` answers `202` with `job_id`, `status` and `status_url`. Poll `status_url`
until `status` is `COMPLETED`, at which point the response holds five `predictions`.

**6. Stopping only the application services** (Redis and RabbitMQ keep running):

```powershell
docker compose --profile app stop api scheduler worker-manager inference-worker maintenance
docker compose --profile app down api scheduler worker-manager inference-worker maintenance
```

- `stop` keeps the containers, so `start` resumes them; `down` with the service names
  removes them.
- Each service receives SIGTERM and shuts down gracefully within its
  `stop_grace_period`:

| Service | Grace | Why |
|---|---|---|
| `scheduler` | 45 s | its 35 s drain, the 5 s cleanup window and closing the connection |
| `inference-worker` | 20 s | — |
| `api` | 15 s | — |
| `worker-manager`, `maintenance` | 10 s | — |

**7. Stopping the complete stack:**

```powershell
docker compose --profile app down
```

**`docker compose down` and `docker compose --profile app down` are different:**

| Command | Removes | Keeps |
|---|---|---|
| `docker compose --profile app down` | all seven containers (the five application services **and** Redis and RabbitMQ) and the network | all named volumes |
| `docker compose down` (no profile) | **only** the `redis` and `rabbitmq` containers | the five application containers keep running, without Redis or RabbitMQ, and the network stays because they still use it |
| `docker compose --profile app down <the five services>` | only the five application containers | Redis, RabbitMQ and the network |

These results come from `--dry-run` runs of each command (C5). The third command was also
run for real during the C5 cleanup. Always pass `--profile app` when the application
services are running.

## 5. Storage and data

| Volume (Docker name) | Mounted in | Holds |
|---|---|---|
| `ml-serving_redis-data` | redis `/data` | Redis append-only file: job records, results, leases, worker registry |
| `ml-serving_rabbitmq-data` | rabbitmq `/var/lib/rabbitmq` | queues, persistent messages (including the dead-letter queue), users, vhosts |
| `ml-serving_image-data` | api and scheduler `/data/images` | uploaded images waiting to be processed |

- **The image folder and its owner:**
  - When the empty `image-data` volume is first mounted, Docker copies the image's
    `/data/images` into it, owned by the non-root user `app` (10001), so both containers
    can write to it.
  - Normally the folder is empty between jobs: in C5 it was empty after both jobs. An
    image can be left behind after some crash sequences; no cleanup task exists yet.
- **What survives `down`:**
  - `down` (with or without the profile) keeps all three volumes, so job records, queued
    messages and the RabbitMQ users survive.
  - **`docker compose down -v` deletes the volumes**: every job record and result, every
    queued and dead-lettered message, and the RabbitMQ user. RabbitMQ then recreates
    that user from `.env` on its next start.
  - Use `-v` only when you really want an empty system; there is no undo. To remove one
    test volume, name it instead: `docker volume rm <name>`.

## 6. Resource allocation

The Docker Desktop VM on the development laptop has about 3.76 GiB (3,850 MiB) of memory
and 8 CPUs. The limits are caps enforced by Docker, not reservations:

| Service | Memory limit | CPU limit | Observed peak (C5) | Observed idle |
|---|---:|---:|---:|---:|
| api | 768 MiB | 1.0 | 450 MiB | 358–367 MiB |
| inference-worker | 1 GiB | 2.0 | 430 MiB | 370–376 MiB |
| scheduler | 256 MiB | 0.5 | 73 MiB | 40–50 MiB |
| worker-manager | 128 MiB | 0.25 | 75 MiB | 52–57 MiB |
| maintenance | 128 MiB | 0.25 | 40 MiB | 34 MiB |
| redis | 256 MiB | 0.5 | 49 MiB | 17–18 MiB |
| rabbitmq | 512 MiB | 1.0 | 309 MiB | 132–133 MiB |
| **Total** | **3,072 MiB** | **5.5** | | |

- **What the observed values are:**
  - Idle figures come from `docker stats`; peaks from each container's cgroup
    `memory.peak`.
  - They come from a **single-image test** (two jobs of one 320×240 JPEG, plus one
    `/v1/predict` call per job), recorded on 2026-12-24. **They are observations, not
    guaranteed maximums.**
  - The peaks include model loading and page cache. Full batches of concurrent images
    were not measured.
  - During the test, no container restarted, none was OOM-killed, and every
    `memory.events` counter stayed at 0.
- **CPU:**
  - Idle CPU was 0.1–0.7% per container.
  - Brief readings of 15–51% coincided with health-check probes, each of which starts a
    short Python process.
- **Thread counts:** `TORCH_NUM_THREADS` is set to each container's CPU limit (1 for the
  API, 2 for the worker), so PyTorch doesn't oversubscribe its CPUs. The cost is that the
  API's `/v1/predict` runs on one thread.
- **Adding workers:** add another named service with its own `WORKER_ADVERTISE_HOST`. Do
  not use `--scale inference-worker=2`: every replica would advertise the same address.
  The one worker measured peaked at 430 MiB; a second one was not measured.

## 7. Testing and verification (C5)

**Date and environment:** C5 ran on 2026-12-24 on the development laptop (Docker Desktop
29.10.2, Compose 5.8.1), with both images built from the current `Dockerfile`.

**Isolation:**
- A Compose override file (kept outside the repository) pointed the API, scheduler,
  maintenance and WorkerManager at **Redis DB 15** and a **dedicated RabbitMQ vhost and
  user**, and gave them a separate image volume.
- The running Redis and RabbitMQ containers were reused (`up --no-recreate`), not
  recreated.
- The development data (Redis DB 0, vhost `/` and its dead-letter queue message) was
  checked before and after and was unchanged.

The isolation pattern, for repeating the test:

```yaml
# override.yml (do not commit credentials)
services:
  api:
    environment: { REDIS_DB: "15", RABBITMQ_VHOST: "<test vhost>", RABBITMQ_USER: "<test user>", RABBITMQ_PASSWORD: "${TEST_RABBITMQ_PASSWORD:?}" }
    volumes: [ "test-image-data:/data/images" ]
  scheduler:
    environment: { REDIS_DB: "15", RABBITMQ_VHOST: "<test vhost>", RABBITMQ_USER: "<test user>", RABBITMQ_PASSWORD: "${TEST_RABBITMQ_PASSWORD:?}" }
    volumes: [ "test-image-data:/data/images" ]
  maintenance:
    environment: { REDIS_DB: "15", RABBITMQ_VHOST: "<test vhost>", RABBITMQ_USER: "<test user>", RABBITMQ_PASSWORD: "${TEST_RABBITMQ_PASSWORD:?}" }
  worker-manager:
    environment: { REDIS_DB: "15" }
volumes:
  test-image-data:
```

```powershell
docker compose -f docker-compose.yml -f override.yml --env-file .env --env-file test.env --profile app up -d --no-recreate --wait
```

**Verified results:**

| Check | Result |
|---|---|
| API health | `GET /health` → HTTP 200 `{"status":"ok"}`; container `healthy` |
| Worker Manager health | `healthy`; logged `Worker manager serving on 0.0.0.0:50052` |
| Inference worker health | `Inference.Health` → `SERVING`, both inside the container and dialled as `inference-worker:50051` from the scheduler container; model loaded in 0.9 s |
| gRPC ports from the host | `127.0.0.1:50051` and `:50052` not reachable; `:8000` reachable |
| Asynchronous submission | `POST /v1/jobs` → HTTP 202 with `job_id`, `status: QUEUED` and `status_url` |
| Scheduler processing | `attempt 1/3 started.`, then `completed.`; the worker logged `Running batch of 1 image(s).` |
| Status sequence | QUEUED → PROCESSING → COMPLETED (single cold job; not a latency measurement) |
| MobileNetV2 inference | umbrella 0.1215, electric fan 0.0835, parachute 0.0589, lampshade 0.0429, solar dish 0.0335. The same labels as `POST /v1/predict` on the same bytes, with scores equal to about seven decimals |
| Result persistence | Redis DB 15 hash `job:<id>`: `status COMPLETED`, `attempts 1`, five results, TTL about 1 h; DB 0 untouched |
| ACK after persistence | RabbitMQ counted publish 1, deliver 1, ack 1, redeliver 0, unacked 0. The scheduler logs `completed.` only after Redis has stored the result, and ACKs after that. The exact moment of the ACK was not observed from outside; the ordering itself is covered by the in-process ACK-spy test (M4.5e e4) |
| Image cleanup | the shared image volume was empty after the job |
| Graceful scheduler stop (idle) | `docker compose stop scheduler` took 2.1 s. Logged the drain and `Scheduler stopped.`; exit code 0; queue consumers 1 → 0 |
| Graceful stop of all five services | 17.2 s, every container exit code 0, each logging its own shutdown sequence |
| RabbitMQ connection loss | the broker closed every connection of the test vhost (`rabbitmqctl close_all_connections -p <test vhost>`). The scheduler logged `reconnecting in 5 s` and consumed again about 5 s later. The API reconnected on its next publish: a second job got 202 and completed on attempt 1 (publish 2, ack 2, redeliver 0) |

**Not verified:**
- **A real RabbitMQ container restart.** It would have restarted the development broker,
  so the forced connection loss above was used instead.
- **Maintenance publish-after-reconnect.** Maintenance had nothing to republish during
  the test, so its publish path after a broker disconnect was not exercised. It kept
  sweeping normally.
- **Load:** concurrent jobs, full batches and memory under load.
- **An active-job stop of the containerized scheduler** (it was verified for the
  separate-process run in M4.5e).

**Observations not investigated:** after logging `Inference worker stopped`, the
inference-worker container took about 8.8 s more to exit, and the WorkerManager about
5.1 s. Both stayed within their grace periods.

## 8. Troubleshooting

**`docker` is not recognized in PowerShell.**
- A terminal opened before Docker Desktop was installed doesn't have the updated `PATH`.
  Open a new terminal, or add the CLI folder for the current session:
  ```powershell
  $env:Path = "$env:LOCALAPPDATA\Programs\DockerDesktop\resources\bin;" + $env:Path
  ```
- The folder depends on how Docker Desktop was installed. A per-user install uses the
  path above; a machine-wide install uses `C:\Program Files\Docker\Docker\resources\bin`.

**Docker Engine not running.**
- `docker version` shows only the client section, or reports that it cannot connect to
  the Docker daemon. Start Docker Desktop, wait until it reports that the engine is
  running, then check with `docker info`.

**Image not found.**
- The application services use `pull_policy: never`, so if `ml-serving-core:c3` or
  `ml-serving-ml:c3` is missing, Compose reports that the image is missing instead of
  downloading anything. Build both images (section 2) and check with
  `docker image ls ml-serving-*`.

**`required variable … is missing a value`.**
- `.env` is missing, or one of `REDIS_PASSWORD`, `RABBITMQ_USER` or `RABBITMQ_PASSWORD`
  is empty. Create it from `.env.example` (section 3).

**Port 8000 already in use.**
- Usually a local `python -m uvicorn app.main:app` is still running. Find and stop it, or
  stop the containerized API before starting the local one:
  ```powershell
  Get-NetTCPConnection -State Listen -LocalPort 8000 | Select-Object LocalAddress, OwningProcess
  ```

**A container stays `starting` or becomes `unhealthy`.**
- Inspect its health history and logs:
  ```powershell
  docker inspect --format "{{json .State.Health}}" ml-serving-inference-worker-1
  docker compose --profile app logs inference-worker
  ```
- The API and worker load the model during their start periods (60 s and 90 s).
- If `inference-worker` never starts, check that `worker-manager` is healthy, because
  the worker waits for it.
- If the scheduler logs no worker activity, check that the worker's heartbeats reach
  the manager: its log shows `Sending heartbeats as …`.

**Memory exhaustion.**
- Check current use, restarts and OOM kills:
  ```powershell
  docker stats --no-stream
  docker inspect --format "{{.RestartCount}} {{.State.OOMKilled}}" ml-serving-inference-worker-1
  docker exec ml-serving-inference-worker-1 cat /sys/fs/cgroup/memory.events
  ```
- A rising `oom_kill` count or `OOMKilled=true` means the container hit its limit.
- Options:
  - stop services you don't need, for example `maintenance` for a short test;
  - don't run local `.venv` processes alongside the stack;
  - raise Docker Desktop's memory allowance;
  - raise that service's limit in `docker-compose.yml`.
- Don't keep restarting a container that is OOM-killed; find out what grew first.

**Redis or RabbitMQ connectivity.**
- Inside containers the hosts must be `redis` and `rabbitmq`, not `127.0.0.1`. The tracked
  `docker-compose.yml` already sets them.
- `POST /v1/jobs` returning 503 means the API cannot reach Redis or RabbitMQ.
- The scheduler logs `RabbitMQ consumer stopped; reconnecting in 5 s` and retries on its
  own.
- Authentication errors after changing `RABBITMQ_USER` or `RABBITMQ_PASSWORD` in `.env`
  mean the existing `rabbitmq-data` volume still holds the old user (see section 3).
- Check both services:
  ```powershell
  docker compose ps
  docker exec ml-serving-redis redis-cli ping
  docker exec ml-serving-rabbitmq rabbitmq-diagnostics -q check_port_connectivity
  ```
  `redis-cli` authenticates through the container's `REDISCLI_AUTH` variable, so the
  password never appears on the command line.

## 9. Limitations of the containerized stack

- **Single Docker host:** the image volume is shared through Docker, so the API and the
  scheduler must run on the same host.
- **One inference worker by default:** more workers need separately named services, not
  `--scale`. There is no autoscaling.
- **Plaintext internal gRPC:** no TLS or authentication. It is safe only because the
  ports aren't published outside the Compose network.
- **Local images only:** there is no registry, Kubernetes, production deployment or
  monitoring (for example Prometheus). Images are tagged `:c3` locally and must be
  rebuilt after code changes.
- **API health is liveness only:** `/health` doesn't check Redis or RabbitMQ.
- **The broker-restart path is unverified:** see section 7.
- **The general platform limitations still apply:** see the README's "Known
  limitations".
