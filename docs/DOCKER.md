# Running the platform in Docker (M4 containerization)

This guide covers the containerized stack: two images built from the root
`Dockerfile`, and the services in `docker-compose.yml`. Starting the application profile
`app` runs seven services: its five application services plus Redis and RabbitMQ. The
optional profiles `multi-worker` and `monitoring` add a second
gRPC inference worker and Prometheus, so nine services in all, and the scheduler can
run as two replicas. The design and failure handling of each component are in
[architecture.md](architecture.md). This page covers building, configuring, running,
monitoring and checking the containers.

Commands are written for PowerShell on Windows with Docker Desktop. They also work
unchanged in a WSL terminal opened in the project folder.

## 1. Architecture

| Service | Profile | Image | Command | Talks to | Image volume |
|---|---|---|---|---|---|
| `api` | `app` | `ml-serving-ml:m4` | `python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --no-proxy-headers` | Redis, RabbitMQ | `image-data` (writes) |
| `scheduler` | `app` | `ml-serving-core:m4` | `python -m app.workers.scheduler` | Redis, RabbitMQ, the inference workers (gRPC) | `image-data` (reads, deletes) |
| `worker-manager` | `app` | `ml-serving-core:m4` | `python -m app.workers.worker_manager` | Redis | – |
| `inference-worker` | `app` | `ml-serving-ml:m4` | `python -m app.workers.inference_server` | `worker-manager` (gRPC heartbeats) | – |
| `inference-worker-2` | `multi-worker` | `ml-serving-ml:m4` | `python -m app.workers.inference_server` | `worker-manager` (gRPC heartbeats) | – |
| `maintenance` | `app` | `ml-serving-core:m4` | `python -m app.workers.maintenance` | Redis, RabbitMQ | – |
| `prometheus` | `monitoring` | `prom/prometheus:v3.13.7` (pinned by digest) | `--config.file=/etc/prometheus/prometheus.yml …` | scrapes workers, schedulers, RabbitMQ | – |
| `redis` | (always) | `redis:7-alpine` | `redis-server --appendonly yes …` | – | – |
| `rabbitmq` | (always) | `rabbitmq:4-management` | image default | – | – |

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
- **Second inference worker (`inference-worker-2`, profile `multi-worker`):** the same
  service definition, with one difference: it advertises its own hostname
  (`WORKER_ADVERTISE_HOST=inference-worker-2`), so it registers as
  `inference-worker-2:50051` under its own worker ID. It loads its own copy of the model.
  Section 9 shows how jobs were actually distributed between the two workers: not
  evenly.
- **Prometheus (`prometheus`, profile `monitoring`):** scrapes the metrics endpoints of
  both workers, every scheduler replica and RabbitMQ every 5 s. Its UI is on
  <http://127.0.0.1:9090>; see section 7.
- **Maintenance (`maintenance`):** a recovery sweep every 60 s. It republishes jobs that
  are stuck in QUEUED or PROCESSING. It passes image references only.
- **Redis:** job records, leases, results and the worker registry.
- **RabbitMQ:** job delivery, the 5 s and 15 s delay queues and the dead-letter queue.

```mermaid
flowchart LR
    client([HTTP client]) -- "127.0.0.1:8000" --> api

    browser([browser]) -- "127.0.0.1:9090" --> prometheus

    subgraph net["Compose network ml-serving_default"]
        api["api<br/>(ml image)"]
        scheduler["scheduler × 1 or 2<br/>(core image)"]
        manager["worker-manager<br/>(core image)"]
        worker["inference-worker<br/>(ml image)"]
        worker2["inference-worker-2<br/>(ml image, multi-worker)"]
        maintenance["maintenance<br/>(core image)"]
        prometheus["prometheus<br/>(monitoring)"]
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
    scheduler -. "gRPC Predict :50051" .-> worker2
    worker -- "gRPC Heartbeat :50052" --> manager
    worker2 -- "gRPC Heartbeat :50052" --> manager
    manager -- "worker registry" --> redis
    maintenance -- "scan jobs" --> redis
    maintenance -- "republish" --> rabbitmq
    prometheus -. "scrape :9100" .-> worker
    prometheus -. "scrape :9100" .-> worker2
    prometheus -. "scrape :9101 (DNS)" .-> scheduler
    prometheus -. "scrape :15692" .-> rabbitmq
```

**Networking:**
- All services share the default Compose network and reach each other by service name
  (`redis`, `rabbitmq`, `worker-manager`, `inference-worker`), not by `127.0.0.1`.
- Only these ports are published on the host, all bound to `127.0.0.1`:
  - API: `8000`
  - Redis: `6379`
  - RabbitMQ: `5672` (AMQP) and `15672` (management UI)
  - Prometheus UI and API: `9090` (profile `monitoring`)
- The gRPC ports `50051` and `50052` are only declared with `expose`, so they are
  reachable inside the Compose network and not from the host. They are plaintext gRPC
  with no authentication.
- The metrics ports are internal too: `9100` on each inference worker, `9101` on each
  scheduler replica and RabbitMQ's `15692`. They are plain HTTP with no authentication
  and are not published, so only Prometheus (inside the network) reads them.

**Shared image storage:**
- `api` and `scheduler` mount the same named volume, `image-data`, at `/data/images`.
  The API writes `<job_id>.<ext>`; the scheduler reads it, sends the bytes to the
  worker, and deletes it once the result is stored.
- Because the volume is shared through Docker, both containers must run on the same
  Docker host.

## 2. Building the images

Build both targets from the project folder:

```powershell
docker build --target core -t ml-serving-core:m4 .
docker build --target ml   -t ml-serving-ml:m4   .
```

Compose uses these exact tags with `pull_policy: never`, so it never tries Docker Hub and
never builds them itself. **The application code is copied into the images**, with no
bind mounts, so rebuild both images after any change under `app/` or to the requirements
files.

| Image | Contents | Used by | Size (`docker image inspect`) |
|---|---|---|---:|
| `ml-serving-core:m4` | Python 3.11 slim, `requirements-core.txt` (including `prometheus-client`), `app/` | scheduler, worker-manager, maintenance | 296.8 MB |
| `ml-serving-ml:m4` | the same plus CPU-only PyTorch/torchvision, FastAPI/uvicorn, Pillow, the MobileNetV2 weights | api, inference-worker, inference-worker-2 | 1,678.4 MB |

**Image tags (history):** the C3–C5 containerization steps used the tags `:c3`. They
were built before the monitoring code existed, so they have no metrics endpoints. The
`:m4` images were built for monitoring (P6B, 2026-12-24) and are the only tags
`docker-compose.yml` refers to now. The old `:c3` images were kept locally, but Compose
no longer uses them; running them would need a Compose override.

P6B checked both `:m4` images before they were used:
- Python 3.11.18 and `prometheus-client` 0.27.0 in both, and `pip check` is clean.
- The `core` image has no torch, and its services import without it.
- The `ml` image has torch `2.14.1+cpu`, and `torch.cuda.is_available()` is `False`.
- The weights' SHA-256 matches.
- The `app/` files in both images are identical to the working tree.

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
unchanged layers. For example, the `:m4` rebuild took 77 s (`core`) and 426 s (`ml`):
the torch layer came from the cache, and only `prometheus-client` and the model weights
were downloaded again.
Rebuilding both images used about 3 GB of disk on C: (Docker disk image plus build
cache), so check free space first.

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
| `TORCH_NUM_THREADS` | api / both inference workers | `1` / `2` | matches each container's CPU limit |
| `WORKER_MANAGER_HOST` / `WORKER_MANAGER_PORT` | worker-manager | `0.0.0.0` / `50052` | bind address inside the network |
| `WORKER_GRPC_HOST` / `WORKER_GRPC_PORT` | both inference workers | `0.0.0.0` / `50051` | bind address inside the network |
| `WORKER_ADVERTISE_HOST` | inference-worker / inference-worker-2 | `inference-worker` / `inference-worker-2` | the address registered for the scheduler; each worker needs its own, and `0.0.0.0` would be refused |
| `WORKER_MANAGER_HOST` / `WORKER_MANAGER_PORT` | both inference workers | `worker-manager` / `50052` | where heartbeats go |
| `METRICS_HOST` / `METRICS_PORT` | both inference workers | `0.0.0.0` / `9100` | the worker's Prometheus endpoint, inside the network only |
| `METRICS_HOST` / `SCHEDULER_METRICS_PORT` | scheduler | `0.0.0.0` / `9101` | the scheduler's Prometheus endpoint, inside the network only |

The two inference workers share one YAML anchor (`x-inference-worker-env`), so they
differ only in `WORKER_ADVERTISE_HOST` and their profile.

**Metrics settings outside containers:** `METRICS_PORT` and `SCHEDULER_METRICS_PORT`
default to `0`, which means no metrics server, and `METRICS_HOST` defaults to
`127.0.0.1`. So a process started from the local `.venv` serves no metrics unless a port
is set for it. The scheduler has its own port setting because local processes share one
`.env`: a worker and a scheduler on the same machine can't both use one port. The
API, WorkerManager, maintenance and the local `inference_worker` have no metrics
endpoint (see section 7.3).

Everything else uses the code defaults:
- Redis DB 0 and RabbitMQ vhost `/`;
- 30 s leases, 3 attempts, and 5 s / 15 s retry delays;
- a 35 s scheduler shutdown grace;
- a 60 s recovery sweep;
- the API rate limit (M3R): on, 10 tokens, refilled at 2 per second.

**API rate limit in containers (M3R):** the `api` command passes `--no-proxy-headers`, so
the limiter uses the direct connection's peer address and ignores `X-Forwarded-For`.
Requests from the host reach the container through Docker's port mapping, so they
normally all appear with the same peer address and share one bucket: a burst of more
than 10 submissions gets HTTP 429 for the rest until tokens refill. Pace burst tests
(at most 2 per second after the first 10) or add `RATE_LIMIT_ENABLED: "false"` to the
`api` service's `environment:` for such a test. The limiter fails closed: without Redis,
`POST /v1/jobs` and `POST /v1/predict` answer 503. The `ml-serving-ml:m4` image built
before M3R does not contain the limiter. The local `ml` image was rebuilt with it on
2026-12-27 (`sha256:320b7e3ada3d…`). In a manual check of the `api` container on DB 15
it answered 429 once the bucket was empty and 503 while Redis was paused, then recovered
(see the README's "Container check (2026-12-27)"). Containers created from the earlier
image do not rate-limit until they are recreated.

## 4. Running the system

There are two ways to run the platform. **Use one or the other against the same queue,
not both.** The containerized scheduler and a local `inference_worker` or scheduler
would consume the same jobs, and both APIs want `127.0.0.1:8000`.

**Compose profiles.** Redis and RabbitMQ have no profile and always start. Everything
else starts only when its profile is named:

| Profile | Adds | Notes |
|---|---|---|
| (none) | – | only `redis` and `rabbitmq` |
| `app` | `api`, `scheduler`, `worker-manager`, `inference-worker`, `maintenance` | the complete application with one worker |
| `multi-worker` | `inference-worker-2` | **only together with `app`**. On its own Compose refuses: `service "inference-worker-2" depends on undefined service "worker-manager"` |
| `monitoring` | `prometheus` | Prometheus has no `depends_on`, so the profile is valid on its own: `docker compose --profile monitoring config --quiet` exits 0 and lists `prometheus`, `rabbitmq` and `redis` (checked read-only in P7C). The stack itself was started with it only together with `app` and `multi-worker` (P6) |

**Scheduler replicas.** `--scale scheduler=2` starts two scheduler containers,
`ml-serving-scheduler-1` and `ml-serving-scheduler-2`.
- This works because the scheduler has no fixed container name and publishes no port.
- Both consume the same queue. RabbitMQ shares the deliveries between them, and
  Prometheus finds both through DNS (section 7).
- `docker-compose.yml` itself declares one replica. Compose brings the count back to the
  value of each `up`, so repeat `--scale scheduler=2` on every later `up`.
- Do not use `--scale` for the inference worker. Every replica would advertise the same
  address, so the second worker is a separate service (`inference-worker-2`).

**1. Redis and RabbitMQ only** (for running the API and workers from the local `.venv`,
as described in the README):

```powershell
docker compose up -d
```

The application services are in the Compose profile `app`, so a plain `up` never
starts them.

**2. The application with one worker (C5):**

```powershell
docker compose --profile app up -d --wait
```

**3. The monitored stack with two workers and two schedulers (P6, all nine services):**

```powershell
docker compose --profile app --profile multi-worker --profile monitoring up -d --no-recreate --no-build --pull never --scale scheduler=2
```

This is the command P6C ran. It exited 0 after 55.8 s, and every service with a health
check was healthy about 29 s later.
- `--no-recreate` keeps existing containers, in particular the Redis and RabbitMQ
  containers that may have been created from WSL; see the note below.
- `--no-build` and `--pull never` make sure only the images already built and pulled
  are used. Nothing is built or downloaded.
- P6C ran the same command with `--dry-run` first. Redis and RabbitMQ were listed as
  `Running`, not `Recreate`, and only the new containers and the `prometheus-data` and
  `image-data` volumes were to be created.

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
> `--no-recreate` (as C5 and P6C did), or run Compose from the shell that created them:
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
  - `inference-worker` and `inference-worker-2` wait for a healthy `worker-manager`;
  - `prometheus` waits for nothing. A target that isn't up yet is simply reported down
    until it is.
- The scheduler does not wait for the worker. If no worker is registered yet, it delays
  jobs by 5 s without claiming them.
- In C5 the whole stack was ready in 64 s.
- **Two workers starting together (P6C):** each worker's first three heartbeats timed
  out (`DEADLINE_EXCEEDED`, 2 s deadline) while both were loading the model at the same
  time. Both logged `Worker manager reachable again after 3 failed heartbeat(s)` within
  about 10 s and then stayed healthy. No heartbeat warnings appeared during the job tests
  afterwards.

**3. Status and health:**

```powershell
docker compose --profile app ps
docker compose --profile app --profile multi-worker --profile monitoring ps
docker inspect --format "{{.State.Health.Status}}" ml-serving-api-1
docker inspect --format "{{json .State.Health}}" ml-serving-inference-worker-1
```

Container names follow the pattern `ml-serving-<service>-<n>`, for example
`ml-serving-inference-worker-2-1`, `ml-serving-scheduler-2` and
`ml-serving-prometheus-1`. Only `ml-serving-redis` and `ml-serving-rabbitmq` have
fixed names.

| Service | Health check |
|---|---|
| `api` | HTTP `GET /health` returns a 2xx status |
| `worker-manager` | the gRPC port completes a connection handshake (it has no Health RPC) |
| `inference-worker`, `inference-worker-2` | `Inference.Health` returns `SERVING`, which happens only after the model is loaded |
| `prometheus` | `wget -q --spider http://127.0.0.1:9090/-/ready`, using the image's BusyBox `wget`. Verified: Docker reported it `healthy` in a temporary test container (P6A) and in the stack (P6C), and a wrong path makes it exit 1 |
| `redis` | `redis-cli ping` (authenticated) |
| `rabbitmq` | `rabbitmq-diagnostics check_port_connectivity` |
| `scheduler`, `maintenance` | none: they listen on no port for health checks (the scheduler's metrics port only answers scrapes); `restart: unless-stopped` restarts them if they exit |

**4. Logs:**

```powershell
docker compose --profile app logs -f scheduler
docker compose --profile app logs --since 10m inference-worker
docker compose --profile app logs api worker-manager maintenance
```

What a healthy start-up logs:
- worker-manager: `Worker manager serving on 0.0.0.0:50052`
- inference-worker: `Serving Prometheus metrics on http://0.0.0.0:9100/metrics.`, `Model
  loaded`, then `Sending heartbeats as … (address inference-worker:50051 …)`;
  inference-worker-2 logs the same with `address inference-worker-2:50051`
- scheduler (each replica): `Serving Prometheus metrics on http://0.0.0.0:9101/metrics.`,
  then `Worker consuming from 'ml.jobs.image_classification' (prefetch=1)`
- maintenance: `Recovery sweep: scanned …`
- prometheus: `Server is ready to receive web requests.`

**5. Using the API** at <http://127.0.0.1:8000> (Swagger UI at <http://127.0.0.1:8000/docs>):

```powershell
curl.exe http://127.0.0.1:8000/health
curl.exe -F "file=@C:/path/to/image.jpg;type=image/jpeg" http://127.0.0.1:8000/v1/jobs
curl.exe http://127.0.0.1:8000/v1/jobs/<job_id>
```

`POST /v1/jobs` answers `202` with `job_id`, `status` and `status_url`. Poll `status_url`
until `status` is `COMPLETED`, at which point the response holds five `predictions`.

**6. Stopping only the application services** (Redis and RabbitMQ keep running). These
commands name the five `app` services only; with the monitored stack,
`inference-worker-2` and `prometheus` keep running (see the end of this section):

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

**`docker compose down` and `docker compose --profile app down` are different** (C5
results, `app` profile only, before `multi-worker` and `monitoring` existed):

| Command | Removes | Keeps |
|---|---|---|
| `docker compose --profile app down` | all seven containers (the five application services **and** Redis and RabbitMQ) and the network | all named volumes |
| `docker compose down` (no profile) | **only** the `redis` and `rabbitmq` containers | the five application containers keep running, without Redis or RabbitMQ, and the network stays because they still use it |
| `docker compose --profile app down <the five services>` | only the five application containers | Redis, RabbitMQ and the network |

These results come from `--dry-run` runs of each command (C5). The third command was also
run for real during the C5 cleanup. Always pass `--profile app` when the application
services are running.

**With the monitored stack (P6),** pass every profile that was used to start, so Compose
also sees `inference-worker-2` and `prometheus`. To stop only the application and
monitoring services:

```powershell
docker compose --profile app --profile multi-worker --profile monitoring stop api scheduler worker-manager inference-worker inference-worker-2 maintenance prometheus
```

The table above was checked with the `app` profile only. Stopping or removing the stack
with the extra profiles had not been run or dry-run when this was written (P6 left the
stack running). Run `--dry-run` first. `inference-worker-2` has the same 20 s
`stop_grace_period` as the first worker, and `prometheus` has 15 s.

## 5. Storage and data

| Volume (Docker name) | Mounted in | Holds |
|---|---|---|
| `ml-serving_redis-data` | redis `/data` | Redis append-only file: job records, results, leases, worker registry |
| `ml-serving_rabbitmq-data` | rabbitmq `/var/lib/rabbitmq` | queues, persistent messages (including the dead-letter queue), users, vhosts |
| `ml-serving_image-data` | api and scheduler `/data/images` | uploaded images waiting to be processed |
| `ml-serving_prometheus-data` | prometheus `/prometheus` | Prometheus time-series database (profile `monitoring`); kept for 2 days or 256 MB, whichever is reached first |

- **The Prometheus volume:** when it was first created (P6C), Docker copied the image's
  `/prometheus` folder into it, owned by `nobody`, the user Prometheus runs as, so
  Prometheus can write to it. After the P6D jobs it held 2.5 MB. Deleting it only loses
  metric history; no job data is stored there.

- **The image folder and its owner:**
  - When the empty `image-data` volume is first mounted, Docker copies the image's
    `/data/images` into it, owned by the non-root user `app` (10001), so both containers
    can write to it.
  - Normally the folder is empty between jobs: in C5 it was empty after both jobs. An
    image can be left behind after some crash sequences; no cleanup task exists yet.
- **What survives `down`:**
  - `down` (with or without the profile) keeps all the named volumes, so job records,
    queued messages, the RabbitMQ users and the Prometheus history survive.
  - **`docker compose down -v` deletes the volumes**: every job record and result, every
    queued and dead-lettered message, and the RabbitMQ user. RabbitMQ then recreates
    that user from `.env` on its next start.
  - Use `-v` only when you really want an empty system; there is no undo. To remove one
    test volume, name it instead: `docker volume rm <name>`.

## 6. Resource allocation

The Docker Desktop VM on the development laptop has about 3.76 GiB (3,850 MiB) of memory
and 8 CPUs. The limits are caps enforced by Docker, not reservations:

| Service | Memory limit | CPU limit | C5 peak (`app` only) | C5 idle | P6C idle | P6D after 8 jobs |
|---|---:|---:|---:|---:|---:|---:|
| api | 768 MiB | 1.0 | 450 MiB | 358–367 MiB | 326.9 MiB | 319.0 MiB |
| inference-worker | 1 GiB | 2.0 | 430 MiB | 370–376 MiB | 291.3 MiB | 410.3 MiB |
| inference-worker-2 | 1 GiB | 2.0 | – | – | 310.1 MiB | 306.4 MiB |
| scheduler (each of 2) | 256 MiB | 0.5 | 73 MiB | 40–50 MiB | 54.3 / 41.3 MiB | 51.6 / 41.6 MiB |
| worker-manager | 128 MiB | 0.25 | 75 MiB | 52–57 MiB | 50.4 MiB | 51.2 MiB |
| maintenance | 128 MiB | 0.25 | 40 MiB | 34 MiB | 33.5 MiB | 33.5 MiB |
| prometheus | 256 MiB | 0.5 | – | – | 101.5 MiB | 107.7 MiB |
| redis | 256 MiB | 0.5 | 49 MiB | 17–18 MiB | 16.7 MiB | 17.6 MiB |
| rabbitmq | 512 MiB | 1.0 | 309 MiB | 132–133 MiB | 96.7 MiB | 98.7 MiB |
| **Total** | **4,608 MiB** with all profiles and 2 schedulers (3,072 MiB for `app` alone) | **8.5** (5.5) | | | **1,322.7 MiB** | **1,437.6 MiB** |

- **The limits add up to more than the VM.** With every profile and two schedulers, the
  limits total 4,608 MiB against a VM of about 3,850 MiB. That is allowed because limits
  are caps, not reservations. But if several containers grew towards their caps at the
  same time, the VM would run out first. The observed total during P6 was about 1.4 GiB.
- **P6 observations:**
  - The P6C and P6D columns are single `docker stats --no-stream` readings with all nine
    services running (P6C, 2026-12-24).
  - P6D ran 8 small jobs: 4 one at a time, then 4 with at most 2 in flight.
  - Worker 1 ran every inference and grew from about 291 MiB to about 410 MiB after its
    first inference. Worker 2 received no jobs and stayed at about 306–310 MiB.
  - Prometheus used about 102–108 MiB of its 256 MiB.
  - **These are observations from a short functional test, not guaranteed limits and not
    performance measurements.** Memory under sustained or concurrent load was not
    measured.
- **What the C5 values are:**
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
  API, 2 for each worker), so PyTorch doesn't oversubscribe its CPUs. The cost is that the
  API's `/v1/predict` runs on one thread.
- **Adding workers:** the `multi-worker` profile adds `inference-worker-2`, a separately
  named service with its own `WORKER_ADVERTISE_HOST`. A third worker would need another
  service like it. Do not use `--scale inference-worker=2`: every replica would advertise
  the same address.

## 7. Monitoring with Prometheus

### 7.1 Setup

| Item | Value |
|---|---|
| Image | `prom/prometheus:v3.13.7`, the 3.13 long-term-support release, pinned by digest, `pull_policy: missing` |
| Profile | `monitoring` |
| UI and HTTP API | <http://127.0.0.1:9090>, for example `http://127.0.0.1:9090/query` and `http://127.0.0.1:9090/targets` |
| Configuration | `prometheus.yml` in the project root, mounted read-only at `/etc/prometheus/prometheus.yml` |
| Storage | named volume `prometheus-data` at `/prometheus` |
| Retention | 2 days or 256 MB (`--storage.tsdb.retention.time=2d`, `--storage.tsdb.retention.size=256MB`) |
| Scrape interval / timeout | 5 s / 4 s |
| Limits | 256 MiB, 0.5 CPU |
| Runs as | `nobody` (the image's default user) |

- **The UI is bound to localhost only** (`127.0.0.1:9090:9090`). It can be opened on the
  laptop itself but not from another machine. Prometheus has no login, so it must not be
  published on a wider address.
- **Configuration changes:** `prometheus.yml` is read at startup. After editing it,
  restart or recreate only the `prometheus` service. That is a manual step; P6 didn't
  test it.
- **Verified in P6A/P6C:**
  - the image's `prometheus` and `promtool` binaries are both 3.13.7;
  - `promtool check config` accepts `prometheus.yml`;
  - `nobody` can read the read-only mount, and writes to it are refused;
  - `/-/ready` and `/-/healthy` answer 200;
  - the last configuration reload succeeded.

### 7.2 Scrape targets

| Job | Target | Path | How the target is found |
|---|---|---|---|
| `inference-worker` | `inference-worker:9100`, `inference-worker-2:9100` | `/metrics` | static. Without the `multi-worker` profile the second target is simply down |
| `scheduler` | `<container IP>:9101` for every replica | `/metrics` | DNS (`dns_sd_configs`, A records of `scheduler`, refreshed every 15 s), so `--scale` replicas are found automatically |
| `rabbitmq` | `rabbitmq:15692` | `/metrics` | static; RabbitMQ's built-in `rabbitmq_prometheus` plugin, aggregated over the node |
| `rabbitmq-queues` | `rabbitmq:15692` | `/metrics/detailed?family=queue_coarse_metrics&family=queue_consumer_count&vhost=%2F` | static; per-queue metrics for vhost `/` only |
| `prometheus` | `localhost:9090` | `/metrics` | Prometheus itself |

Scheduler targets show up as IP addresses (for example `172.18.0.6:9101`), not as names,
and the IP changes when a scheduler container is recreated.

### 7.3 Application metrics

Defined once in `app/core/metrics.py`. Counters are exported with the suffix `_total`;
histograms as `_bucket`, `_sum` and `_count`. Labels are small fixed sets only, never job
IDs or worker IDs. Prometheus adds `job` and `instance` to every series.

| Metric (as exported) | Type | Labels | Recorded by | Meaning |
|---|---|---|---|---|
| `ml_inference_requests_total` | counter | `code` (gRPC status name, e.g. `OK`) | inference worker | `Predict` requests answered |
| `ml_inference_request_seconds` | histogram | `code` | inference worker | duration of one `Predict` request inside the worker, including the batching wait |
| `ml_inference_in_flight` | gauge | – | inference worker | `Predict` requests being handled right now |
| `ml_batch_size` | histogram | – | inference worker (dynamic batcher) | images per batch sent to batch inference |
| `ml_batch_wait_seconds` | histogram | – | inference worker (dynamic batcher) | time a request waited in the batcher's queue before its batch was selected |
| `ml_batch_inference_seconds` | histogram | `outcome` (`ok`, `error`) | inference worker (dynamic batcher) | duration of one batch inference call (preprocessing and forward pass) |
| `ml_job_deliveries_total` | counter | `action` (`ACK`, `REQUEUE`, `DELAY`, `REJECT`) | scheduler (consumer loop) | job messages handled, by the action actually performed; counted once the action has succeeded |
| `ml_job_processing_seconds` | histogram | `action` | scheduler (consumer loop) | time to process one message: claim, inference and storing the outcome |
| `ml_job_end_to_end_seconds` | histogram | – | scheduler (job processor) | API submission to the stored COMPLETED result, including queue waits and retries; recorded only when Redis confirms the COMPLETED write, so at most once per job |

RabbitMQ's own metrics come from the plugin, not from the application:
- **Queue depth and consumers** (job `rabbitmq-queues`): `rabbitmq_detailed_queue_messages`,
  `rabbitmq_detailed_queue_messages_ready`, `rabbitmq_detailed_queue_messages_unacked`
  and `rabbitmq_detailed_queue_consumers`, labelled `vhost` and `queue`. This covers all
  four queues: `ml.jobs.image_classification`, `ml.jobs.delay.5000ms`,
  `ml.jobs.delay.15000ms` and `ml.jobs.dead`.
- **Broker-wide message counters** (job `rabbitmq`), for example
  `rabbitmq_global_messages_received_total`, `rabbitmq_global_messages_acknowledged_total`,
  `rabbitmq_global_messages_redelivered_total` and the `dead_lettered` counters.

**Not instrumented (deferred):** the API, the WorkerManager and maintenance have no
metrics endpoint. So there are no HTTP request metrics for `POST /v1/jobs` or
`/v1/predict`; "request" metrics here means the workers' gRPC `Predict` requests. The local
`.venv` worker (`app.workers.inference_worker`) records the same job metrics in memory
but has no metrics server, so Prometheus can't read them.

### 7.4 When series appear, and zero-valued series

- **Some series appear only after the first event.** A labelled metric gets a series for
  a label value only when that value is first recorded. `ml_inference_requests_total`
  and `ml_inference_request_seconds` appear after a worker's first `Predict`, for each
  gRPC code separately. `ml_batch_inference_seconds{outcome=…}` appears after the first
  batch with that outcome. A freshly started worker therefore shows none of these.
- **Some series exist from the start at 0.** These are the metrics without labels, and
  `ml_job_deliveries_total` and `ml_job_processing_seconds`, whose four `action` series
  the scheduler creates at import.
- **Shared names, zero-valued series:** every process imports the same
  `app/core/metrics.py`, so it exports every metric without labels, even ones it never
  records:
  - the schedulers export `ml_batch_size`, `ml_batch_wait_seconds` and
    `ml_inference_in_flight`, always 0;
  - the workers export `ml_job_end_to_end_seconds`, always 0.

  Filter by `job` so these zeros don't dilute averages or appear as extra instances.

### 7.5 Example queries

Run these at <http://127.0.0.1:9090/query>. P6D checked the underlying metrics with
instant queries of the raw counters and histograms through the HTTP API. The `rate`
and `increase` forms below are standard PromQL over those same series.

```promql
# Are all targets up? (1 = up)
up

# Predict requests per second, per worker
sum by (instance) (rate(ml_inference_requests_total{job="inference-worker"}[5m]))

# Job outcomes over the last 15 minutes
sum by (action) (increase(ml_job_deliveries_total{job="scheduler"}[15m]))

# Average batch size and average batch wait (seconds)
sum(rate(ml_batch_size_sum{job="inference-worker"}[5m])) / sum(rate(ml_batch_size_count{job="inference-worker"}[5m]))
sum(rate(ml_batch_wait_seconds_sum{job="inference-worker"}[5m])) / sum(rate(ml_batch_wait_seconds_count{job="inference-worker"}[5m]))

# Approximate 95th-percentile end-to-end latency (bucket-based, so coarse)
histogram_quantile(0.95, sum by (le) (rate(ml_job_end_to_end_seconds_bucket{job="scheduler"}[15m])))

# Requests a worker is handling right now
ml_inference_in_flight{job="inference-worker"}

# Queue depth, unacknowledged messages and consumers
rabbitmq_detailed_queue_messages{job="rabbitmq-queues"}
rabbitmq_detailed_queue_messages_unacked{job="rabbitmq-queues"}
rabbitmq_detailed_queue_consumers{job="rabbitmq-queues", queue="ml.jobs.image_classification"}
```

To read a metrics endpoint directly (they aren't published on the host), use the
Prometheus container, which is on the Compose network and has `wget`:

```powershell
docker exec ml-serving-prometheus-1 wget -q -O - http://inference-worker:9100/metrics
```

## 8. Testing and verification (C5)

This section records the C5 verification of the `app` profile with one worker, run with
the earlier `:c3` images before monitoring existed. It is kept as history. The monitored
two-worker stack is covered in section 9.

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

## 9. Verification of the monitored stack with two workers (P6)

**Date and environment:** 2026-12-24, on the development laptop:
- Docker Desktop 29.10.2, Compose 5.8.1;
- a VM of about 3,850 MiB with 8 CPUs;
- images `ml-serving-core:m4`, `ml-serving-ml:m4` and `prom/prometheus:v3.13.7`;
- all nine services, with two scheduler replicas, started with the command in section 4.

**Not isolated, unlike C5:** no override file was used, so the stack used the code
defaults, Redis DB 0 and RabbitMQ vhost `/`.
- The 8 test jobs wrote `job:<id>` records with a 1-hour TTL into DB 0. They were left to
  expire, not deleted.
- The existing message in the dead-letter queue `ml.jobs.dead` was checked before, during
  and after the tests and stayed at exactly 1.

**These are functional checks, not a performance benchmark.** The sample is small: 8
jobs on synthetic JPEGs generated by `make_test_image` from
`scripts/grpc_predict_smoke.py`, seeds 101–108. The latencies below are what was
observed, not measured capacity.

**Startup and monitoring (P6C):**

| Check | Result |
|---|---|
| Startup | exit 0 after 55.8 s; 10 containers running, 0 restarts, 0 OOM kills; every health-checked service `healthy` |
| Redis and RabbitMQ | same container IDs and start times as before, `healthy`, same volumes, not recreated |
| API | `GET /health` → HTTP 200 `{"status":"ok"}` |
| Worker registry | two records, `inference-worker:50051` and `inference-worker-2:50051`, each with its own worker ID, state `active`, capacity 16, fresh heartbeats |
| Prometheus | `/-/ready` and `/-/healthy` → 200; UI reachable on `127.0.0.1:9090`; config read as `nobody` from the read-only mount; `prometheus-data` created and owned by `nobody` |
| Targets | 7 active, 0 dropped, **all UP**: `inference-worker:9100`, `inference-worker-2:9100`, two scheduler targets (`172.18.0.6:9101` and `172.18.0.9:9101`, matching the two scheduler containers' IPs), `rabbitmq:15692` (aggregated and detailed) and `localhost:9090` |
| Queue metrics | all four queues present; `ml.jobs.image_classification` had 2 consumers (one per scheduler), and `ml.jobs.dead` had 1 message |

**Jobs (P6D):** 4 jobs one at a time, then 4 with at most 2 in flight.

| Check | Result |
|---|---|
| Completion | **8/8 COMPLETED**, each on attempt 1, QUEUED → PROCESSING → COMPLETED |
| Predictions | five labels per job in descending score order; the API's predictions equal the stored result. Scores were low (1–2 %) because the images are random colour blocks; this checks the pipeline, not model accuracy |
| Redis persistence | each `job:<id>`: `status COMPLETED`, `attempts 1`, the result, no leftover `lease_token` or errors, TTL about 1 h |
| ACK | the scheduler's `ml_job_deliveries_total{action="ACK"}` and RabbitMQ's broker-wide `acknowledged` counter each rose by 1 after each of the 4 sequential jobs, and by 4 in total for the 4 concurrent jobs (per-job increases were not measured there), so 8 in total, with 0 unacked afterwards. With no redeliveries and 8 completions, this is one ACK per job. Each job's `completed.` log line, written only after Redis confirms the result, came before its ACK was counted. The exact ACK moment was not observed from outside; the ordering is guaranteed by the code and covered by the M4.5e ACK-spy test |
| Retries and duplicates | no REQUEUE, DELAY or REJECT; RabbitMQ `redelivered`, `dead_lettered` and `unroutable` unchanged; `ml_job_end_to_end_seconds_count` = 8 for 8 jobs (no duplicate completion) |
| Scheduler distribution | 4 jobs each: RabbitMQ alternated deliveries between the two replicas |
| **Worker distribution** | **worker 1 (`inference-worker`): 8 jobs; worker 2 (`inference-worker-2`): 0 jobs** (see below) |
| Dynamic batching | worker 1 ran 6 batches covering 8 images: 4 single-image batches, then 2 batches of 2 when two jobs ran at the same time |
| Batch wait | average 12.8 ms; all 8 waits in the ≤ 50 ms bucket (10 ms batching window) |
| End-to-end latency (observed) | average 1.24 s over 8 jobs; 6 of 8 within 1 s. The first job took 4.78 s, mostly the worker's first, cold batch inference (3.30 s) |
| Heartbeats and maintenance | no heartbeat warnings, failovers, retries or errors in any log during the jobs; the recovery sweeps found only finished jobs and republished nothing |
| Image cleanup | the shared image volume was empty afterwards |
| Memory | see section 6 (about 1,437.6 MiB in total after the jobs) |

**Why worker 2 got no jobs (most likely cause).** Both workers registered and stayed
healthy, but the selector did not spread the work between them. The explanation below
comes from the selector code and the 8/0 outcome; the registry values each scheduler
read at the moment it chose a worker were not captured.
- At the time of P6, the `WorkerSelector` ranked HEALTHY workers by load ratio, then by
  load, and broke a tie **deterministically by worker ID**.
- Each scheduler takes one message at a time (`prefetch=1`), so its own in-flight count
  is 0 when it chooses.
- The workers' reported `active_jobs` come from heartbeats every 3 s, which are slower
  than these sub-second jobs, so both workers usually report 0.
- With equal loads, both schedulers always chose the worker whose ID sorts first. Here
  that was `inference-worker`.
- When two jobs arrived together, both schedulers picked worker 1 at the same moment,
  and its dynamic batcher combined them.

So in P6 the second worker added **failover capacity**: the selector moves a job to
another worker when the first is unreachable or overloaded. This test did not show
balanced load distribution. M5B1 has since changed only the tie-break: ranking by load is
unchanged, and workers that tie for the lowest load are now chosen between at random. P6
has not been repeated with it (section 11).

**Not verified by P6:**
- balanced distribution across the two workers;
- failover to `inference-worker-2` inside Compose;
- stopping or removing the stack with the extra profiles;
- memory and latency under sustained or concurrent load;
- alerting (there is none).

## 10. Troubleshooting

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
- The application services use `pull_policy: never`, so if `ml-serving-core:m4` or
  `ml-serving-ml:m4` is missing, Compose reports that the image is missing instead of
  downloading anything. Build both images (section 2) and check with
  `docker image ls ml-serving-*`.
- The Prometheus image is pulled once if missing (`pull_policy: missing`); with
  `--pull never` it must already be present. It is stored by digest, so
  `docker image ls` shows its tag as `<none>`. Check it with
  `docker image inspect prom/prometheus:v3.13.7@sha256:51c6c8c4b7866c76507995b1a16559e32ea8e96a75f77aba60d681ff40a973b9`.

**A Prometheus target is down.**
- Open <http://127.0.0.1:9090/targets> and read the target's error.
- `inference-worker-2:9100` is down whenever the `multi-worker` profile isn't running.
- A scheduler target missing from the list means DNS doesn't return it yet (refreshed
  every 15 s) or the replica isn't running. Check `docker compose ... ps`.
- An application series that is missing completely may simply not exist yet; see
  section 7.4.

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

## 11. Limitations of the containerized stack

- **Single Docker host:** the image volume is shared through Docker, so the API and the
  scheduler must run on the same host.
- **One inference worker by default, two with `multi-worker`:** more workers need
  separately named services, not `--scale`. There is no autoscaling of workers or
  schedulers.
- **Random, not balanced, worker selection on equal loads (M5B1):** the selector still
  ranks workers by load and draws at random only among workers that tie for the lowest
  load. That should spread jobs over idle workers, but the split is random (short runs on
  one worker can happen) and schedulers see each other's calls only through heartbeats.
  It is verified by unit tests only. P6D, with the earlier worker-ID tie-break, sent all
  8 jobs to worker 1 (section 9).
- **Plaintext internal gRPC and metrics:** no TLS or authentication. It is safe only
  because the gRPC and metrics ports aren't published outside the Compose network, and
  the Prometheus UI only on `127.0.0.1`.
- **Monitoring is partial:**
  - no metrics for the API, the WorkerManager or maintenance;
  - no alerting rules, Alertmanager or dashboards (Grafana);
  - history only for 2 days or 256 MB;
  - per-queue RabbitMQ metrics only for vhost `/`.
- **Local images only:** there is no registry or production deployment. The same `:m4`
  images also run in the local Kind cluster (M5B3, see `k8s/README.md`).
  Images are tagged `:m4` locally and must be rebuilt after code changes.
- **API health is liveness only:** `/health` doesn't check Redis or RabbitMQ.
- **One rate-limit bucket for all host clients (M3R):** requests through the published
  port share the peer address Docker presents, so they share one 10-token bucket
  (section 3). The 2026-12-27 check saw them as `172.18.0.1` (the address depends on
  the Compose network's subnet).
- **The broker-restart path is unverified:** see section 8.
- **The general platform limitations still apply:** see the README's "Known
  limitations".
