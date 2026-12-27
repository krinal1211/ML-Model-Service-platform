# Kubernetes manifests (M5)

These manifests run the whole platform — Redis, RabbitMQ and the five
application services — in a local single-node [Kind](https://kind.sigs.k8s.io/)
cluster named `ml-serving`. Since M5B4, [KEDA](https://keda.sh/) can scale the
inference workers between 1 and 2 on RabbitMQ queue depth (see
[step 8](#8-autoscale-the-inference-workers-with-keda-m5b4)).

**Status (M5B3 and M5B4):**

- **Infrastructure (M5B2): deployed and verified.** Redis and RabbitMQ run in
  the cluster; see [M5B2 deployment status and
  verification](#m5b2-deployment-status-and-verification).
- **Application (M5B3a–e): deployed and verified end to end.** The API,
  WorkerManager, one inference worker, three schedulers and maintenance run in
  the cluster; all 9 pods were Running with 0 restarts, and an image job went
  from `POST /v1/jobs` to `COMPLETED` through a scheduler and the gRPC worker.
  See [M5B3 deployment status and
  verification](#m5b3-deployment-status-and-verification).
- **Manual worker scaling (M5B3f): partially done.** Scaling from 1 to 2
  workers started a second Ready worker, but it was scaled back to 1 after
  about 35 seconds because Windows memory fell below the 400 MB safety limit.
  Two-worker registration and job distribution were not verified. See
  [M5B3f scaling attempt](#m5b3f-scaling-attempt-partially-completed).
- **Worker autoscaling (M5B4a–c): configured and activated in this
  cluster.** KEDA v2.21.2 is installed, the inference-worker ScaledObject
  (1–2 workers, 5 ready messages per worker) is applied, and with an empty
  queue KEDA created its HPA, read the queue metric (0) and kept 1 worker.
  See [M5B4 autoscaling status and
  verification](#m5b4-autoscaling-status-and-verification).
- **M5B4d (controlled backlog test): passed on a GitHub-hosted runner, not
  run in this cluster.** Windows available memory stayed below the 1,100 MB
  needed to start it here. The workflow
  `.github/workflows/m5-kind-autoscaling-demo.yml` ran the same test in a
  throwaway Kind cluster built from these manifests: run `52141151242`
  passed all 12 checks, with an automatic scale-up from 1 to 2 workers and
  back to 1.
- **Not done yet:** see [Current status](#current-status-m5b3-and-m5b4).

Commands are for PowerShell and are run from the project root.

## Overview

Everything runs on the one Kind node (`ml-serving-control-plane`, a Docker
container) in the namespace `ml-serving`. The services are the same as in
Docker Compose:

| Component | Kind / replicas | Role |
|---|---|---|
| **api** | Deployment, 1 | FastAPI gateway. `/v1/predict` classifies in-process (it loads MobileNetV2); `/v1/jobs` saves the upload to the shared image volume, writes the job to Redis and publishes it to RabbitMQ. |
| **scheduler** | Deployment, 3 | Each replica consumes jobs from RabbitMQ (prefetch 1), picks a worker from the Redis worker registry, reads the image, calls the worker over gRPC, stores the result in Redis, deletes the image, then ACKs. Torch-free. |
| **inference-worker** | Deployment, 1 to 2 (starts at 1; when the KEDA ScaledObject in `autoscaling/` is active, its HPA sets the count between 1 and 2 from the queue depth. A manual scale to 2 in M5B3f was rolled back because this laptop's memory could not hold it; a working multi-worker scale-up has not been shown in this cluster, and running several model workers needs enough host memory. The automatic 1 → 2 → 1 scaling was shown in a throwaway Kind cluster on a GitHub-hosted runner, see M5B4d) | Loads MobileNetV2, serves gRPC `Predict` with dynamic batching, and sends heartbeats to the WorkerManager. Needs no Redis, RabbitMQ or image volume. |
| **worker-manager** | Deployment, 1 | Receives worker heartbeats over gRPC and writes the Redis worker registry. Torch-free. |
| **maintenance** | Deployment, 1 | Recovery sweep every 60 s: republishes jobs whose RabbitMQ message is probably lost. Torch-free. |
| **redis** | StatefulSet, 1 (`redis-0`) | Job state, results, leases and the worker registry. |
| **rabbitmq** | StatefulSet, 1 (`rabbitmq-0`) | Job queue, delay queues and dead letter queue. |

Communication paths, taken from the manifests and the code. All of them were
observed in this cluster during M5B3 except the maintenance **republish**
path: its sweeps ran, but there was no lost job to republish.

```mermaid
flowchart LR
    you["You on Windows"] -->|"kubectl port-forward 8000"| api

    subgraph node["Kind node ml-serving-control-plane, namespace ml-serving"]
        api["api<br/>Deployment x1"]
        sched["scheduler<br/>Deployment x3"]
        worker["inference-worker<br/>Deployment x1"]
        wm["worker-manager<br/>Deployment x1"]
        maint["maintenance<br/>Deployment x1"]
        redis[("redis-0<br/>StatefulSet")]
        rabbit[("rabbitmq-0<br/>StatefulSet")]
        img[("PVC image-data")]
    end

    api -->|"save upload"| img
    api -->|"job record"| redis
    api -->|"publish job"| rabbit
    rabbit -->|"deliver job"| sched
    sched -->|"read, then delete image"| img
    sched -->|"job state; read worker registry"| redis
    sched -->|"gRPC Predict to registered pod IP"| worker
    worker -->|"gRPC Heartbeat"| wm
    wm -->|"write worker registry"| redis
    maint -->|"recovery sweep"| redis
    maint -->|"republish"| rabbit
```

## What is in this folder

| File | Resource | What it does |
|---|---|---|
| `kind-cluster.yaml` | — (read by `kind`, not by `kubectl`) | Defines the local Kind cluster `ml-serving`: one control-plane node running Kubernetes v1.36.4 (image pinned by digest) and no host port mappings. Not listed in `kustomization.yaml`. See step 0. |
| `kustomization.yaml` | — | Lists the files below, puts them all in the `ml-serving` namespace, adds the label `app.kubernetes.io/part-of=ml-serving` (also on the pod templates, not on selectors), and outputs them in a safe order (Namespace first). |
| `namespace.yaml` | Namespace `ml-serving` | A separate area of the cluster for everything in this project. |
| `config.yaml` | ConfigMap `ml-serving-config` | Non-secret Redis and RabbitMQ connection settings, referenced key by key by the application Deployments. See [Configuration and secrets](#configuration-and-secrets). |
| `image-data.yaml` | PersistentVolumeClaim `image-data` | 1 Gi shared upload storage, mounted at `/data/images` by `api` and `scheduler`. See [Storage](#storage). |
| `redis.yaml` | Service `redis` (headless), StatefulSet `redis` | One Redis 7.4.12 pod (`redis-0`) with AOF persistence, a 128 MB memory cap and `noeviction`, like Docker Compose. Stores its data in a 1 Gi volume. |
| `rabbitmq.yaml` | ConfigMap `rabbitmq-config`, Service `rabbitmq` (headless), StatefulSet `rabbitmq` | One RabbitMQ 4.4.2 pod (`rabbitmq-0`) with the same 256 MiB memory alarm as the root `rabbitmq.conf`. Stores its data in a 1 Gi volume. |
| `worker-manager.yaml` | Service `worker-manager` (ClusterIP), Deployment `worker-manager` | The WorkerManager (`python -m app.workers.worker_manager`), gRPC on 50052. |
| `inference-worker.yaml` | Service `inference-worker` (headless), Deployment `inference-worker` | The gRPC inference worker (`python -m app.workers.inference_server`), gRPC on 50051, metrics on 9100. |
| `scheduler.yaml` | Service `scheduler` (headless), Deployment `scheduler` | Three scheduler replicas (`python -m app.workers.scheduler`), metrics on 9101. |
| `maintenance.yaml` | Deployment `maintenance` | The recovery sweep (`python -m app.workers.maintenance`). No ports, no Service. |
| `api.yaml` | Service `api` (ClusterIP), Deployment `api` | The FastAPI API (`python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --no-proxy-headers`). |
| `autoscaling/kustomization.yaml` | — | A separate Kustomization (namespace `ml-serving`, same common label) for the KEDA objects. It is **not** listed in `kustomization.yaml`, because KEDA's resource kinds exist only after KEDA is installed. Applied with `kubectl apply -k k8s/autoscaling/` (step 8). |
| `autoscaling/inference-worker-scaler.yaml` | TriggerAuthentication `rabbitmq-auth`, ScaledObject `inference-worker` | Scales the `inference-worker` Deployment between 1 and 2 on the RabbitMQ queue depth. The ScaledObject is **paused at 1 replica** in the file. See step 8. |

Not in this folder, on purpose:

- **No Secret file.** The credentials Secret is created from `.env` (step 2).
- **No queue definitions.** The application creates its exchanges and queues
  itself at startup (`app/services/job_queue.py`).
- **No host ports.** Nothing is reachable from Windows except through
  `kubectl port-forward` (step 6), which you start and stop yourself.
- **No Prometheus.** In-cluster monitoring is not part of M5B3.
- **No KEDA installation file.** KEDA itself is installed from the official
  release file, pinned by version and SHA-256 in step 8; it is downloaded
  outside the project and not committed.

## Resource inventory

`kubectl kustomize k8s/` renders **17 resources**, each exactly once, all in
the namespace `ml-serving` (except the Namespace itself):

| Kind | Count | Names |
|---|---|---|
| Namespace | 1 | `ml-serving` |
| ConfigMap | 2 | `ml-serving-config`, `rabbitmq-config` |
| Service | 6 | `api`, `worker-manager`, `inference-worker`, `scheduler`, `redis`, `rabbitmq` |
| PersistentVolumeClaim | 1 | `image-data` |
| Deployment | 5 | `api`, `worker-manager`, `inference-worker`, `scheduler`, `maintenance` |
| StatefulSet | 2 | `redis`, `rabbitmq` |

The volumes `data-redis-0` and `data-rabbitmq-0` are not in this list: the
cluster creates them from the StatefulSets' volume templates.

`kubectl kustomize k8s/autoscaling/` renders **2 more resources**, the KEDA
TriggerAuthentication `rabbitmq-auth` and ScaledObject `inference-worker`.
They need KEDA in the cluster (step 8). When the ScaledObject is active, KEDA
also creates the HPA `keda-hpa-inference-worker`; that HPA is not in any file.

Every resource carries `app.kubernetes.io/part-of=ml-serving`. Every resource
except the Namespace and the two ConfigMaps also carries
`app.kubernetes.io/name=<component>`; the staged commands below use that
label to apply one component at a time.

## Networking

| Service | Type | Ports | Selects | Used by |
|---|---|---|---|---|
| `redis` | headless | 6379 | StatefulSet `redis` | api, scheduler, worker-manager, maintenance |
| `rabbitmq` | headless | 5672 (AMQP), 15672 (management), 15692 (Prometheus) | StatefulSet `rabbitmq` | api, scheduler, maintenance |
| `worker-manager` | ClusterIP | 50052 (gRPC) | Deployment `worker-manager` | inference workers (heartbeats) |
| `inference-worker` | headless | 50051 (gRPC), 9100 (metrics) | Deployment `inference-worker` | DNS and future Prometheus discovery only |
| `scheduler` | headless | 9101 (metrics) | Deployment `scheduler` | DNS and future Prometheus discovery only |
| `api` | ClusterIP | 8000 (HTTP) | Deployment `api` | you, through `kubectl port-forward` |

- **Pods find each other by Service name** (`redis`, `rabbitmq`,
  `worker-manager`), the same host names as in Docker Compose.
- **Schedulers do not use the `inference-worker` Service to send jobs.** Each
  worker pod gets its own IP through the Downward API
  (`WORKER_ADVERTISE_HOST` = `status.podIP`) and registers
  `<pod IP>:50051` with the WorkerManager. Schedulers read the registry from
  Redis and dial the chosen worker's pod IP directly, so every replica is
  addressed individually and least-loaded selection (random among equal loads)
  works per pod.
- **Why some Services are headless** (`clusterIP: None`):
  - `redis` and `rabbitmq`: StatefulSets need them for stable pod names, and
    each has one pod. The StatefulSets give each pod a fixed name (`redis-0`,
    `rabbitmq-0`) and its own volume. RabbitMQ needs the fixed name: its node
    is `rabbit@rabbitmq-0`, and its data folder is named after the node.
  - `inference-worker` and `scheduler`: nothing needs a load-balanced virtual
    IP; a headless Service gives DNS records for each pod, which Prometheus
    can use later.
- **`worker-manager` and `api` are ClusterIP** Services with one replica each.
- **Nothing is exposed outside the cluster.** No Service is `NodePort` or
  `LoadBalancer`, and the Kind cluster maps no host ports. Reach the API with:

  ```powershell
  kubectl port-forward -n ml-serving svc/api 8000:8000
  ```

- **Rate limit (M3R):** the API keys its Redis token bucket (10 tokens, refilled
  at 2 per second) on the connection's peer address and runs uvicorn with
  `--no-proxy-headers`, so `X-Forwarded-For` cannot change it. Port-forwarded
  connections are opened from inside the pod (typically from `127.0.0.1`), so
  everything sent through one port-forward shares one bucket. The limiter
  fails closed: without Redis, `POST /v1/jobs` and `POST /v1/predict` answer
  503. The `ml-serving-ml:m4` image loaded into Kind so far predates M3R, so
  the running API does not rate-limit until the `ml` image is rebuilt and
  loaded again.

## Storage

### `image-data` (shared uploads)

- One `ReadWriteOnce` claim of 1 Gi from the `standard` StorageClass, mounted
  **read-write** at `/data/images` by the `api` pod and all three `scheduler`
  pods. Both Deployments set `IMAGE_STORAGE_DIR=/data/images`; image
  references in Redis and RabbitMQ are relative to that folder.
- The **API writes** each upload (a temporary `.part` file, then a rename).
  A **scheduler reads** it while processing the job and **deletes** it when the
  job is finished or abandoned.
- **Single-node limitation.** `ReadWriteOnce` means "mounted by one *node*", so
  several pods can share it only because every pod runs on the one Kind node.
  This design is **not suitable for a multi-node cluster**: pods scheduled on
  another node could not mount the claim. That would need shared storage (a
  `ReadWriteMany` volume such as NFS, or object storage).
- The claim has no retention setting: it stays until it, the namespace or the
  cluster is deleted, and then its images are deleted with it (the `standard`
  class's reclaim policy is `Delete`).
- The `standard` class binds a claim only when the first pod using it is
  scheduled (`WaitForFirstConsumer`), so `image-data` shows `Pending` until
  then. That is normal.

### Redis and RabbitMQ

- Each StatefulSet pod gets its own 1 Gi `ReadWriteOnce` volume from Kind's
  default StorageClass, named `standard`, which uses the local-path
  provisioner (`rancher.io/local-path`): `data-redis-0` at `/data` and
  `data-rabbitmq-0` at `/var/lib/rabbitmq`. The StatefulSets set no
  `storageClassName`, so this default is used. `kubectl get pvc -n ml-serving`
  shows `standard` in the STORAGECLASS column.
- Both StatefulSets keep their volumes when they are deleted or scaled down
  (`persistentVolumeClaimRetentionPolicy: Retain`).

### All Kubernetes storage

- The data is stored as folders **inside the Kind node container**.
- It survives pod restarts, re-creating the workloads and re-applying the
  manifests. It is **deleted when the namespace or the Kind cluster is
  deleted**.
- **Kubernetes storage is completely separate from the Docker Compose
  volumes** (`ml-serving_redis-data`, `ml-serving_rabbitmq-data`,
  `ml-serving_image-data`, …). The Kubernetes Redis and RabbitMQ started empty,
  and nothing here reads, changes or deletes the Compose data.

## Configuration and secrets

### ConfigMap `ml-serving-config`

Non-secret settings, read by `app/core/config.py`:

| Key | Value |
|---|---|
| `REDIS_HOST` | `redis` |
| `REDIS_PORT` | `"6379"` |
| `REDIS_DB` | `"0"` |
| `RABBITMQ_HOST` | `rabbitmq` |
| `RABBITMQ_PORT` | `"5672"` |
| `RABBITMQ_VHOST` | `/` |

Each Deployment references the keys it needs one by one (`configMapKeyRef`):
`api`, `scheduler` and `maintenance` use all six; `worker-manager` uses the
three `REDIS_*` keys; `inference-worker` uses none.

Role-specific settings are set in each Deployment instead, because they
differ between services. For example, `WORKER_MANAGER_HOST` is the bind
address `0.0.0.0` in `worker-manager` but the host to connect to,
`worker-manager`, in `inference-worker`. The same applies to
`IMAGE_STORAGE_DIR`, `METRICS_HOST`, `TORCH_NUM_THREADS` and the ports.

### Secret `ml-serving-secrets`

- Holds `REDIS_PASSWORD`, `RABBITMQ_USER` and `RABBITMQ_PASSWORD`, created from
  your local `.env` (step 2). It is **deliberately not part of Kustomize** and
  not stored in any file in the repository.
- Pods read single keys with `secretKeyRef`:
  - `REDIS_PASSWORD`: `redis`, `api`, `scheduler`, `worker-manager`,
    `maintenance`;
  - `RABBITMQ_USER` and `RABBITMQ_PASSWORD`: `rabbitmq`, `api`, `scheduler`,
    `maintenance`;
  - `inference-worker` receives **no credentials**.
- Exact command (step 2):

  ```powershell
  kubectl create secret generic ml-serving-secrets -n ml-serving --from-env-file=.env
  ```

### `enableServiceLinks: false`

Set on **every** pod. By default Kubernetes adds variables for each Service in
the namespace, for example `REDIS_PORT=tcp://10.96.x.x:6379` for the Service
`redis` and `WORKER_MANAGER_PORT=tcp://…:50052` for `worker-manager`. The
application reads those names as numbers (`env_int`) and would refuse to
start. The ports are also set explicitly in the ConfigMap and Deployments.

## Images

| Image | Used by | Built from |
|---|---|---|
| `redis:7.4.12-alpine` | `redis` | Docker Hub image, retagged locally (step 1) |
| `rabbitmq:4.4.2-management` | `rabbitmq` | Docker Hub image, retagged locally (step 1) |
| `ml-serving-core:m4` | `worker-manager`, `scheduler`, `maintenance` | root `Dockerfile`, target `core` (torch-free) |
| `ml-serving-ml:m4` | `api`, `inference-worker` | root `Dockerfile`, target `ml` (CPU PyTorch, MobileNetV2 weights included) |

- Every container uses **`imagePullPolicy: Never`**: the cluster never
  downloads an image. Each image must be loaded into Kind first (step 1);
  otherwise the pod reports `ErrImageNeverPull`.
- Both application images run as the non-root user `app` (uid/gid 10001), and
  every application pod sets `runAsNonRoot: true`, `runAsUser: 10001` and
  `runAsGroup: 10001`.
- Each application Deployment sets its own `command`, because the images'
  default commands start the scheduler (`core`) and the API (`ml`).

## Health, shutdown and resources

### Probes

| Workload | Startup | Readiness | Liveness |
|---|---|---|---|
| `api` | `GET /health` on 8000, every 5 s, timeout 3 s, 24 failures (up to 2 min) | `GET /health`, every 10 s, timeout 3 s, 3 failures | `GET /health`, every 20 s, timeout 5 s, 3 failures |
| `inference-worker` | exec `Inference.Health` check, every 10 s, timeout 5 s, 18 failures (up to 3 min) | exec `Inference.Health` check, every 15 s, timeout 5 s, 1 failure | TCP 50051, every 20 s, timeout 3 s, 3 failures |
| `worker-manager` | TCP 50052, every 2 s, timeout 2 s, 15 failures (up to 30 s) | TCP 50052, every 10 s, timeout 3 s, 3 failures | TCP 50052, every 20 s, timeout 3 s, 3 failures |
| `scheduler`, `maintenance` | none | none | none |
| `redis` | `redis-cli ping`, every 3 s, 10 failures (up to 30 s) | `redis-cli ping`, every 10 s, 5 failures | `redis-cli ping`, every 10 s, 5 failures |
| `rabbitmq` | TCP 5672, every 5 s, 30 failures (up to 150 s) | TCP 5672, every 10 s, 3 failures | `rabbitmq-diagnostics -q ping`, every 60 s, timeout 15 s, 3 failures |

- **API `/health`** returns `{"status": "ok"}`. It shows that the HTTP server
  answers, which happens only after the model has loaded (a failed load stops
  the process). It does **not** check Redis or RabbitMQ; those connect on
  first use.
- **Inference worker:** the worker implements its own gRPC method
  `Inference.Health` (service `mlserving.inference.v1.Inference`, defined in
  `proto/inference.proto`), not the standard `grpc.health.v1` service, so
  Kubernetes' built-in gRPC probe cannot call it. The exec probe runs the same
  Python one-liner as the Compose healthcheck and exits 0 only for `SERVING`.
  The worker answers `SERVING` only after the model is loaded and the server
  is bound, and `NOT_SERVING` once shutdown starts, so a draining worker
  becomes NotReady. Readiness affects only the headless Service: schedulers
  follow the Redis registry, where a draining worker reports capacity 0 and is
  skipped. Liveness is a cheap TCP check, so a draining worker is not
  restarted.
- **Redis and RabbitMQ:** Redis uses `redis-cli ping`, like the Compose
  healthcheck. RabbitMQ uses a free TCP check on port 5672 for startup and
  readiness, and `rabbitmq-diagnostics -q ping` only once a minute for
  liveness, because each diagnostics call starts a small Erlang process inside
  the 512 MiB container.
- **WorkerManager:** it has no Health method, so its probes check that the
  gRPC port accepts connections. It also starts while Redis is down (and
  answers heartbeats with `UNAVAILABLE`), so these probes do not check Redis.
- **Scheduler and maintenance have no probes** because they have no health
  endpoint. The scheduler's only port is its metrics endpoint, served from a
  background thread, which would keep answering even if the scheduler were
  stuck. Both keep running through Redis or RabbitMQ outages (they retry), and
  a crash ends the process, after which Kubernetes restarts the container.
  Compose has no healthcheck for them either.

### Graceful shutdown (`terminationGracePeriodSeconds`)

| Workload | Grace | What happens on SIGTERM (from the code) |
|---|---|---|
| `api` | 30 s | Uvicorn stops accepting connections and finishes in-flight requests; the lifespan then closes the Redis and RabbitMQ connections. |
| `inference-worker` | 30 s | `NOT_SERVING`; one heartbeat reports capacity 0 (DRAINING); up to 10 s for in-flight calls; 1 s to stop gRPC; the batcher closes. |
| `scheduler` | 45 s | Stops taking messages; the current job may finish for up to 35 s (result stored, then ACK); otherwise it is cancelled and **not** ACKed, so RabbitMQ redelivers it; 5 s cleanup; connections closed. |
| `worker-manager` | 15 s | Refuses new heartbeats, waits up to 5 s for in-flight ones, stops gRPC, closes Redis. |
| `maintenance` | 15 s | Cancels a running sweep (safe: it is retried later), closes RabbitMQ and Redis. |
| `redis` / `rabbitmq` | 30 s / 60 s | Server shutdown. |

### Requests and limits

| Workload | Requests (memory / CPU) | Limits (memory / CPU) |
|---|---|---|
| `api` | 384Mi / 100m | 768Mi / 1 |
| `inference-worker` (each) | 512Mi / 250m | 1Gi / 2 |
| `scheduler` (each, ×3) | 96Mi / 50m | 256Mi / 500m |
| `worker-manager` | 64Mi / 25m | 128Mi / 250m |
| `maintenance` | 64Mi / 25m | 128Mi / 250m |
| `redis` | 64Mi / 50m | 256Mi / 500m |
| `rabbitmq` | 256Mi / 100m | 512Mi / 1 |

The application limits equal those in Docker Compose. `TORCH_NUM_THREADS` is
`2` in the worker (2-CPU limit) and `1` in the API (1-CPU limit).

**Memory budget (planned, not measured in Kubernetes):** the node offers
3,849Mi to pods. Before the application, about 610Mi was already requested
(system pods, Redis and RabbitMQ). With the application, requests total about
**1,922Mi with one worker (50 %)** and **2,946Mi with three workers (77 %)**,
so all pods fit. Limits are not reserved and add up to more than the node has,
so the pods must stay well below their limits; in Docker Compose (P6) a worker
used about 306–410 MiB.

**Measured in M5B3** (one point in time, after the end-to-end test, with all
9 pods running; observations, not guaranteed requirements): Kind node
container 2.162 GiB of 3.759 GiB (`docker stats`), 1,466 MiB available inside
the node. Per container (`crictl stats` in the node): `api` 448.9 MB,
`inference-worker` 405.3 MB, `rabbitmq` 122.8 MB, `worker-manager` 74.5 MB,
each `scheduler` 42.8–46.1 MB, `maintenance` 35.5 MB, `redis` 11.1 MB.

**Host memory constraint:** this is an 8 GB laptop. The Kind node runs inside
Docker Desktop's WSL VM (about 3.76 GiB). At the M5B3 audits, Windows had only
about 657–891 MiB available. Close memory-heavy Windows programs (a browser,
local database services) before deploying the application, and scale workers
back to one after tests. In M5B3f a second worker took about 410 MB of Windows
memory (775 → 364 MB available), while the node itself still had about
1,180 MiB available: on this laptop the host, not the node, limits scaling.

## 0. Create the Kind cluster (once)

`kind-cluster.yaml` creates a one-node cluster named `ml-serving`. Its single
control-plane node also runs our pods, which keeps memory use low. The node
image is pinned to Kubernetes v1.36.4 by digest (Kind v0.33.0 would otherwise
use v1.37.0), matching the `kubectl` v1.36 that comes with Docker Desktop.
Kustomize is built into `kubectl`.

Requirements: Docker Desktop running, and Kind v0.33.0 on the PATH.

```powershell
kind create cluster --config k8s/kind-cluster.yaml
```

The first run downloads the node image (about 1.3 GB on disk). The command
also adds the `kind-ml-serving` context to `%USERPROFILE%\.kube\config` and
makes it the current `kubectl` context.

The cluster runs as one Docker container, `ml-serving-control-plane`. Only the
Kubernetes API is published, on a random `127.0.0.1` port used by `kubectl`;
no application ports are mapped to Windows (see step 6).

Check the cluster:

```powershell
kind get clusters                  # ml-serving
kubectl config current-context     # kind-ml-serving
kubectl get nodes -o wide          # one node, ml-serving-control-plane: Ready, VERSION v1.36.4
kubectl get pods -A                # kube-system and local-path-storage pods: Running
kubectl get storageclass           # standard (default), provisioner rancher.io/local-path
```

Create the cluster only once. After Docker Desktop or Windows restarts, run
the checks above again to confirm the node is `Ready`. Removing the cluster is
covered in step 7.

## 1. Load the images into Kind

The Kind node cannot see Docker Desktop's images. Create a folder for the
temporary archives first (outside the project):

```powershell
$dir = "$env:TEMP\ml-serving-images"
New-Item -ItemType Directory -Force -Path $dir | Out-Null
```

### Redis and RabbitMQ (done in M5B2)

The manifests use exact version tags. Give the existing local images those
tags (this downloads nothing):

```powershell
# Check the versions first: expect REDIS_VERSION=7.4.12 and RABBITMQ_VERSION=4.4.2
docker image inspect redis:7-alpine --format "{{json .Config.Env}}"
docker image inspect rabbitmq:4-management --format "{{json .Config.Env}}"

docker tag redis:7-alpine redis:7.4.12-alpine
docker tag rabbitmq:4-management rabbitmq:4.4.2-management
```

Then copy them into the cluster. **Use `docker save --platform linux/amd64`
and `kind load image-archive`**, not `kind load docker-image`:

```powershell
docker save --platform linux/amd64 -o "$dir\redis.tar" redis:7.4.12-alpine
kind load image-archive "$dir\redis.tar" --name ml-serving

docker save --platform linux/amd64 -o "$dir\rabbitmq.tar" rabbitmq:4.4.2-management
kind load image-archive "$dir\rabbitmq.tar" --name ml-serving

# Confirm both are inside the node
docker exec ml-serving-control-plane crictl images | Select-String "redis|rabbitmq"
```

Why: Docker Desktop stores images in its containerd image store. The Redis and
RabbitMQ images from Docker Hub are multi-platform, but only their
`linux/amd64` part is downloaded locally. During M5B2, `kind load docker-image`
failed because a content digest referenced by the image (for a platform that
was never downloaded) was unavailable. Saving only the `linux/amd64` platform
to a tar file and loading that file with `kind load image-archive` succeeded.
The tar files are only copies; they can be deleted after loading.

### Application images (done in M5B3b)

The two application images are built locally (`docker build --target core -t
ml-serving-core:m4 .` and `docker build --target ml -t ml-serving-ml:m4 .`)
and contain only `linux/amd64`, so the direct load may work. Both were loaded
and confirmed in the node in M5B3b (`crictl images` lists
`docker.io/library/ml-serving-core:m4`, 71.4MB, and
`docker.io/library/ml-serving-ml:m4`, 368MB). Try the direct load first:

```powershell
kind load docker-image ml-serving-core:m4 --name ml-serving
kind load docker-image ml-serving-ml:m4 --name ml-serving
```

If either fails like the Redis/RabbitMQ load did, use the archive method that
worked in M5B2 (the `ml` image is the large one):

```powershell
docker save --platform linux/amd64 -o "$dir\core.tar" ml-serving-core:m4
kind load image-archive "$dir\core.tar" --name ml-serving

docker save --platform linux/amd64 -o "$dir\ml.tar" ml-serving-ml:m4
kind load image-archive "$dir\ml.tar" --name ml-serving
```

Confirm both are inside the node:

```powershell
docker exec ml-serving-control-plane crictl images | Select-String "ml-serving"
```

## 2. Create the namespace and the Secret

The pods read their credentials from a Secret named `ml-serving-secrets` with
the same three keys as `.env`: `REDIS_PASSWORD`, `RABBITMQ_USER` and
`RABBITMQ_PASSWORD`. Create the namespace first, then the Secret straight from
`.env`, so no value is typed, shown, or saved in the shell history:

```powershell
kubectl apply -f k8s/namespace.yaml
kubectl create secret generic ml-serving-secrets -n ml-serving --from-env-file=.env
```

Notes:

- `--from-env-file` copies **every** key in `.env` into the Secret, and takes
  values literally, so keep values in `.env` unquoted.
- To check the Secret without revealing it, use
  `kubectl describe secret ml-serving-secrets -n ml-serving`: it shows only key
  names and sizes. Don't use `-o yaml` or `-o json`; they print the values
  (base64 is an encoding, not encryption).
- To change the Secret, delete it and create it again. RabbitMQ uses
  `RABBITMQ_USER` and `RABBITMQ_PASSWORD` **only on its first start with an
  empty volume**, so a changed Secret does not change an existing RabbitMQ
  login. Running pods read the Secret only when they start.
- Never commit `.env` or a Secret file. `.env` is ignored by Git.

## 3. Validate the manifests (offline)

These need no cluster:

```powershell
kubectl kustomize k8s/          # prints all 17 resources; fails on errors
```

## 4. Apply the infrastructure

`kustomization.yaml` now lists the application too, so **plain
`kubectl apply -k k8s/` would deploy everything at once**. Until the staged
rollout (step 5) is complete, apply only the infrastructure with a label
selector. The Namespace and both ConfigMaps have no `app.kubernetes.io/name`
label, and `notin` also matches objects without the label, so this selects
exactly the Namespace, both ConfigMaps, and the Redis and RabbitMQ Services
and StatefulSets:

```powershell
$infra = "app.kubernetes.io/name notin (image-data,worker-manager,inference-worker,scheduler,maintenance,api)"

kubectl apply -k k8s/ -l $infra --dry-run=client -o name   # preview: 7 objects, no application
kubectl apply -k k8s/ -l $infra
```

(In M5B2, before the application files existed, this was a plain
`kubectl apply -k k8s/`. Filtering `-k` output with `-l` was used for every
M5B3 stage, but this particular `notin` selector has not been run against
this cluster; check the preview first.)

Inspect:

```powershell
kubectl get pods -n ml-serving -w          # wait until redis-0 and rabbitmq-0 are Running and READY 1/1
kubectl get statefulset,svc,pvc,configmap -n ml-serving
kubectl describe pod rabbitmq-0 -n ml-serving   # events: image, probes, volume problems
kubectl logs redis-0 -n ml-serving
kubectl logs rabbitmq-0 -n ml-serving
```

If the Secret is missing, the pods show `CreateContainerConfigError`. Create
the Secret (step 2) and they start on their own.

Quick checks inside the pods:

```powershell
kubectl exec -n ml-serving redis-0 -- redis-cli ping          # PONG
kubectl exec -n ml-serving rabbitmq-0 -- rabbitmq-diagnostics -q check_port_connectivity
kubectl exec -n ml-serving rabbitmq-0 -- rabbitmqctl -q list_queues name messages
```

The queue list is empty until the application has started once.

### Changing the RabbitMQ configuration

The setting in `rabbitmq-config` is mounted into the pod as a single file with
`subPath`. Kubernetes does **not** update a `subPath` file in a running
container, so after changing it (in `rabbitmq.yaml`, keeping the root
`rabbitmq.conf` in sync) apply it and then restart RabbitMQ so it reads the
new file:

```powershell
kubectl apply -k k8s/ -l $infra      # once the whole application is deployed: kubectl apply -k k8s/
kubectl rollout restart statefulset rabbitmq -n ml-serving
kubectl rollout status statefulset rabbitmq -n ml-serving   # waits until rabbitmq-0 is ready again
```

The restart replaces the pod but keeps its volume, so the application's
durable queues and persistent messages remain. App pods connected to RabbitMQ
lose their connection while it restarts.

## 5. Deploy the application step by step (M5B3)

The application is rolled out one stage at a time, and each stage is checked
before the next. Each stage applies only the objects with the given
`app.kubernetes.io/name` labels, using the same Kustomize output (namespace
and labels) that the final `kubectl apply -k k8s/` will use, so the later full
apply does not change them (apart from resetting replica counts changed by
hand).

- **A label selector applies only what it names.** Run the
  `--dry-run=client -o name` preview first each time and check that it lists
  exactly the expected objects. In M5B3d the shared `image-data` PVC and the
  `maintenance` Deployment were missed this way (see
  [Checks and troubleshooting](#checks-and-troubleshooting)).
- **Replace placeholders with variables.** In PowerShell, `<` is a reserved
  operator, so a command containing a literal placeholder such as `<job_id>`
  fails with "The '<' operator is reserved for future use." The commands
  below store values in variables (`$wid`, `$jobId`) instead.
- Run every command from the project root, after adding Kind and Docker
  Desktop's `kubectl` to the `PATH` if they are not on it already.

| Stage | What | Status |
|---|---|---|
| M5B3a | Write the manifests; validate offline (`kubectl kustomize k8s/`) | Done |
| M5B3b | Load `ml-serving-core:m4` and `ml-serving-ml:m4` into Kind (step 1) | Done |
| M5B3c | WorkerManager, then one inference worker; check its registration | Done |
| M5B3d | `image-data`, three schedulers and maintenance; check the RabbitMQ consumers | Done |
| M5B3e | API; port-forward and run an end-to-end prediction and job | Done |
| M5B3f | Scale workers 1 → 2 → 1; check registration, distribution and graceful draining | Partially done: the second worker became Ready, then was scaled back by the memory safety rule; registration, distribution and draining not verified |
| M5B3g | Final documentation, review, commit and push | Done |

### M5B3c — WorkerManager and one inference worker

```powershell
kubectl apply -k k8s/ -l app.kubernetes.io/name=worker-manager --dry-run=client -o name   # service/worker-manager, deployment.apps/worker-manager
kubectl apply -k k8s/ -l app.kubernetes.io/name=worker-manager
kubectl rollout status deployment/worker-manager -n ml-serving --timeout=90s

kubectl apply -k k8s/ -l app.kubernetes.io/name=inference-worker --dry-run=client -o name   # service/inference-worker, deployment.apps/inference-worker
kubectl apply -k k8s/ -l app.kubernetes.io/name=inference-worker
kubectl rollout status deployment/inference-worker -n ml-serving --timeout=240s   # model load: up to 3 min
```

Check that the worker registered with **its pod IP** (with one worker,
`$wid` holds its single ID):

```powershell
$podIp = kubectl get pods -n ml-serving -l app.kubernetes.io/name=inference-worker -o jsonpath="{.items[0].status.podIP}"
$podIp
$wid = kubectl exec -n ml-serving redis-0 -- redis-cli zrange workers:index 0 -1
$wid
kubectl exec -n ml-serving redis-0 -- redis-cli hgetall "worker:$wid"   # address = "$podIp:50051", capacity 16, active_jobs 0, state active
kubectl logs -n ml-serving deployment/worker-manager --tail=20
kubectl logs -n ml-serving deployment/inference-worker --tail=20
```

`redis-cli` inside `redis-0` logs in through `REDISCLI_AUTH`, so no password
is typed. A worker ID has the form `<pod name>-<pid>-<random>`; in M5B3 the
worker process ran as PID 1, for example
`inference-worker-7bdfdf667f-t6q9j-1-10742444`, registered at
`10.244.0.10:50051`, its pod IP.

### M5B3d — image storage, three schedulers and maintenance

This stage needs **three** components in one selector:

- the PVC `image-data` (its label is `app.kubernetes.io/name=image-data`, not
  `scheduler`), which the scheduler pods mount;
- the schedulers;
- maintenance.

```powershell
$stage = "app.kubernetes.io/name in (image-data,scheduler,maintenance)"
kubectl apply -k k8s/ -l $stage --dry-run=client -o name   # exactly 4: service/scheduler, persistentvolumeclaim/image-data, deployment.apps/maintenance, deployment.apps/scheduler
kubectl apply -k k8s/ -l $stage
kubectl rollout status deployment/scheduler -n ml-serving --timeout=180s
kubectl rollout status deployment/maintenance -n ml-serving --timeout=90s
kubectl get pvc image-data -n ml-serving                    # Bound once a scheduler pod is scheduled
```

If a component was missed, apply it on its own from the same Kustomize
output. This creates only the named object and leaves the Redis and RabbitMQ
volumes alone. In M5B3 the missed PVC and maintenance were added separately
in this way; both carry the Kustomize labels.

```powershell
kubectl apply -k k8s/ -l app.kubernetes.io/name=image-data --dry-run=client -o name    # persistentvolumeclaim/image-data
kubectl apply -k k8s/ -l app.kubernetes.io/name=image-data
kubectl apply -k k8s/ -l app.kubernetes.io/name=maintenance --dry-run=client -o name   # deployment.apps/maintenance
kubectl apply -k k8s/ -l app.kubernetes.io/name=maintenance
```

Pending scheduler pods need no restart: once the PVC exists, Kubernetes
schedules them, the volume is created and bound, and they start.

Check the consumers (each scheduler replica is one consumer), the shared
volume and maintenance:

```powershell
kubectl exec -n ml-serving rabbitmq-0 -- rabbitmqctl -q list_queues name messages consumers   # ml.jobs.image_classification: 3 consumers
kubectl logs -n ml-serving -l app.kubernetes.io/name=scheduler --prefix --tail=5   # each: "Worker consuming from 'ml.jobs.image_classification' (prefetch=1)."
kubectl exec -n ml-serving deploy/scheduler -- sh -c 'id; ls -ldn /data/images'   # uid=10001; drwxrwxrwx
kubectl logs -n ml-serving deployment/maintenance --tail=5   # "Recovery sweep: scanned ..." about once a minute
```

In M5B3, `/data/images` (created by the local-path provisioner) was owned by
root with mode `drwxrwxrwx`, so the pods' user (uid 10001) could write to it;
no permission change was needed.

### M5B3e — API and an end-to-end test

**1. Deploy the API** (terminal 1):

```powershell
kubectl apply -k k8s/ -l app.kubernetes.io/name=api --dry-run=client -o name   # service/api, deployment.apps/api
kubectl apply -k k8s/ -l app.kubernetes.io/name=api
kubectl rollout status deployment/api -n ml-serving --timeout=180s
kubectl logs -n ml-serving deployment/api | Select-String "Uvicorn running"
```

**2. Start the port-forward in a second terminal and leave it running.**
Every `curl.exe` call below goes through it. If that terminal is closed or
Ctrl+C is pressed, the calls fail with "Failed to connect to 127.0.0.1 port
8000". Port 8000 must be free, so the Compose API must not be running.

```powershell
kubectl port-forward -n ml-serving svc/api 8000:8000   # prints "Forwarding from 127.0.0.1:8000 -> 8000"
```

**3. Test the API** (back in terminal 1). Use any JPEG under the 10 MiB upload
limit; the path below is an example:

```powershell
$img = "C:/path/to/image.jpg"

curl.exe -s -w "`nHTTP %{http_code}`n" http://127.0.0.1:8000/health                                    # {"status":"ok"}, HTTP 200
curl.exe -s -w "`nHTTP %{http_code}`n" -F "file=@k8s/README.md;type=image/jpeg" http://127.0.0.1:8000/v1/jobs   # HTTP 400: not a valid image
curl.exe -s -w "`nHTTP %{http_code}`n" -F "file=@k8s/README.md;type=text/plain" http://127.0.0.1:8000/v1/jobs   # HTTP 415: unsupported type
curl.exe -s -w "`nHTTP %{http_code}`n" -F "file=@$img;type=image/jpeg" http://127.0.0.1:8000/v1/predict        # HTTP 200, five predictions
```

The two rejected uploads are refused before anything is stored: no image
file, Redis record or RabbitMQ message is created.

**4. Submit a job and poll it until it finishes** (for up to about 30 s):

```powershell
$resp = curl.exe -s -F "file=@$img;type=image/jpeg" http://127.0.0.1:8000/v1/jobs
$resp                                   # {"job_id":"...","status":"QUEUED","status_url":"/v1/jobs/..."} (HTTP 202)
$jobId = ($resp | ConvertFrom-Json).job_id
$jobId

for ($i = 0; $i -lt 15; $i++) {
    $s = curl.exe -s "http://127.0.0.1:8000/v1/jobs/$jobId" | ConvertFrom-Json
    "$i $($s.status)"
    if ($s.status -in 'COMPLETED', 'FAILED') { break }
    Start-Sleep -Seconds 2
}
curl.exe -s "http://127.0.0.1:8000/v1/jobs/$jobId"   # status COMPLETED, five predictions, error null
```

**5. Verify the job inside the cluster** (read-only):

```powershell
kubectl exec -n ml-serving redis-0 -- redis-cli hgetall "job:$jobId"                          # status COMPLETED, attempts 1
kubectl exec -n ml-serving rabbitmq-0 -- rabbitmqctl -q list_queues name messages consumers   # 0 messages everywhere; main queue: 3 consumers
kubectl logs -n ml-serving -l app.kubernetes.io/name=scheduler --prefix --tail=50 | Select-String $jobId   # "attempt 1/3 started", then "completed"
kubectl exec -n ml-serving deploy/inference-worker -- python -c "import urllib.request as u; print(u.urlopen('http://127.0.0.1:9100/metrics').read().decode())" | Select-String "ml_inference_requests_total"   # {code="OK"} counts successful Predict calls
$wid = kubectl exec -n ml-serving redis-0 -- redis-cli zrange workers:index 0 -1
kubectl exec -n ml-serving redis-0 -- redis-cli hmget "worker:$wid" active_jobs state        # 0, active
kubectl exec -n ml-serving deploy/api -- ls -la /data/images                                  # the job's <job_id>.jpg is gone
kubectl get pods -n ml-serving                                                                # all Running, 0 restarts
```

The inference worker logs nothing for a successful `Predict`, so the
`ml_inference_requests_total` metric shows that it served the call. Its
counter covers every `Predict` since the worker started, so note the value
before a test and compare it afterwards.

**6. Stop the port-forward** with Ctrl+C in terminal 2 when you are done. This
does not change the cluster.

### M5B3f — manual worker scaling (without KEDA)

These commands are from before KEDA. While the KEDA objects from step 8
exist, the HPA (or, when paused, KEDA itself) owns the worker count and
can override a manual `kubectl scale`. To scale by hand again, first remove
the autoscaling objects with `kubectl delete -k k8s/autoscaling/` (step 7).

The test scales to **2** workers rather than 3, because each worker needs
about 400 MB more. Check memory first and keep checking it while the second
worker starts. In the attempt below, a 400 MB Windows threshold was used and
reached (see [M5B3f scaling attempt](#m5b3f-scaling-attempt-partially-completed)):

```powershell
(Get-Counter '\Memory\Available MBytes').CounterSamples.CookedValue   # Windows available MB
docker exec ml-serving-control-plane free -m                          # "available" column inside the node

kubectl scale deployment inference-worker -n ml-serving --replicas=2
kubectl rollout status deployment inference-worker -n ml-serving --timeout=240s
kubectl get pods -n ml-serving -l app.kubernetes.io/name=inference-worker -o wide   # two different pod IPs
kubectl exec -n ml-serving redis-0 -- redis-cli zrange workers:index 0 -1          # two worker IDs

# submit several jobs (M5B3e), then see which workers served them: workers log
# nothing for a successful Predict, so compare each worker pod's
# ml_inference_requests_total{code="OK"} metric (M5B3e step 5) before and after
kubectl logs -n ml-serving -l app.kubernetes.io/name=inference-worker --prefix --tail=30   # startup, heartbeat and error messages only

kubectl scale deployment inference-worker -n ml-serving --replicas=1
kubectl get pods -n ml-serving -l app.kubernetes.io/name=inference-worker -w        # removed pods: Terminating, then gone
```

Watch `kubectl get pods`, as above, to see the removed workers drain. In the
registry their records report capacity 0 (DRAINING) and then expire. Note
that re-applying the manifests resets the worker count to the manifest's
`replicas: 1`.

### After all stages

Once every component is deployed, `kubectl apply -k k8s/` applies all 17
resources and is the normal way to apply later changes. Its preview is
`kubectl diff -k k8s/`. It sets the `inference-worker` count back to the
manifest's `replicas: 1`; if the KEDA ScaledObject is active (step 8), its HPA
then adjusts the count again on its next check.

## 6. Reach the services from Windows (optional)

Nothing is published to Windows. Forward a local port only while you need it
(press Ctrl+C to stop). The Redis and RabbitMQ ports below differ from
Compose's, so they also work while the Compose Redis and RabbitMQ are running:

```powershell
kubectl port-forward -n ml-serving svc/api 8000:8000              # API at http://127.0.0.1:8000
kubectl port-forward -n ml-serving pod/rabbitmq-0 15673:15672     # management UI at http://127.0.0.1:15673
kubectl port-forward -n ml-serving pod/redis-0 16379:6379
```

## 7. Remove resources safely

Pick the smallest step that does what you need. All of these **change the
cluster**:

| Goal | Command | Data |
|---|---|---|
| Pause worker autoscaling (keep 1 worker) | `kubectl annotate scaledobject inference-worker -n ml-serving autoscaling.keda.sh/paused-replicas="1" --overwrite` (step 8.3) | Kept |
| Remove the autoscaling objects | `kubectl delete -k k8s/autoscaling/` (removes the ScaledObject, its HPA and the TriggerAuthentication; the worker keeps its current count) | Kept |
| Uninstall KEDA (after the row above) | `kubectl delete -f $manifest` with the same file used to install it (step 8.1) | KEDA's namespace `keda` and its CRDs are deleted; nothing in `ml-serving` |
| Stop the application pods for now | `kubectl scale deployment api scheduler maintenance inference-worker worker-manager -n ml-serving --replicas=0` (start again with `--replicas=1`, and `--replicas=3` for `scheduler`). If the autoscaling objects exist, remove them first (second row), otherwise KEDA can set the worker count back to 1 | Kept |
| Stop Redis and RabbitMQ for now (after the application) | `kubectl scale statefulset redis rabbitmq -n ml-serving --replicas=0` (start again with `--replicas=1`) | Kept |
| Remove the application only | `kubectl delete -k k8s/ -l "app.kubernetes.io/name in (worker-manager,inference-worker,scheduler,maintenance,api)"` | Kept: Redis, RabbitMQ and the `image-data` claim stay |
| Remove the StatefulSets | `kubectl delete statefulset redis rabbitmq -n ml-serving` | Kept: the volumes `data-redis-0` and `data-rabbitmq-0` stay and are reused when step 4 is applied again |
| Remove everything in the project | `kubectl delete -k k8s/` | **Deleted**: this deletes the namespace, and with it the Secret and all volumes, including `image-data` |
| Remove the whole cluster | `kind delete cluster --name ml-serving` | **Deleted**: all Kubernetes data in the cluster, including every namespace, Secret and volume (PVC) |

Deleting the cluster is **not** part of normal development. The cluster can
stay in place between sessions. To free memory, stop the pods with the first
two rows instead (the node itself keeps using about 0.5 GB). Delete the
cluster only when you deliberately want to start from scratch, and then
recreate it with step 0. The Docker Compose volumes are not affected.

## 8. Autoscale the inference workers with KEDA (M5B4)

[KEDA](https://keda.sh/) (Kubernetes Event-driven Autoscaling) adds the
missing link between the job queue and the worker count. Only the
**inference workers** are autoscaled; the schedulers stay at a fixed 3.

```mermaid
flowchart LR
    rabbit[("rabbitmq-0<br/>ml.jobs.image_classification")] -->|"AMQP: ready message count, every 5 s"| op["keda-operator<br/>(namespace keda)"]
    op -->|"external metric"| ms["keda-metrics-apiserver"]
    ms -->|"external.metrics.k8s.io"| hpa["HPA keda-hpa-inference-worker<br/>(created by KEDA)"]
    hpa -->|"replicas 1 to 2"| dep["Deployment inference-worker"]
```

1. The **KEDA operator** connects to RabbitMQ over AMQP, with the user name
   and password from the existing Secret `ml-serving-secrets` (through the
   TriggerAuthentication `rabbitmq-auth`), and reads how many messages are
   **ready** (waiting) in `ml.jobs.image_classification`. Messages that the
   three schedulers have taken but not yet ACKed (at most 3, prefetch 1) are
   not counted.
2. The **KEDA metrics server** offers this number to Kubernetes as the
   external metric `s0-rabbitmq-ml-jobs-image_classification`.
3. The **HPA** `keda-hpa-inference-worker`, created and owned by KEDA, sets
   the Deployment's replica count to `ceil(ready messages / 5)`, kept between
   1 and 2: up to 5 waiting messages keep 1 worker, 6 or more ask for 2.
4. New workers register through their heartbeats as usual, and the
   schedulers' worker selection (Redis registry) starts using them. KEDA does
   not talk to the workers, the schedulers or Redis.

| Setting (`autoscaling/inference-worker-scaler.yaml`) | Value | Why |
|---|---|---|
| `minReplicaCount` | 1 | Never zero: a new worker needs about 35 s to load the model |
| `maxReplicaCount` | 2 | The most this 8 GB laptop can hold (M5B3f); a host-memory limit, not a Kubernetes one |
| `pollingInterval` | 5 s | KEDA checks the queue every 5 s (default 30 s) |
| Trigger | `rabbitmq`, `protocol: amqp`, `mode: QueueLength`, `value: "5"` | Target of 5 ready messages per worker |
| Queue / host | `ml.jobs.image_classification` at `amqp://rabbitmq.ml-serving.svc.cluster.local:5672/` (vhost `/`) | No credentials in the URL; they come from `rabbitmq-auth` |
| Scale-down `stabilizationWindowSeconds` | 60 s | The HPA scales down only after its recommendation has stayed low for 60 s (HPA default 300 s). This is a minimum wait, not an exact removal time (see below) |
| Annotation `autoscaling.keda.sh/paused-replicas` | `"1"` | The file is **paused** at 1 worker; see 8.3 |

Rules while the autoscaling objects exist:

- **The HPA owns the `inference-worker` replica count.** Do not use
  `kubectl scale` on it; KEDA's HPA would undo it. Pause the ScaledObject
  (8.3) to hold it at 1, or remove the autoscaling objects (step 7) to scale
  by hand.
- **Re-applying `k8s/autoscaling/` pauses autoscaling again**, because the
  file contains the pause annotation. Apply it only when you want the
  paused state.
- **`kubectl apply -k k8s/`** sets the worker back to the manifest's
  `replicas: 1`; an active HPA then adjusts it again.
- Running 2 workers needs about 400 MB more host memory (M5B3f). KEDA can
  ask for a second worker, but it cannot create the memory for it.
- **Scale-down timing is not exact.** The 60 s window does not mean the
  second worker disappears exactly 60 s after the queue empties. The
  recommendation falls to 1 as soon as 5 or fewer messages are ready, which
  can be before the queue is empty. The HPA then needs 60 s of low
  recommendations, and acts only at its next periodic check. After that the
  worker pod shuts down gracefully (up to its 30 s termination grace period;
  see [Health, shutdown and resources](#health-shutdown-and-resources)),
  and its registry record drains and then expires. Expect the removal some
  time after the 60 s, not at a fixed moment.

### 8.1 Install KEDA (once)

KEDA **v2.21.2**, "core" variant (no admission webhooks), from the official
release file. KEDA 2.21 supports Kubernetes 1.34–1.36; this cluster runs
v1.36.4. Download it to a folder outside the project and check its SHA-256
before applying:

```powershell
$kedaDir  = "$env:TEMP\keda-2.21.2"
New-Item -ItemType Directory -Force -Path $kedaDir | Out-Null
$manifest = "$kedaDir\keda-2.21.2-core.yaml"
curl.exe -fsSL -o $manifest https://github.com/kedacore/keda/releases/download/v2.21.2/keda-2.21.2-core.yaml
(Get-FileHash -Algorithm SHA256 -Path $manifest).Hash.ToLower()
# must be exactly: b012c7786cf7800800de03aacd4b76615ca8c3bd08e12ba7d0f52040982ae57c

kubectl apply --server-side --dry-run=client -f $manifest -o name   # preview
kubectl apply --server-side -f $manifest                             # changes the cluster
kubectl get pods -n keda -w            # wait until keda-operator and keda-metrics-apiserver are 1/1
```

`--server-side` is needed because KEDA's CRDs are too large for a normal
`kubectl apply`. The file creates the namespace `keda`, 6 CRDs (including
`scaledobjects.keda.sh` and `triggerauthentications.keda.sh`), the
Deployments `keda-operator` and `keda-metrics-apiserver`, and the APIService
`v1beta1.external.metrics.k8s.io`. The node pulls the images
`ghcr.io/kedacore/keda:2.21.2` and `ghcr.io/kedacore/keda-metrics-apiserver:2.21.2`
from the internet. They use `imagePullPolicy: Always`, so a restarted KEDA
pod needs internet access again.

Check it (read-only):

```powershell
kubectl get deploy -n keda                                   # both 1/1
kubectl get crd | Select-String "keda"                       # 6 CRDs
kubectl get apiservice v1beta1.external.metrics.k8s.io       # AVAILABLE True
kubectl get --raw /apis/external.metrics.k8s.io/v1beta1      # JSON with "groupVersion":"external.metrics.k8s.io/v1beta1"
```

KEDA's operator needs to read the Secret `ml-serving-secrets`. Its built-in
permissions allow that (`kubectl auth can-i get secrets -n ml-serving
--as=system:serviceaccount:keda:keda-operator` answers `yes`). The RabbitMQ
password must contain no special characters for KEDA's AMQP connection
string; the current one passes this check.

### 8.2 Apply the autoscaling objects (paused)

```powershell
kubectl kustomize k8s/autoscaling/                               # offline: 2 objects
kubectl apply -k k8s/autoscaling/ --dry-run=server -o name       # preview, checked by the cluster
kubectl apply -k k8s/autoscaling/                                # changes the cluster
kubectl get scaledobject,triggerauthentication -n ml-serving
kubectl get hpa -n ml-serving                                    # paused: No resources found
```

Because of the pause annotation, the ScaledObject reports `Paused=True`
(reason `ScaledObjectPaused`), the worker stays at 1, **no HPA is created**
and KEDA does not connect to RabbitMQ.

### 8.3 Unpause and pause again

Unpause (start autoscaling):

```powershell
kubectl annotate scaledobject inference-worker -n ml-serving autoscaling.keda.sh/paused-replicas-
```

Pause again at 1 worker (also the emergency brake, for example when memory
runs low):

```powershell
kubectl annotate scaledobject inference-worker -n ml-serving autoscaling.keda.sh/paused-replicas="1" --overwrite
```

Check the state (read-only):

```powershell
kubectl get scaledobject inference-worker -n ml-serving          # READY, ACTIVE, PAUSED columns
kubectl get hpa -n ml-serving                                    # active: keda-hpa-inference-worker, TARGETS 0/5 (avg) on an empty queue
kubectl get --raw "/apis/external.metrics.k8s.io/v1beta1/namespaces/ml-serving/s0-rabbitmq-ml-jobs-image_classification?labelSelector=scaledobject.keda.sh%2Fname%3Dinference-worker"
kubectl exec -n ml-serving rabbitmq-0 -- rabbitmqctl -q list_queues name messages_ready messages_unacknowledged consumers
kubectl exec -n ml-serving rabbitmq-0 -- rabbitmqctl -q list_connections peer_host state   # active: one extra connection from the keda-operator pod IP
kubectl get deployment inference-worker -n ml-serving
```

`kubectl diff -k k8s/autoscaling/` shows whether the live ScaledObject differs
from the file; while unpaused, it shows only the pause annotation being added.
Do not apply it unless you want to pause.

### 8.4 Controlled backlog test (M5B4d)

This test **has not been run in this laptop cluster**: Windows available
memory stayed between about 750 and 900 MB, below the start gate. The same
sequence is automated in the manual workflow
`.github/workflows/m5-kind-autoscaling-demo.yml`, which ran it in a
throwaway Kind cluster on a GitHub-hosted runner and passed (run
`52141151242`; see [M5B4d](#m5b4d--passed-on-a-github-hosted-runner)). The
manual steps below are kept for running it on a cluster with enough memory.

**Start gates:** Windows available ≥ **1,100 MB** and node available ≥
**1,000 MiB**; all 9 application pods Running; the ScaledObject unpaused with
its HPA at 1 worker and metric 0.

**Safety rule during the test:** if Windows available memory falls below
400 MB or the node's below 500 MiB, pause the ScaledObject at 1 (8.3) and
scale the schedulers back to 3 at once.

Planned sequence:

1. Record the baseline: each worker's `ml_inference_requests_total{code="OK"}`
   (port 9100), the queues, the worker registry and memory.
2. Scale the **schedulers** (not the workers) to 0, so that the jobs wait in
   the queue as ready messages:
   `kubectl scale deployment scheduler -n ml-serving --replicas=0`.
3. Submit **20** jobs through the API port-forward. 20 ready messages is
   above 5, so the HPA should ask for 2 workers. Once the API image contains
   the M3R rate limiter, all 20 requests share one bucket of 10 tokens: pace
   the submissions (at most 2 per second, for example 600 ms apart) or the
   requests after the tenth get HTTP 429. Turning the limit off for the test
   (`RATE_LIMIT_ENABLED=false` on the `api` Deployment) is a manifest change
   that needs its own approval.
4. Wait (up to about 150 s) until 2 workers are Ready and both appear as
   `active` in the Redis worker registry.
5. Scale the schedulers back to 3:
   `kubectl scale deployment scheduler -n ml-serving --replicas=3`. Keep the
   pause in steps 2–5 well under 300 s, because maintenance treats a job
   that stays `QUEUED` for 300 s as stale and republishes it.
6. Expected results: all 20 jobs `COMPLETED` with `attempts` 1; the main,
   delay and dead letter queues empty; the job images deleted from
   `/data/images`; the per-worker counter increases show how the jobs were
   split (reported as measured, even if uneven).
7. Watch the scale-down: once the queue stays low, the HPA should return to
   1 worker some time after its 60 s window (not exactly 60 s after the
   queue empties: HPA checks and the worker's graceful shutdown add time,
   see the rules above), and the removed worker's registry record should
   drain (capacity 0) and expire. Record the observed timing.
8. Submit one more job and check it completes with 1 worker.
9. **Pause the ScaledObject at 1 again** (8.3) and check that
   `kubectl diff -k k8s/autoscaling/` is empty, so the cluster matches the
   committed file.

### 8.5 Remove autoscaling or KEDA

See step 7. The order matters: **first** remove the autoscaling objects
(`kubectl delete -k k8s/autoscaling/`), **then** uninstall KEDA
(`kubectl delete -f $manifest`, the same file as in 8.1). The ScaledObject
has a finalizer that the KEDA operator removes; if KEDA is deleted first,
deleting the ScaledObject can hang. Neither step deletes anything in Redis,
RabbitMQ or the volumes.

## Checks and troubleshooting

**Read-only** (these only inspect the cluster):

```powershell
kubectl get pods -n ml-serving -o wide                       # status, restarts, pod IPs
kubectl get deployment,statefulset -n ml-serving             # READY counts
kubectl get svc,endpointslices -n ml-serving                 # Services and the pod IPs behind them
kubectl get pvc -n ml-serving                                # Bound / Pending
kubectl get events -n ml-serving --sort-by=.lastTimestamp    # recent events, including probe failures
kubectl get events -n ml-serving --field-selector type=Warning
$pod = "api-869947d6df-jwxdd"                                # a NAME from kubectl get pods
kubectl describe pod $pod -n ml-serving                      # probes, last state (e.g. OOMKilled), events
kubectl logs -n ml-serving $pod                              # add --previous after a restart
kubectl logs -n ml-serving -l app.kubernetes.io/name=scheduler --prefix --tail=20   # all scheduler replicas
kubectl get all -n ml-serving -l app.kubernetes.io/part-of=ml-serving
kubectl kustomize k8s/                                       # offline render
docker stats --no-stream ml-serving-control-plane            # node memory and CPU
```

**Changes the cluster:** `kubectl apply`, `kubectl create`, `kubectl scale`,
`kubectl rollout restart`, `kubectl delete`, `kubectl annotate` and
`kind load …`. Each is listed in the steps above together with its effect.

| Symptom | Likely cause | What to check |
|---|---|---|
| `ErrImageNeverPull` | The image is not loaded into Kind | `crictl images` in the node (step 1) |
| `CreateContainerConfigError` | `ml-serving-secrets` is missing or lacks a key | `kubectl describe secret ml-serving-secrets -n ml-serving` (key names only) |
| **Scheduler pods `Pending`**, event `persistentvolumeclaim "image-data" not found` (seen in M5B3d) | The PVC was not applied: the label selector did not include the PVC. | `kubectl get pvc -n ml-serving`; apply only the PVC with `kubectl apply -k k8s/ -l app.kubernetes.io/name=image-data` (M5B3d). The pods then start on their own; Redis and RabbitMQ volumes are not affected |
| **No `maintenance` Deployment** after M5B3d (seen in M5B3e audit) | Same cause: the selector did not include `maintenance` | `kubectl get deployment -n ml-serving`; apply it with `-l app.kubernetes.io/name=maintenance` (M5B3d). Without it, jobs still run, but lost jobs are not recovered |
| `The '<' operator is reserved for future use.` | A placeholder such as `<job_id>` was typed literally in PowerShell | Use the variables in step 5 (`$wid`, `$jobId`) |
| `curl: (7) Failed to connect to 127.0.0.1 port 8000` (with `-s`, `curl.exe` prints nothing and `HTTP 000`) | The port-forward is not running (terminal closed or Ctrl+C) | Start `kubectl port-forward -n ml-serving svc/api 8000:8000` again in a separate terminal and leave it open |
| `CrashLoopBackOff` with a setting error at startup | A setting has an invalid value | `kubectl logs --previous`; check `enableServiceLinks: false` is present |
| `image-data` stays `Pending` | No pod using it has been scheduled yet (`WaitForFirstConsumer`) | Normal until `api` or `scheduler` runs |
| Worker not Ready for minutes | Model loading is slow or failing | `kubectl describe pod` (startup probe events) and the worker log |
| `OOMKilled` in `describe pod` | The container hit its memory limit | Node memory with `docker stats`; reduce worker replicas |
| Jobs stay `QUEUED` | No HEALTHY worker in the registry, or no scheduler consumers | `zrange workers:index`, `list_queues … consumers`, scheduler logs |
| A manual `kubectl scale deployment inference-worker` is undone | The KEDA ScaledObject owns the worker count (step 8) | `kubectl get scaledobject,hpa -n ml-serving`; pause it or remove `k8s/autoscaling/` first (step 7) |
| No HPA after applying `k8s/autoscaling/` | The ScaledObject is paused (the file contains the pause annotation) | `kubectl get scaledobject inference-worker -n ml-serving` (PAUSED column); unpause with step 8.3 |
| `no matches for kind "ScaledObject"` | KEDA is not installed | Install it first (step 8.1) |

## M5B2 deployment status and verification

Recorded on 2026-12-25. This covers the **infrastructure only** (Redis and
RabbitMQ), before the application was deployed; for the application see
[M5B3 deployment status and
verification](#m5b3-deployment-status-and-verification).

### What was deployed

| Item | Result |
|---|---|
| Cluster | Kind cluster `ml-serving`, Kubernetes v1.36.4, one control-plane node `ml-serving-control-plane` |
| Images | `redis:7.4.12-alpine` and `rabbitmq:4.4.2-management`, loaded with `kind load image-archive` (step 1) |
| Workloads | StatefulSets `redis` and `rabbitmq`; pods `redis-0` and `rabbitmq-0` both `1/1` Ready, Running, 0 restarts |
| Volumes | PVCs `data-redis-0` and `data-rabbitmq-0`: `Bound`, 1Gi each, StorageClass `standard` |
| Services | `redis` (6379) and `rabbitmq` (5672, 15672, 15692): headless, internal to the cluster; nothing published to Windows |
| Secret | `ml-serving-secrets`, created from `.env` (step 2), with the keys `REDIS_PASSWORD`, `RABBITMQ_USER` and `RABBITMQ_PASSWORD` |
| ConfigMaps | `ml-serving-config` and `rabbitmq-config` |

### Health checks

| Check | Result |
|---|---|
| Redis `redis-cli ping` (authenticated through `REDISCLI_AUTH` from the Secret) | `PONG` |
| RabbitMQ `rabbitmq-diagnostics -q check_port_connectivity` | Passed on ports 5672, 15672, 15692 and 25672 |
| RabbitMQ `rabbitmqctl -q list_queues name messages` | Empty, as expected: the application declares its queues when it first connects, and it is not deployed yet |
| Final status | Both pods Running and Ready, no container restarts |

One `Warning` event was recorded for `rabbitmq-0` during its first start:
`Startup probe failed: ... connection refused` on port 5672. RabbitMQ was still
booting; the startup probe allows up to 150 s for this. The pod then became
Ready and passed the connectivity check. It is a historical startup event, not
an ongoing problem.

### Resource observation

Point-in-time measurements taken after the deployment. They are observations,
not guaranteed resource requirements:

| Measurement | Value |
|---|---|
| Kind node container (`docker stats`) | 957.3 MiB of 3.759 GiB |
| Node available memory | 2.3 GiB |
| Kind node CPU | 53.16% at the moment of measurement |

### Repeat the checks

```powershell
kubectl get statefulset,pods -n ml-serving            # 1/1 READY, 0 RESTARTS
kubectl get pvc -n ml-serving                         # Bound, 1Gi, standard
kubectl get svc,configmap -n ml-serving
kubectl describe secret ml-serving-secrets -n ml-serving   # key names and sizes only, never values

kubectl exec -n ml-serving redis-0 -- redis-cli ping                                    # PONG
kubectl exec -n ml-serving rabbitmq-0 -- rabbitmq-diagnostics -q check_port_connectivity
kubectl exec -n ml-serving rabbitmq-0 -- rabbitmqctl -q list_queues name messages

kubectl get events -n ml-serving --field-selector type=Warning
docker stats --no-stream ml-serving-control-plane
```

## M5B3 deployment status and verification

Recorded on 2026-12-25, in the Kind cluster `ml-serving`, namespace
`ml-serving`, with the staged rollout of step 5 (M5B3b–e).

### What was deployed

| Workload | Ready | Notes |
|---|---|---|
| `redis` (StatefulSet) | 1/1 | From M5B2 |
| `rabbitmq` (StatefulSet) | 1/1 | From M5B2 |
| `worker-manager` | 1/1 | |
| `inference-worker` | 1/1 | Registered in the Redis registry at its pod IP, port 50051 |
| `scheduler` | 3/3 | Three consumers on `ml.jobs.image_classification` |
| `maintenance` | 1/1 | Deployed separately after M5B3d (see step 5); recovery sweeps logged about once a minute |
| `api` | 1/1 | |
| PVC `image-data` | Bound | 1Gi, RWO, `standard`; mounted at `/data/images` by `api` and the schedulers |

All 9 pods were Running with **0 restarts**. The PVCs `data-redis-0` and
`data-rabbitmq-0` stayed Bound.

### End-to-end results (M5B3e)

| Check | Result |
|---|---|
| `GET /health` | HTTP 200 |
| `POST /v1/jobs` with invalid image content | HTTP 400 |
| `POST /v1/jobs` with an unsupported media type | HTTP 415 |
| `POST /v1/predict` (synchronous, in the API pod) | HTTP 200, five predictions |
| `POST /v1/jobs` | HTTP 202; the job reached `COMPLETED` |
| Redis record `job:<job_id>` | `COMPLETED`, `attempts` 1 |
| RabbitMQ | Queues drained; the main queue had 3 consumers |
| Scheduler logs | The job's start and completion were logged |
| Inference worker metric | `ml_inference_requests_total{code="OK"} 1.0` |
| Worker registry after the job | `active_jobs` 0, `state` active |
| Shared image | The job's file in `/data/images` was deleted after processing |

This confirms the whole path: API → shared volume, Redis and RabbitMQ →
scheduler → gRPC `Predict` on the worker's pod IP → result in Redis → image
deleted → message ACKed.

### Problems found during the rollout

- **M5B3d:** the scheduler pods stayed `Pending` with
  `persistentvolumeclaim "image-data" not found`. The selector that was
  applied did not include the PVC. Applying only the PVC fixed it, and the
  pods then started without a restart.
- **M5B3d:** `maintenance` was likewise not deployed (found in the M5B3e
  audit) and was applied separately.
- See [Checks and troubleshooting](#checks-and-troubleshooting) for both.

Memory measurements are in [Requests and limits](#requests-and-limits).

### M5B3f scaling attempt (partially completed)

The planned test was 1 → 2 → 1 workers: check that both register, send 10
jobs and compare each worker's `ml_inference_requests_total{code="OK"}`, then
scale back and watch the removed worker drain. The safety rule was: if Windows
available memory falls below 400 MB (or the node's below 500 MiB), or a worker
is OOMKilled or the rollout fails, scale back to 1 at once.

| Point | Workers Ready | Windows available | Node available (`free -m`) |
|---|---|---|---|
| Before scaling | 1/1 | 775 MB | 1,411 MiB |
| About 12 s after `--replicas=2` | 1/2 | 771 MB | 1,326 MiB |
| About 23 s | 1/2 | 462 MB | 1,178 MiB |
| About 35 s | 2/2 | **364 MB** | 1,184 MiB |
| Under a minute after scaling back to 1 | 1/1 | 554 MB (recovering) | 1,432 MiB |

What happened:

- The second worker pod became Ready after about 35 seconds. It had its own
  pod IP (10.244.0.17; the original worker is 10.244.0.10). It had no
  OOMKill and no restart; one startup probe failed while the model was still
  loading, which is expected.
- Windows available memory then fell to 364 MB, below the 400 MB limit, so
  the deployment was scaled back to 1 immediately.
- Afterwards: 1/1 worker Ready, all 9 pods Running with 0 restarts, the Redis
  worker registry back to one active worker (capacity 16, active jobs 0), and
  all RabbitMQ queues empty with 3 consumers on the main queue.

**Not verified:**

- the second worker's Redis registration (the registry was not read while two
  workers were running);
- job distribution across two workers (no jobs were submitted);
- the removed worker's graceful drain in the cluster (its record was already
  gone at the first check after scaling back).

**Why it stopped:** the limit is this 8 GB host, not Kubernetes. The node
still had about 1,180 MiB available, but the Kind node runs inside Docker
Desktop's WSL VM, which took about 410 MB more from Windows for the second
worker. Nothing in the attempt showed a Kubernetes or application failure.
Multi-worker behaviour was verified earlier only in Docker Compose (P6, see
[docs/DOCKER.md](../docs/DOCKER.md)), not in this cluster.

## M5B4 autoscaling status and verification

M5B4a–c were recorded on 2026-12-25 in the same cluster, with step 8. Memory
readings are single points in time. M5B4d ran on 2026-12-27 on a
GitHub-hosted runner, not in this cluster.

| Stage | What was done | Status |
|---|---|---|
| M5B4a | Install KEDA v2.21.2 core (8.1) | Done |
| M5B4b | Apply `k8s/autoscaling/` paused (8.2) | Done |
| M5B4c | Unpause with an empty queue; check the RabbitMQ connection, HPA and metric (8.3) | Done |
| M5B4d | Controlled backlog test: scale 1 → 2 → 1 automatically (8.4) | **Passed on a GitHub-hosted runner** (run `52141151242`, all 12 checks); not run in this cluster (memory gate not met) |
| M5B4e | Documentation, review, commit and push | Done (`d34f932`) |

### M5B4a — KEDA installation

| Check | Result |
|---|---|
| Release file | SHA-256 matched `b012c7786cf7800800de03aacd4b76615ca8c3bd08e12ba7d0f52040982ae57c` before applying |
| `kubectl apply --server-side` | Succeeded; 23 objects |
| Image pulls by the node | `keda` about 31 s, `keda-metrics-apiserver` about 62 s |
| Deployments | `keda-operator` and `keda-metrics-apiserver` 1/1, about 3 minutes after the apply |
| CRDs / APIService | All 6 KEDA CRDs present; `v1beta1.external.metrics.k8s.io` Available; the raw external metrics API answered |
| Memory used by KEDA | About 63 MB in total (operator about 30 MB, metrics server about 33 MB) |
| Memory during the install | Windows 752–866 MB, node 1,352–1,432 MiB; no safety limit reached |

`keda-operator` **restarted twice during the installation** and not again
afterwards (a later read-only stability check still showed 2). The previous
container's log for the second restart shows that it lost its leader-election
lease (`context deadline exceeded`) while the node was still pulling the
metrics server image; its probes timed out at the same time. The cause of the
first restart was not captured. `keda-metrics-apiserver` had 0 restarts. The
log message `Webhook "keda-admission" not found` is expected for the core
variant, which has no admission webhooks.

### M5B4b — autoscaling objects applied, paused

| Check | Result |
|---|---|
| Preview / apply | Exactly 2 objects: `triggerauthentication.keda.sh/rabbitmq-auth` and `scaledobject.keda.sh/inference-worker`, both created |
| ScaledObject | `Paused=True` (`ScaledObjectPaused`), `Ready=True`, paused replica count 1 |
| HPA | None (expected while paused) |
| RabbitMQ | No connection from KEDA; only the three schedulers and the API were connected |
| Worker | `inference-worker` 1/1 |
| Memory | Windows 803 MB, node 1,372 MiB |

### M5B4c — activation with an empty queue

The pause annotation was removed with the command in 8.3, with the main queue
empty (0 ready, 0 unacknowledged):

| Check | Result |
|---|---|
| HPA | `keda-hpa-inference-worker` appeared about 3 s later, first `<unknown>/5`, then `0/5 (avg)` within about 24 s; min 1, max 2; scale-down window 60 s |
| HPA conditions | `AbleToScale` True; `ScalingActive` True (`ValidMetricFound`); `ScalingLimited` True (`TooFewReplicas`: already at the minimum) |
| ScaledObject | `Ready=True`, `Active=False` (`ScalerNotActive`: empty queue), `Paused=False`, HPA name `keda-hpa-inference-worker` |
| External metric | `s0-rabbitmq-ml-jobs-image_classification` = `0` |
| RabbitMQ authentication | A new AMQP connection from the KEDA operator pod, state `running`; no authentication errors; event `KEDAScalersStarted` |
| Worker | Stayed 1/1 (no scale-up, as expected with 0 messages) |
| Application | All 9 pods Running and healthy; `keda-operator` still at 2 restarts |
| Memory | Windows 787–882 MB during a 90 s watch, 840 MB at the end; node 1,332–1,411 MiB, 1,404 MiB at the end |

After M5B4c the ScaledObject was **left unpaused** (active). The committed
file still contains the pause annotation (decision for M5B4: the file stays
paused by default, and unpausing is a separate, deliberate command), so
`kubectl diff -k k8s/autoscaling/` shows only that annotation.

### M5B4d — passed on a GitHub-hosted runner

**In this cluster the test was not started.** The controlled backlog test
(8.4) needs Windows available memory of at least 1,100 MB at the start,
because a second worker took about 410 MB of Windows memory in M5B3f. The
readings stayed between about 750 and 900 MB.

**On a GitHub-hosted runner it passed.** The manual workflow
`.github/workflows/m5-kind-autoscaling-demo.yml` runs the steps of 8.4 in a
throwaway Kind cluster, which it creates from `kind-cluster.yaml` and deletes
at the end. It builds both images from a pinned application commit, deploys
these manifests unchanged, installs KEDA from the official release file and
drives the committed ScaledObject. Run `52141151242` on 2026-12-27
(artifact `m5-kind-autoscaling-demo-52141151242`) passed all 12 checks:

| Check | Result |
|---|---|
| Commits | Workflow commit `8e35066e94f75e8486902f5d7408e35d2f4b485b`; application commit tested `ab43fe48f4467fac6f8dd5d09f255843417d87d5`, from which both images were built |
| RESOURCES | `ubuntu-24.04` runner: 4 CPUs, 15 GiB memory, 85 GiB free disk |
| CLUSTER | Kind v0.33.0, one node `ml-serving-control-plane` Ready, Kubernetes v1.36.4 |
| IMAGES | `core` and `ml` built from the target (49 application files identical); RabbitMQ and Redis by digest; all 4 images in the node |
| DEPLOY | 9/9 pods Running and Ready with 0 restarts; 1 HEALTHY worker; `/health` 200; `kubectl diff -k k8s/` empty |
| KEDA | KEDA 2.21.2 Ready; paused: no HPA; unpaused: `keda-hpa-inference-worker` min 1, max 2, metric `s0-rabbitmq-ml-jobs-image_classification` = 0, worker 1/1 |
| SCALE-UP | Schedulers held at 0 for 25 s; 20 jobs accepted (0 HTTP 429), 20 ready messages; HPA desired 2 within 15 s, 2/2 Ready and 2 HEALTHY in the registry within 25 s of the first submission |
| JOBS | 20/20 COMPLETED, all on attempt 1; 0 FAILED; queues idle; `ml.jobs.dead` 0; no job image left |
| DISTRIBUTION | Per-worker `ml_inference_requests_total{code="OK"}` increase: 8 and 12 (sum 20); both workers processed jobs |
| SCALE-DOWN | After the queues went idle: HPA desired 1 within 51 s; 1/1 with the second pod gone within 55 s; registry back to 1 record within 83 s; never more than 2 replicas |
| FINAL-JOB | One more job COMPLETED on attempt 1 with 1 worker throughout |
| RESTORE | Paused again at 1 (`Paused=True`, worker 1/1, no HPA); `kubectl diff -k k8s/autoscaling/` and `kubectl diff -k k8s/` empty |
| SECRET-SCAN | No credential in the uploaded evidence |

Notes on this result:

- The removed worker shut down gracefully: its log shows `NOT_SERVING`, a
  draining report with 0 active jobs, then a clean stop.
- The scale-down times were checked about every 3–5 s, measured from when the
  workflow saw the queues idle; they are observations from one run, not
  exact HPA timings.
- `keda-operator` restarted once, about 7 s after it was created and before
  the autoscaling objects were applied; `keda-metrics-apiserver` had 0
  restarts. The operator's only ERROR lines were the expected
  `Webhook "keda-admission" not found` messages of the core variant.
- The tested maximum is 2 workers, as committed, not the PDF's 1 → 3.
- This is a functional check with 20 jobs on one hosted runner, not a load
  test or benchmark. Failure paths during scaling were not exercised.

## Current status (M5B3 and M5B4)

- **Done (M5B3a–e):** the application manifests are deployed with the
  infrastructure in Kind. Every component runs, and one image job was verified
  end to end, as recorded above.
- **Partially done (M5B3f):** a second worker started and became Ready, then
  was scaled back because of host memory (see
  [M5B3f scaling attempt](#m5b3f-scaling-attempt-partially-completed)).
- **Done (M5B4a–c):** KEDA v2.21.2 installed; the inference-worker
  ScaledObject and TriggerAuthentication applied and activated; with an
  empty queue the HPA read the queue metric and kept 1 worker (see
  [M5B4 autoscaling status and
  verification](#m5b4-autoscaling-status-and-verification)).
- **Done on a GitHub-hosted runner (M5B4d):** the controlled backlog
  scaling test (step 8.4) passed in a throwaway Kind cluster (run
  `52141151242`): 1 → 2 → 1 workers, 20/20 jobs on attempt 1, both workers
  used. It was not run in this laptop cluster.
- **Not done yet:**
  - **Multi-worker behaviour in this laptop cluster**: two-worker
    registration, job distribution across workers and graceful draining have
    not been verified here; they were verified only in the hosted M5B4d run.
  - **Only the success path was tested in the cluster.** Retries, the dead
    letter queue, worker failover and the maintenance republish path were not
    exercised in Kubernetes; they are covered by the project's tests outside
    the cluster.
  - **Automatic worker scaling not demonstrated in this laptop cluster**:
    KEDA is installed and the inference-worker ScaledObject is configured
    and active here (M5B4a–c), but the scale-up to 2 workers and back to 1
    was shown only on the GitHub-hosted runner (M5B4d), because of Windows
    memory. The maximum is 2 workers, not the PDF's 3, and the schedulers
    are not autoscaled (fixed at 3).
  - **No in-cluster monitoring**: Prometheus is not deployed in Kubernetes
    (the worker's metrics endpoint was read directly with `kubectl exec`).
  - **Single node only**: the shared `image-data` volume works only because
    every pod runs on the one node (see [Storage](#storage)).
- The Docker Compose stack is separate and stays stopped; its volumes,
  including the existing dead letter queue message, are untouched.
