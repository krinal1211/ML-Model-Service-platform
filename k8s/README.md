# Kubernetes manifests (M5)

These manifests run the platform's infrastructure — Redis and RabbitMQ — in a
local single-node [Kind](https://kind.sigs.k8s.io/) cluster. The application
services (API, scheduler, workers, WorkerManager, maintenance) and the
autoscaler are added in later M5 steps.

**Status (M5B2):** Redis and RabbitMQ are deployed and verified in the Kind
cluster `ml-serving`; see [M5B2 deployment status and
verification](#m5b2-deployment-status-and-verification). The application
services and autoscaling are **not** deployed yet.

Commands are for PowerShell and are run from the project root.

## What is in this folder

| File | Resource | What it does |
|---|---|---|
| `kind-cluster.yaml` | — (read by `kind`, not by `kubectl`) | Defines the local Kind cluster `ml-serving`: one control-plane node running Kubernetes v1.36.4 (image pinned by digest) and no host port mappings. Not listed in `kustomization.yaml`. See step 0. |
| `kustomization.yaml` | — | Lists the files below, puts them all in the `ml-serving` namespace, adds the label `app.kubernetes.io/part-of=ml-serving`, and outputs them in a safe order (Namespace first). |
| `namespace.yaml` | Namespace `ml-serving` | A separate area of the cluster for everything in this project. |
| `config.yaml` | ConfigMap `ml-serving-config` | Non-secret connection settings for the app pods: `REDIS_HOST=redis`, `REDIS_PORT=6379`, `REDIS_DB=0`, `RABBITMQ_HOST=rabbitmq`, `RABBITMQ_PORT=5672`, `RABBITMQ_VHOST=/`. Not used by any pod yet. |
| `redis.yaml` | Service `redis` (headless), StatefulSet `redis` | One Redis 7.4.12 pod (`redis-0`) with AOF persistence, a 128 MB memory cap and `noeviction`, like Docker Compose. Stores its data in a 1 Gi volume. |
| `rabbitmq.yaml` | ConfigMap `rabbitmq-config`, Service `rabbitmq` (headless), StatefulSet `rabbitmq` | One RabbitMQ 4.4.2 pod (`rabbitmq-0`) with the same 256 MiB memory alarm as the root `rabbitmq.conf`. Stores its data in a 1 Gi volume. |

Not in this folder, on purpose:

- **No Secret file.** The credentials Secret is created from `.env` (step 2).
- **No queue definitions.** The application creates its exchanges and queues
  itself at startup (`app/services/job_queue.py`).
- **No host ports.** Redis and RabbitMQ are reachable only inside the cluster.
  Use `kubectl port-forward` (step 5) when you need them from Windows.

Why some settings look the way they do:

- **StatefulSets** give each pod a fixed name (`redis-0`, `rabbitmq-0`) and its
  own volume. RabbitMQ needs the fixed name: its node is `rabbit@rabbitmq-0`,
  and its data folder is named after the node.
- **`enableServiceLinks: false`** on every pod. Without it, Kubernetes would add
  variables such as `REDIS_PORT=tcp://10.96.x.x:6379` to pods because a
  Service is named `redis`, and the app (which reads `REDIS_PORT` as a number)
  would fail to start. The ConfigMap also sets both ports explicitly.
- **`imagePullPolicy: Never`**: the cluster never downloads these images. They
  must be loaded into Kind first (step 1); otherwise the pod reports
  `ErrImageNeverPull`.
- **Probes**: Redis uses `redis-cli ping`, like the Compose healthcheck.
  RabbitMQ uses a free TCP check on port 5672 for startup and readiness, and
  `rabbitmq-diagnostics -q ping` once a minute for liveness, because each
  diagnostics call starts a small Erlang process inside the 512 MiB container.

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
no application ports are mapped to Windows (see step 5).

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
covered in step 6.

## 1. Load the images into Kind

The Kind node cannot see Docker Desktop's images, and the manifests use exact
version tags. Give the existing local images those tags (this downloads
nothing):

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
$dir = "$env:TEMP\ml-serving-images"        # outside the project
New-Item -ItemType Directory -Force -Path $dir | Out-Null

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
  login.
- Never commit `.env` or a Secret file. `.env` is ignored by Git.

## 3. Validate the manifests (offline)

These need no cluster:

```powershell
kubectl kustomize k8s/          # prints the final YAML; fails on errors
```

## 4. Apply and inspect

```powershell
kubectl apply -k k8s/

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
kubectl apply -k k8s/
kubectl rollout restart statefulset rabbitmq -n ml-serving
kubectl rollout status statefulset rabbitmq -n ml-serving   # waits until rabbitmq-0 is ready again
```

The restart replaces the pod but keeps its volume, so the application's
durable queues and persistent messages remain. App pods connected to RabbitMQ
lose their connection while it restarts.

## 5. Reach the services from Windows (optional)

Nothing is published to Windows. Forward a local port only while you need it
(press Ctrl+C to stop). The local ports below differ from Compose's, so they
also work while the Compose Redis and RabbitMQ are running:

```powershell
kubectl port-forward -n ml-serving pod/rabbitmq-0 15673:15672   # management UI at http://127.0.0.1:15673
kubectl port-forward -n ml-serving pod/redis-0 16379:6379
```

## 6. Remove resources safely

Pick the smallest step that does what you need:

| Goal | Command | Data |
|---|---|---|
| Stop the pods for now | `kubectl scale statefulset redis rabbitmq -n ml-serving --replicas=0` (start again with `--replicas=1`) | Kept |
| Remove the StatefulSets | `kubectl delete statefulset redis rabbitmq -n ml-serving` | Kept: the volumes `data-redis-0` and `data-rabbitmq-0` stay and are reused by the next `kubectl apply -k k8s/` |
| Remove everything in the project | `kubectl delete -k k8s/` | **Deleted**: this deletes the namespace, and with it the Secret and both volumes |
| Remove the whole cluster | `kind delete cluster --name ml-serving` | **Deleted**: all Kubernetes data in the cluster, including every namespace, Secret and volume (PVC) |

Deleting the cluster is **not** part of normal development. The cluster can
stay in place between sessions. To free the memory used by Redis and RabbitMQ,
stop their pods with the first row instead (the node itself keeps using about
0.5 GB). Delete the cluster only when you deliberately want to start from
scratch, and then recreate it with step 0. The Docker Compose volumes are not
affected.

## Storage

- Each pod gets a 1 Gi `ReadWriteOnce` volume from Kind's default
  StorageClass, named `standard`, which uses the local-path provisioner
  (`rancher.io/local-path`). The manifests set no `storageClassName`, so this
  default is used. `kubectl get pvc -n ml-serving` shows `standard` in the
  STORAGECLASS column. The data is stored as a folder **inside the Kind node
  container**.
- It survives pod restarts, StatefulSet re-creation and re-applying the
  manifests. It is **deleted when the namespace or the Kind cluster is
  deleted**.
- **Kubernetes storage is completely separate from the Docker Compose
  volumes** (`ml-serving_redis-data`, `ml-serving_rabbitmq-data`, …). The
  Kubernetes Redis and RabbitMQ start empty, and nothing here reads, changes
  or deletes the Compose data.

## M5B2 deployment status and verification

Recorded on 2026-12-25. This covers the **infrastructure only** (Redis and
RabbitMQ). The application has not been deployed to Kubernetes.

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

### Not done yet

- **No application services in Kubernetes**: the API, scheduler, inference
  workers, WorkerManager and maintenance are not deployed, and their images
  (`ml-serving-core:m4`, `ml-serving-ml:m4`) are not loaded into Kind.
- **No autoscaling**: KEDA and queue-depth scaling are not installed or tested.
- **No in-cluster monitoring**: Prometheus is not deployed in Kubernetes.
- **No end-to-end jobs** have run through the Kubernetes deployment.
- The Docker Compose stack is separate and stays stopped; its volumes,
  including the existing dead letter queue message, are untouched.
