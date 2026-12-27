# M6 benchmark report

This report records the results of the hosted M6 benchmark: GitHub Actions run `52170024708`, which passed. Every number comes from that run's evidence artifact, `m6-benchmark-52170024708.zip`. Most come from its `summary.md`, `results.tsv` and per-run JSON files, and the file each number comes from is named where it matters.

In this report:

- **Measured:** the number is in the artifact as recorded.
- **Derived:** the number was calculated from measured values. The calculation is shown.
- **Interpretation:** an engineering explanation of the measurements. These are not proven by the run.

## 1. Executive summary

All 13 checks of the run passed, and no scenario had an unexpected failure. The only rejected requests were S3's 19 HTTP 429 responses, which were the expected rate-limiter rejections. The run had one hosted runner with 4 CPUs and 15.6 GiB RAM, and the services and load generators all shared it.

| Scenario | What it measures | Main result (measured) |
|---|---|---|
| S1 | gRPC worker dynamic batching, batch size 1, 4, 8 and 16, concurrency 16 | Best: **batch size 4**, median **100.4 req/s** and median p50 **153.6 ms** (batch size 1: 49.3 req/s, 321.6 ms) |
| S2 | Sustained asynchronous jobs at 2, 4 and 8 jobs/s, 60 s each | Every tested rate was sustained: **480/480** jobs at 8 jobs/s, server p95 **41.9 ms**. 8 jobs/s is the highest rate **tested**, not a capacity limit. |
| S3 | Default rate limiter (10 tokens, 2/s) under a burst of 30 submissions in 1 s | **11 accepted, 19 HTTP 429**, 0 HTTP 5xx; 11/11 accepted jobs completed; recovery 3/3 |
| S4 | Synchronous `POST /v1/predict`, closed loop, concurrency 1, 2 and 4 | **39.30 req/s** at concurrency 1 (p50 24.8 ms); **49.10 req/s** at concurrency 2. Throughput stopped rising at about 49 req/s, which is close to the load generator's own 50 req/s cap (section 7.2). |

Across S2 and S3, **994 jobs** were created and all 994 ended COMPLETED on attempt 1. The dead-letter queue was empty before and after the run.

These are measurements of one shared, virtualized runner. They are **not** production capacity figures (section 11).

## 2. Benchmark environment

Source: `metadata.json`, `versions.txt`, `broker-versions.txt`, `base-image.txt`, `images.tsv`, `scenario-config.json`, `free-before.txt`, `df-before.txt`.

| Item | Value |
|---|---|
| GitHub Actions run | `52170024708`, attempt 1, started manually (`workflow_dispatch`) |
| Workflow | `.github/workflows/m6-benchmark.yml` at commit `b1367547872913592939f52e7acdb0176f5773a1` |
| Application source benchmarked | `ecc3eee07348b938fe448940ceef28cc2d0b55e8` (M3R, T2, M5B1, M6a, M6b and M6c) |
| Runner | `ubuntu-24.04` (image `ubuntu24 20261129.29.1`), Linux `7.0.0-1020-azure`, x86_64 |
| CPU and memory | 4 CPUs (AMD EPYC 9V45 96-Core Processor), 15.6 GiB RAM; 15,097 MiB available before the run |
| Disk | 85 GiB free before the run |
| Software | Docker 28.0.4, Docker Compose 2.38.2, Python 3.11.18; client grpcio 1.86.1 |
| Images | `ml-serving-ml:m4` (1.22 GB) and `ml-serving-core:m4` (199 MB), built in the run from the source commit on `python:3.11-slim-bookworm` (`python@sha256:239247b4474bd06f64928957080b8b3f0e6b889288c1d1c9cbe77ad489628254`) |
| Brokers | RabbitMQ 4.4.2 and Redis 7.4.12, pulled by digest (both digests in `broker-versions.txt`) |
| Scenario times | Scenario runs started between 20:55:48 UTC (S1) and 21:03:27 UTC (S3 recovery) on 2026-12-27 |

**Container limits during the scenarios:**

| Container | CPU limit | Memory limit | Notes |
|---|---|---|---|
| S1 standalone batch worker | 2 CPUs | 1 GiB | `TORCH_NUM_THREADS=2`, `DYNAMIC_BATCH_MAX_WAIT_MS=10`, no heartbeats, ports on loopback only |
| Compose `inference-worker` (S2, S3) | 2.0 | 1 GiB | `TORCH_NUM_THREADS=2`; batching defaults (up to 4 images, 10 ms) |
| Compose `api` (S2–S4) | 1.0 | 768 MiB | `TORCH_NUM_THREADS=1`; `/v1/predict` uses the API's own model, one image per call |
| 4 × `scheduler` | 0.50 each | 256 MiB each | `--scale scheduler=4` |
| `rabbitmq` / `redis` | 1.0 / 0.50 | 512 MiB / 256 MiB | |
| `worker-manager` / `maintenance` | 0.25 each | 128 MiB each | |

The limits come from `docker-compose.yml` at the source commit and from the S1 `docker run` command in the workflow.

## 3. Methodology and measurement definitions

The load comes from the project's own scripts, not from Locust:

- `scripts/load_test.py` (M6a): an asyncio and HTTPX load generator for S2, S3 and S4.
- `scripts/benchmark_dynamic_batching.py` (M6b): a gRPC benchmark for S1.
- `scripts/sample_resources.py` (M6c): the resource sampler.

Every request uses one of 16 synthetic 640×480 JPEG images, generated deterministically (seed 1234). The scenario settings are recorded in `scenario-config.json`.

### 3.1 Warm-up and measured requests

- **S1:** each run first sends 32 warm-up requests and then 256 measured requests. Only the measured requests enter the statistics.
- **S2, S3, S4:** a request belongs to the warm-up or the measured phase according to its start time.
  - Warm-up: 10 s for S2 and 5 s for S4. S3 has no warm-up.
  - Only requests that start inside the measured window are counted: 60 s for S2, 30 s for S4, 1 s for the S3 burst and 3 s for the S3 recovery.

### 3.2 Load models

| Load model | Scenarios | How it works |
|---|---|---|
| Open loop (fixed arrival rate) | S2, S3 | Requests start on a fixed schedule whether or not earlier ones have finished. The generator records its start lag. It was not saturated in any run: its p99 start lag was at most 2.5 ms, against a 50 ms threshold in S2. |
| Closed loop (fixed concurrency) | S1, S4 | A fixed number of clients (16 in S1; 1, 2 or 4 in S4) each send the next request as soon as the previous one ends. |

M6a always caps request starts at **50 per second**, in both load models, through a shared pacer (`MAX_RATE_PER_SECOND` in `scripts/load_test.py`). M6b has no such cap.

### 3.3 Percentiles

p50, p95 and p99 are **nearest-rank** percentiles: the `ceil(p/100 × n)`-th smallest sample. Each reported value is therefore a real measured request.

- **S1:** each of the three runs per batch size keeps its own distribution; samples from different runs are never pooled. The S1 headline values are the **medians of the three per-run values**.
- **S2:** for each rate, the percentiles come from that rate's single run.

### 3.4 Throughput

| Benchmark | Definition |
|---|---|
| M6a (S2–S4) | `completed_per_s` = successful requests whose end falls inside the measured window ÷ the window length. `offered_per_s` = requests that started in the window ÷ the window length. |
| M6b (S1) | `throughput_rps` = successful measured requests ÷ the wall time of the measured phase. |

### 3.5 Client and server latency (S2, S3)

- **Client latency:** time from the start of `POST /v1/jobs` until the client sees the final state through `GET /v1/jobs/{id}` polling.
  - Polling sends the first `GET` at once, then one every 0.5 s in S2 and every 0.25 s in S3.
  - A shared pacer limits all polls together to 100 per second.
- **Submit latency:** time of the `POST /v1/jobs` call alone.
- **Server latency:** `updated_at - created_at` from the job's Redis record. This is the time from the API creating the job until the scheduler stored its result.

These latencies are never mixed in this report. Latencies cover successful requests only.

### 3.6 Batch sizes and how "reached" was decided (S1)

M6b reads the worker's `/metrics` before and after each run and uses the change in the `ml_batch_size` histogram.

- The mean batch size is images ÷ batches.
- The largest batch can only be placed in a histogram bucket, for example (3, 4]. Its proven lower bound is `max(lower bucket bound + 1, ceil(mean))`.

A run counts as having **reached** the configured maximum only when this proven lower bound equals the configured size. If the buckets cannot tell, the result is "unknown" (`null`). Every one of the 12 runs was proven to reach its configured size (proven/not/unknown 3/0/0 for every batch size).

The worker's start-up log line and its effective settings were also checked against each batch size; see the `s1/batch*-config.txt` files.

### 3.7 Error accounting and job verification

- **S2 and S4:** a run counts as successful only if every request of every phase succeeded. HTTP 429, HTTP 5xx, request timeouts, poll timeouts, FAILED jobs, transport errors and malformed responses all count as failures. A job that completes after the client's 60 s poll timeout is still a failed request.
- **S2 rates:** to count as sustained, a rate also needs three more things:
  - every job the server created ended COMPLETED in Redis;
  - the client's job IDs and the server's job records match;
  - the submitted-minus-completed backlog stayed bounded.
- **After each S2 and S3 run:** the workflow waited until the queues were idle, then read every created job's status and attempt count from Redis.

### 3.8 Resource sampling (M6c)

M6c sampled every **3 s** while each load ran. There were 11 sampler runs: 4 in S1, 3 in S2, 3 in S4 and 1 in S3.

| Target | CPU | Memory |
|---|---|---|
| Containers | from `docker stats` | Docker's container memory usage |
| Worker and scheduler processes | change in `process_cpu_seconds_total` ÷ elapsed time, read from their `/metrics` endpoints | the process RSS |

- **CPU % is of one core:** 100% means one full core, so a container with 2 CPUs can show up to about 200%.
- **Container memory and process RSS measure different things,** so their values for the same service differ.
- **Completeness:** all 11 sampler runs completed within the limits of at most 10% missing samples and 10% skipped ticks. In fact no tick was skipped in any run.

## 4. S1: dynamic batching benchmark

**Setup:** a standalone gRPC inference worker (2 CPUs) was started separately for each batch size, `DYNAMIC_BATCH_MAX_SIZE` = 1, 4, 8 and 16, with a 10 ms maximum batch wait. M6b sent 16 concurrent clients against it: 3 independent runs per batch size, each with 32 warm-up and 256 measured requests. Every request of every run succeeded: 256/256 measured and 32/32 warm-up, 0 failed.

### 4.1 Headline (medians of the three runs, measured)

| Batch size | Median p50 | Median p95 | Median p99 | Median mean | Median throughput | Throughput range (3 runs) | Mean batch size |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 321.6 ms | 354.8 ms | 365.6 ms | 314.8 ms | 49.3 req/s | 48.8–49.4 req/s | 1.00 |
| 4 | 153.6 ms | 183.7 ms | 197.0 ms | 155.4 ms | 100.4 req/s | 99.5–102.1 req/s | 4.00 |
| 8 | 239.4 ms | 247.5 ms | 253.4 ms | 235.8 ms | 66.7 req/s | 66.0–67.0 req/s | 8.00 |
| 16 | 286.8 ms | 306.9 ms | 308.4 ms | 287.4 ms | 55.7 req/s | 54.2–56.0 req/s | 16.00 |

### 4.2 Every run (measured, `summary.md` and `s1/batch*.json`)

| Batch size | Run | p50 ms | p95 ms | p99 ms | req/s | Largest batch bucket | Reached |
|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 1 | 321.6 | 357.5 | 374.0 | 49.3 | (0, 1] | yes |
| 1 | 2 | 321.4 | 349.1 | 356.0 | 49.4 | (0, 1] | yes |
| 1 | 3 | 327.3 | 354.8 | 365.6 | 48.8 | (0, 1] | yes |
| 4 | 1 | 152.9 | 174.3 | 192.4 | 102.1 | (3, 4] | yes |
| 4 | 2 | 157.5 | 188.1 | 205.5 | 99.5 | (3, 4] | yes |
| 4 | 3 | 153.6 | 183.7 | 197.0 | 100.4 | (3, 4] | yes |
| 8 | 1 | 239.2 | 246.8 | 247.3 | 66.7 | (6, 8] | yes |
| 8 | 2 | 243.4 | 256.9 | 265.0 | 66.0 | (6, 8] | yes |
| 8 | 3 | 239.4 | 247.5 | 253.4 | 67.0 | (6, 8] | yes |
| 16 | 1 | 286.8 | 306.9 | 308.4 | 55.7 | (8, 16] | yes |
| 16 | 2 | 288.2 | 332.2 | 333.3 | 54.2 | (8, 16] | yes |
| 16 | 3 | 285.4 | 300.0 | 300.6 | 56.0 | (8, 16] | yes |

The three runs of each batch size agree closely. The largest spread is batch size 16's p95, at 300.0–332.2 ms.

### 4.3 Where the time went (worker metrics)

The worker's own histograms, `ml_batch_inference_seconds` and `ml_batch_wait_seconds`, were compared before and after each batch size's three runs. These include the warm-up requests: 864 images = 3 × (256 + 32).

| Batch size | Batches | Mean inference per batch (measured) | Inference per image (derived: total inference time ÷ 864 images) | Mean batcher queue wait per run (measured, M6b) |
|---:|---:|---:|---:|---:|
| 1 | 864 | 20.1 ms | 20.1 ms | 291.2–295.1 ms |
| 4 | 216 | 39.7 ms | 9.9 ms | 110.3–113.9 ms |
| 8 | 108 | 120.5 ms | 15.1 ms | 111.3–113.1 ms |
| 16 | 54 | 283.4 ms | 17.7 ms | 1.2–1.3 ms |

**Consistency check (derived).** In a closed loop, mean latency ≈ concurrency ÷ throughput (Little's law). The median values agree:

| Batch size | 16 ÷ median throughput | Median mean latency |
|---:|---:|---:|
| 1 | 325 ms | 314.8 ms |
| 4 | 159 ms | 155.4 ms |
| 8 | 240 ms | 235.8 ms |
| 16 | 287 ms | 287.4 ms |

## 5. S2: sustained job throughput

**Setup:** the full Compose stack ran: API, one inference worker, 4 schedulers, WorkerManager, maintenance, Redis and RabbitMQ.

- **Rate limiter:** raised for this scenario to 1,000 tokens refilled at 100/s (`STACK` check: "limiter True 1000 100"), so that it did not shape the load.
- **Rates:** 2, 4 and 8 jobs/s, open loop, each with 10 s of warm-up and 60 s measured.
- **Polling:** every 0.5 s, with a 60 s poll timeout.

### 5.1 Results (measured)

| Rate | Offered / completed | Completed (measured window) | Errors | Client p50 / p95 / p99 | Server p50 / p95 / p99 | Submit p50 / p95 / p99 | Jobs created / not finished | Backlog max, growth | Sustained |
|---:|---|---:|---:|---|---|---|---:|---|---|
| 2 jobs/s | 2.00 / 2.00 per s | 120/120 | 0 | 518.5 / 524.7 / 526.0 ms | 33.3 / 42.6 / 49.7 ms | 5.7 / 9.4 / 18.5 ms | 140 / 0 | 1, 0.00 | yes |
| 4 jobs/s | 4.00 / 4.00 per s | 240/240 | 0 | 519.0 / 524.1 / 571.2 ms | 33.1 / 40.9 / 97.6 ms | 5.6 / 11.2 / 65.8 ms | 280 / 0 | 2, 0.00 | yes |
| 8 jobs/s | 8.00 / 8.00 per s | 480/480 | 0 | 519.0 / 523.0 / 534.9 ms | 34.0 / 41.9 / 67.8 ms | 5.9 / 8.4 / 28.1 ms | 560 / 0 | 4, 0.00 | yes |

Additional measured facts for each rate:

- **Errors:** 0 HTTP 429, 0 HTTP 5xx, 0 request or poll timeouts, 0 failed jobs.
- **Job states in Redis:** every created job, warm-up included, ended COMPLETED on attempt 1: 140, 280 and 560 jobs.
- **Backlog:** the backlog bound was met at every rate (growth 0.00, allowed 2.00).
- **Generator:** the p99 start lag was at most 2.5 ms, so the offered rates were met.

### 5.2 Polling overhead: client latency is not server latency

At every rate, client latency was about 519 ms and server latency about 34 ms (p50). The difference comes from how the client polls (measured):

- Each job was polled exactly **twice**: 280 polls for 140 jobs, 560 for 280 and 1,120 for 560.
- The first `GET` is sent as soon as `POST /v1/jobs` returns (submit p50 about 6 ms), while the job is still being processed (server p50 about 34 ms). The second `GET` follows 0.5 s later and finds the job COMPLETED.
- Client latency is therefore roughly submission + 0.5 s poll interval + one poll. Its minimum was 509.8–510.0 ms in all three runs.

**Use server latency to judge processing speed; client latency here mostly measures the poll interval.** The polls themselves added about 4–16 status requests per second (polling rate 4.00/s, 7.97/s and 15.91/s).

### 5.3 What S2 does and does not show

- **Shown (measured):** at 2, 4 and 8 jobs/s, every job completed on its first attempt and server p95 stayed between 40.9 and 42.6 ms. The backlog (submitted minus completed) never exceeded 4 jobs.
- **Not shown:** the system's maximum job rate. Only 2, 4 and 8 jobs/s were tested.
  - At 8 jobs/s the inference worker used a mean of 30.8% of one core in Docker terms, against a limit of 2 CPUs (section 8). This is far from saturation, which suggests (interpretation) that higher rates would have been possible.
  - M6a's open loop can offer at most 50 jobs/s.

## 6. S3: rate limiter burst and recovery

**Setup:** the API was recreated with Compose's default limiter. After the restore, the API reported limiter settings `True 10 2`: enabled, 10 tokens, refilled at 2 per second per client address. Then:

1. **Burst:** 30 `POST /v1/jobs` were sent at 30/s for 1 s (open loop, polling every 0.25 s).
2. **Recovery:** the workflow waited 6 s for the bucket to refill, then sent 3 jobs at 1/s.

### 6.1 Results (measured)

| Phase | Requests | Accepted (202) | HTTP 429 | HTTP 5xx | Job outcome | Client completion latency |
|---|---:|---:|---:|---:|---|---|
| Burst (30/s for 1 s) | 30 | 11 | 19 | 0 | 11/11 COMPLETED, attempt 1 | p50 261.6 ms, p95 286.9 ms |
| Recovery (after a 6 s refill wait, 1/s for 3 s) | 3 | 3 | 0 | 0 | 3/3 COMPLETED, attempt 1 | p50 260.9 ms |

Job accounting after the burst:

- 11 jobs were created on the server, 0 were lost and 0 were unknown to the client.
- No accepted job was missing on the server.
- No job completed after the client's poll timeout.

**Interpretation.** A full bucket of 10 tokens plus about 2 tokens refilled during the 1 s burst allows roughly 10–12 accepted requests. The measured 11 is within that range. Every request over the limit was answered with HTTP 429 rather than an error or a timeout, and the limiter accepted new work again after the refill wait.

The `Retry-After` header was not inspected by this benchmark.

## 7. S4: synchronous prediction API baseline

**Setup:** `POST /v1/predict` with the full stack running, in a closed loop at concurrency 1, 2 and 4. Each run had 5 s of warm-up and 30 s measured. The rate limiter was still raised to 1,000 / 100 per second.

**S4 is not comparable with S1.** S4 goes through FastAPI to the API container's own model:

- one image per call;
- 1 CPU and `TORCH_NUM_THREADS=1`;
- no gRPC and no dynamic batching.

S1 measures the gRPC worker's batching with 2 CPUs.

### 7.1 Results (measured)

| Concurrency | Throughput | p50 | p95 | p99 | Min / mean / max | Measured requests OK | Errors |
|---:|---:|---:|---:|---:|---|---:|---:|
| 1 | 39.30 req/s | 24.8 ms | 28.9 ms | 49.1 ms | 18.8 / 25.4 / 79.3 ms | 1179/1179 | 0 |
| 2 | 49.10 req/s | 18.7 ms | 30.3 ms | 56.8 ms | 17.4 / 20.7 / 130.1 ms | 1474/1474 | 0 |
| 4 | 48.87 req/s | 18.2 ms | 43.6 ms | 136.7 ms | 16.4 / 22.8 / 171.4 ms | 1466/1466 | 0 |

There were 0 HTTP 429, 0 HTTP 5xx and 0 timeouts in any phase.

### 7.2 The throughput plateau is not a measured API limit

At concurrency 2 and 4, throughput stayed at 49.10 and 48.87 req/s. Two limits were close at the same time:

- **The generator's cap (measured fact about the tool):** M6a starts at most 50 requests per second in a closed loop.
- **The API's CPU (measured):** the API container's CPU averaged 91.0% and 87.3% of one core, against its limit of 1.0 CPU (section 8).

This run cannot tell which of the two set the plateau. The measured statement is: **the API served about 49 req/s at concurrency 2 and 4 without errors**.

Going from concurrency 2 to 4 raised p95 from 30.3 to 43.6 ms and p99 from 56.8 to 136.7 ms, with no gain in throughput. That is the usual sign of requests queueing in front of a busy server (interpretation).

## 8. Resource utilization

Source: the `summary.md` resource table, and `resources/*.csv` and `resources/*.json`. CPU is a percentage of one core. Memory is the container's memory usage (container targets) or the process RSS (worker and scheduler `/metrics` targets). Samples were taken every 3 s. The full per-sample data, including every service in every run, is in the artifact.

| Run | Target | CPU mean / peak | Memory mean / peak | Samples (valid/total) |
|---|---|---:|---:|---:|
| S1 batch 1 | batch worker container (2 CPUs) | 202.0% / 202.9% | 333.0 / 338.8 MiB | 6/6 |
| S1 batch 4 | batch worker container | 195.0% / 201.3% | 364.2 / 365.0 MiB | 3/3 |
| S1 batch 8 | batch worker container | 197.0% / 201.7% | 387.0 / 416.3 MiB | 5/5 |
| S1 batch 16 | batch worker container | 188.4% / 199.2% | 578.7 / 691.5 MiB | 6/6 |
| S1 batch 16 | batch worker process (RSS) | 195.9% / 197.7% | 620.9 / 671.8 MiB | 6/6 |
| S2 2 jobs/s | inference-worker container | 8.6% / 31.3% | 298.5 / 302.2 MiB | 25/25 |
| S2 4 jobs/s | inference-worker container | 17.4% / 40.2% | 300.6 / 302.9 MiB | 25/25 |
| S2 8 jobs/s | inference-worker container | 30.8% / 40.3% | 302.2 / 308.6 MiB | 25/25 |
| S2 8 jobs/s | api container | 4.5% / 23.0% | 284.4 / 284.7 MiB | 25/25 |
| S2 8 jobs/s | rabbitmq container | 13.5% / 105.4% | 118.3 / 179.4 MiB | 25/25 |
| S2 8 jobs/s | each of the 4 scheduler containers | 0.8% / 0.9–1.0% | 40.7–41.2 / 40.9–41.5 MiB | 25/25 |
| S2 8 jobs/s | redis container | 1.4% / 3.4% | 5.3 / 5.8 MiB | 25/25 |
| S4 conc. 1 | api container (1 CPU) | 94.5% / 95.6% | 302.4 / 307.9 MiB | 12/12 |
| S4 conc. 2 | api container | 91.0% / 102.5% | 326.1 / 333.5 MiB | 12/12 |
| S4 conc. 4 | api container | 87.3% / 109.3% | 373.4 / 380.9 MiB | 12/12 |
| S3 burst | rabbitmq container | 26.5% / 98.6% | 127.5 / 178.7 MiB | 5/5 |

Observations (measured, with interpretation marked):

- **S1:** the batch worker used about its whole 2-CPU allowance at every batch size, so S1 is a CPU-bound comparison. Its memory grew with batch size, from 333.0 MiB (mean) at batch 1 to 578.7 MiB at batch 16, with a container peak of 691.5 MiB, within its 1 GiB limit.
- **S2:**
  - The inference worker's CPU grew with the job rate: 8.6%, 17.4% and 30.8% mean at 2, 4 and 8 jobs/s.
  - The schedulers' mean CPU stayed below 1% each.
  - RabbitMQ had short CPU peaks (up to 105.4%) while its mean stayed at or below 13.5%.
- **S4:** the API container was near its 1-CPU limit at every concurrency. Peaks slightly above 100% appear because `docker stats` averages over its own measurement window, which can include short bursts above the quota (interpretation).
- **Memory:** no container came close to its memory limit in any run. The runner had 15,097 MiB available before the run and 13,848 MiB after the scenarios, with the stack still running (`free-before.txt`, `free-after.txt`, recorded before teardown).
- **Sample counts:** the short S1 and S3 runs have only 3–6 samples each, so their means are coarse.

## 9. Results interpretation and engineering trade-offs

### 9.1 Why batch size 4 performed best in this run

- **Measured:** the worker spent 9.9 ms of inference per image at batch size 4. The figures for batch sizes 1, 8 and 16 were 20.1, 15.1 and 17.7 ms. The worker was CPU-saturated in every setting, so throughput followed the inference cost per image: about 2× more throughput at batch size 4 than at batch size 1.
- **Interpretation:** larger batches give PyTorch more work per call and amortize the fixed cost of each call. The cost per image rose again beyond 4 images. A plausible cause, which this run did not test, is that on 2 CPU threads the larger tensors stop fitting the CPU's caches or stop gaining from the 2 threads. The M4.1 benchmark on the development laptop showed no clear best batch size, so the best setting depends on the hardware.

### 9.2 Why larger batches did not help latency either

With 16 closed-loop clients:

- **Batch size 1:** requests wait in the batcher queue behind each other, a mean queue wait of about 291–295 ms.
- **Batch size 16:** one batch holds all 16 requests, so the queue wait is about 1.2 ms. But every request then waits for the whole 283 ms batch to run.
- **Batch size 4:** gave the shortest total latency because its per-image inference cost was lowest, not because its queue wait was shortest (about 110–114 ms).

This is the batching trade-off: bigger batches can cut queueing, but every request in a batch waits for the slowest part, the whole batch. More throughput comes only when the cost per image actually falls.

### 9.3 Batching delay

`DYNAMIC_BATCH_MAX_WAIT_MS` was 10 ms in every S1 run. With 16 concurrent clients, batches filled without needing that timeout (every run's largest batch reached the configured size). A lone request at low load waits at most about 10 ms for the batch to form. This run did not measure that low-load case.

### 9.4 gRPC worker inference compared with synchronous API inference

S1 and S4 are different paths with different CPU limits and request patterns, so their numbers must not be read as "gRPC is faster than HTTP" or the reverse. What can be said:

- **The synchronous API path:** one image per call on 1 CPU served about 39–49 req/s here.
- **The asynchronous job path (S2):** the API only stores and queues the job, so its own CPU stayed below 5% mean at 8 jobs/s. The inference happens on the worker.
  - This is the architectural point of the asynchronous design: inference can be scaled on workers separately from the API.
  - The price is a longer client-visible latency, set by polling (section 5.2).

### 9.5 At-least-once processing and idempotency

The platform processes jobs at least once. After a crash or lease takeover, inference can run again. An atomic Redis claim with a lease prevents duplicate results. See [Known limitations](../README.md#known-limitations) and [architecture.md](architecture.md).

- **In this run (measured):** no failures were injected, and all 994 jobs completed on attempt 1, so no retry or redelivery path was exercised under load.
- **Interpretation:** the extra latency of at-least-once handling under failures is not measured here; the fault drills in section 10 cover recovery behaviour.

### 9.6 Rate limiting and controlled load generation

- **The benchmark limiter:** S2 and S4 raised the limiter to 1,000 tokens at 100/s so that they measure the system, not the limiter. They had 0 HTTP 429.
- **The default limiter:** S3 restored the default (10 tokens, 2/s) and showed it rejecting a burst with HTTP 429 while still completing the accepted jobs.
- **The generator's own limits:** M6a's caps (50 request starts/s, 100 polls/s) keep the generator from overloading a shared runner. They also mean that a result near 50 req/s (S4) partly reflects the tool.

### 9.7 Shared-runner contention

The load generators, the sampler and every service shared one runner's 4 CPUs.

- **In S1:** the 2-CPU worker left about 2 CPUs for the M6b client and everything else.
- **In S4:** the API used about one core, and the generator, brokers and other services shared the rest.

Neighbouring workloads on the hosted machine are not visible from inside the runner. Results can therefore vary between runs (interpretation). The close agreement between S1's three runs per batch size suggests the variation was small in this run.

## 10. Reliability and fault-tolerance context

The benchmark itself injected no faults. Its reliability evidence is that every one of 994 jobs completed on attempt 1, with the dead-letter queue empty before and after the run.

The project's fault tolerance and autoscaling were verified in separate runs, recorded in the [README](../README.md):

- **M3 Compose fault drill:** GitHub Actions runs `52096571124` (#4, application `8492793`) and `52106235593` (#5, application `0fb9d7e`), both PASS. In each run:
  - an inference worker killed with `docker kill` during active inference: 120/120 jobs COMPLETED, every job on attempt 1;
  - a scheduler killed while holding a claimed job: the job was redelivered and completed on attempt 2, 30.4 s after the kill in both runs, once its 30 s lease expired;
  - malformed and missing-image jobs dead-lettered (2 DLQ messages).
  - In run #5, the one call that had to open a new connection to the killed worker failed over after **5.003 s**. This verified the T2 connection timeout; the same kind of call waited 20.003 s in run #4.
  - See [Verified end-to-end behaviour (M3 Compose fault drill)](../README.md#verified-end-to-end-behaviour-m3-compose-fault-drill).
- **M5 hosted Kind autoscaling demo:** run `52141151242`, PASS, application `ab43fe4`.
  - KEDA scaled the inference workers **1 → 2 → 1** on RabbitMQ queue depth.
  - 20/20 jobs COMPLETED on attempt 1; both workers processed jobs (8 and 12).
  - The committed maximum is 2 workers, so the PDF's 1 → 3 target was **not** tested.
  - See [Verified end-to-end behaviour (M5 hosted Kind autoscaling demo)](../README.md#verified-end-to-end-behaviour-m5-hosted-kind-autoscaling-demo).

No mean-time-to-recovery figure is claimed beyond these recorded timings.

## 11. Limitations and threats to validity

- **One shared runner:** every service, the load generators and the sampler ran on one GitHub-hosted runner (4 CPUs, 15.6 GiB RAM). They competed for the same CPUs, and the virtualized hardware is not under the project's control.
- **Not production capacity:** the results describe this setup on this runner on this day. They are not production capacity guarantees or service-level targets.
- **One run:** a second run on another day could differ. Only S1 repeats its measurements (3 runs per batch size).
- **S1 and S4 measure different inference paths** (gRPC worker with dynamic batching on 2 CPUs; synchronous HTTP with one image per call on 1 CPU) and must not be compared as equivalent workloads.
- **S1's best batch size holds for this setup only:** S1 used 16 concurrent clients, 640×480 images, 2 CPUs and 2 PyTorch threads. The best batch size is likely to change with other hardware, thread counts or loads; the M4.1 laptop benchmark already found no clear best.
- **S2 tested only 2, 4 and 8 jobs/s, with one inference worker.** 8 jobs/s is the highest rate tested, not the system's maximum. Client latency in S2 is dominated by the 0.5 s poll interval.
- **S3 is a short test:** one 1-second burst and a 3-request recovery, not a prolonged stress test. `Retry-After` was not checked.
- **S4's plateau cannot be attributed:** at concurrency 2 and 4 it coincides with M6a's 50 req/s cap and the API's 1-CPU limit (section 7.2).
- **Resource samples are coarse:** a sample every 3 s means short S1 and S3 runs have only 3–6 samples, and short CPU peaks can be missed or blurred.
- **No multi-node evidence:** one hosted runner does not establish multi-node or production scaling. The M5 autoscaling demonstration verified 1 → 2 → 1 workers in a single-node Kind cluster, not the PDF's 1 → 3 target.
- **No fault injection:** no faults were injected during the benchmark, so the run shows no performance numbers under failure.

## 12. Reproducibility

| Item | Value |
|---|---|
| Workflow file | [.github/workflows/m6-benchmark.yml](../.github/workflows/m6-benchmark.yml) (workflow name "M6 benchmark") |
| Trigger | Manual only (`workflow_dispatch`); permissions `contents: read`; one run at a time |
| Confirmation input | `RUN-M6-BENCHMARK` (the job does not run with any other value) |
| Source commit | `ecc3eee07348b938fe448940ceef28cc2d0b55e8` (pinned in the workflow as `TARGET_SHA`) |
| Workflow commit | `b1367547872913592939f52e7acdb0176f5773a1` |
| Run | `52170024708`, attempt 1 |
| Artifact | `m6-benchmark-52170024708.zip`, SHA-256 `d02ac5da7c59414f3a38f4ad889f7f4101734ae3d3cec22380c5a77ccfedf649` |
| Runner | GitHub-hosted `ubuntu-24.04`, image `ubuntu24 20261129.29.1`, 4 CPUs, 15.6 GiB RAM; job timeout 55 min |
| Settings | Recorded in the artifact's `scenario-config.json` and in the workflow's `env` block |

**To run it again** (this starts a billed run of about 30–45 runner minutes; it was not done for this report):

1. On GitHub, open the repository's **Actions** tab and select **M6 benchmark**.
2. Choose **Run workflow** on branch `main`.
3. Type `RUN-M6-BENCHMARK` in the confirmation field and start the run.
4. When it finishes, download the artifact `m6-benchmark-<run id>` from the run page. Compare its `summary.md` and `results.tsv` with this report.

The workflow:

- checks out and verifies `ecc3eee`;
- builds both images from it;
- pulls RabbitMQ and Redis by digest;
- creates per-run credentials (masked, removed at the end);
- runs S1, the Compose stack, S2, S4 and S3 in that order;
- scans the evidence for credentials before uploading it.

To benchmark a newer commit, `TARGET_SHA` in the workflow must be changed and committed first.

## 13. Final conclusion

The hosted M6 run (`52170024708`) passed all 13 checks, with no unexpected failure in any scenario. S3's 19 HTTP 429 responses were the expected rate-limiter rejections.

- **S1:** on this runner, dynamic batching at **batch size 4** doubled the gRPC worker's throughput compared with no batching (100.4 against 49.3 req/s, medians of 3 runs). It also halved p50 latency (153.6 against 321.6 ms). Larger batches were worse than 4 because their per-image inference cost was higher.
- **S2:** the asynchronous path sustained every tested rate up to **8 jobs/s** with all jobs completed on the first attempt and server p95 near 42 ms.
- **S3:** the default rate limiter answered a 30-request burst with **19 HTTP 429**, the expected rejections, and recovered after its refill time.
- **S4:** the synchronous prediction API served about **39–49 req/s** with no errors. Its plateau coincides with the load generator's cap and the API's CPU limit.

These results support the design's main trade-offs for this project's scale: batching on the worker, asynchronous jobs that keep the API light, and a limiter that sheds bursts cleanly. They do not establish production capacity, multi-node scaling or the PDF's 1 → 3 worker target.
