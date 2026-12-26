"""Small, centralized application configuration."""

from dataclasses import dataclass, field
import os
from pathlib import Path

from dotenv import load_dotenv

# Project root (the folder containing `app/`), so relative paths do not depend
# on the directory a process happens to be started from.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Read the local, Git-ignored `.env` (shared with docker-compose.yml) so the API
# and worker see the same Redis/RabbitMQ credentials. Real environment
# variables take precedence over values in the file.
load_dotenv(PROJECT_ROOT / ".env", override=False)

# M4.3: room for the Protobuf envelope around an image of `max_upload_bytes`
# (a PredictRequest adds only about 50 bytes; 1 MiB is a generous margin).
GRPC_MESSAGE_MARGIN_BYTES = 1024 * 1024


def resolve_project_path(value: str) -> Path:
    """Turn a configured path into an absolute path anchored at the project root.

    Called by `Settings` field defaults with a path string from the environment
    or a default; returns absolute paths unchanged and resolves relative ones
    against `PROJECT_ROOT`, so the API and worker processes share one folder.
    """
    path = Path(value)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def env_int(name: str, default: int) -> int:
    """Read a positive integer setting from the environment.

    Called by `Settings` field defaults with a variable name and default;
    returns the parsed value or raises `ValueError` with the variable name so a
    typo in `.env` fails clearly at startup.
    """
    raw_value = os.getenv(name)
    if raw_value is None or raw_value.strip() == "":
        return default
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw_value!r}.") from exc
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero, got {value}.")
    return value


def env_bool(name: str, default: bool) -> bool:
    """Read an on/off setting from the environment.

    Called by `Settings` field defaults with a variable name and default;
    accepts true/false, 1/0, yes/no and on/off (any case) and raises
    `ValueError` naming the variable for anything else, so a typo in `.env`
    fails clearly at startup instead of silently meaning "off".
    """
    raw_value = os.getenv(name)
    if raw_value is None or raw_value.strip() == "":
        return default
    value = raw_value.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be true or false, got {raw_value!r}.")


def env_int_list(name: str, default: tuple[int, ...]) -> tuple[int, ...]:
    """Read a comma-separated list of positive integers from the environment.

    Called by `Settings` field defaults with a variable name and default (for
    example the retry delays "5000,15000"); returns a tuple so the frozen
    settings stay hashable, or raises `ValueError` naming the variable when the
    list is empty or any item is not a positive integer.
    """
    raw_value = os.getenv(name)
    if raw_value is None or raw_value.strip() == "":
        return default
    values = []
    for item in raw_value.split(","):
        try:
            value = int(item.strip())
        except ValueError as exc:
            raise ValueError(f"{name} must be comma-separated integers, got {raw_value!r}.") from exc
        if value <= 0:
            raise ValueError(f"{name} values must be greater than zero, got {value}.")
        values.append(value)
    return tuple(values)


def env_port(name: str, default: int) -> int:
    """Read a TCP port setting where 0 is allowed and means "disabled".

    Called by `Settings` field defaults (for example `METRICS_PORT`) with a
    variable name and default; returns an integer from 0 to 65535, or raises
    `ValueError` naming the variable for anything else, so a typo in `.env`
    fails clearly at startup. Unlike `env_int`, 0 is valid here.
    """
    raw_value = os.getenv(name)
    if raw_value is None or raw_value.strip() == "":
        return default
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer port, got {raw_value!r}.") from exc
    if not 0 <= value <= 65535:
        raise ValueError(f"{name} must be between 0 and 65535 (0 disables it), got {value}.")
    return value


@dataclass(frozen=True)
class Settings:
    """Settings that can be overridden through environment variables.

    Password fields use `repr=False` so printing or logging settings never
    reveals credentials.
    """

    app_name: str = os.getenv("APP_NAME", "Miniature ML Model Serving Platform")
    app_version: str = os.getenv("APP_VERSION", "0.1.0")

    # M2: folder shared by the API (writes uploads) and the worker (reads them).
    image_storage_dir: Path = resolve_project_path(
        os.getenv("IMAGE_STORAGE_DIR", "data/images")
    )

    # M4.1: PyTorch CPU threads per process (API and each worker), applied once
    # at startup. 4 matches the torch default on the development laptop; lower
    # it when several workers share the CPU.
    torch_num_threads: int = env_int("TORCH_NUM_THREADS", 4)

    # M4.2: dynamic batching in the worker. A batch is flushed when this many
    # requests are waiting or the oldest has waited this many milliseconds.
    # Starting values, not tuned: the M4.1 benchmark did not show a clear
    # best batch size on this laptop. Range checks are in BatcherSettings.
    dynamic_batch_max_size: int = env_int("DYNAMIC_BATCH_MAX_SIZE", 4)
    dynamic_batch_max_wait_ms: int = env_int("DYNAMIC_BATCH_MAX_WAIT_MS", 10)

    # M4.3: gRPC inference worker server. Localhost by default because the
    # port is plaintext (no TLS). The shutdown grace bounds both stopping the
    # server and draining the dynamic batcher.
    worker_grpc_host: str = os.getenv("WORKER_GRPC_HOST", "127.0.0.1")
    worker_grpc_port: int = env_int("WORKER_GRPC_PORT", 50051)
    worker_max_concurrent_rpcs: int = env_int("WORKER_MAX_CONCURRENT_RPCS", 16)
    worker_shutdown_grace_seconds: int = env_int("WORKER_SHUTDOWN_GRACE_SECONDS", 10)

    # M4.4: worker registry. Workers report every interval; a worker whose last
    # heartbeat is older than the timeout is unresponsive. The Redis record
    # lives 3 x timeout after the last heartbeat (derived, not configured).
    # The combination is validated by `RegistrySettings`.
    worker_heartbeat_interval_seconds: int = env_int("WORKER_HEARTBEAT_INTERVAL_SECONDS", 3)
    worker_heartbeat_timeout_seconds: int = env_int("WORKER_HEARTBEAT_TIMEOUT_SECONDS", 10)

    # M4.4: WorkerManager process, which receives worker heartbeats over gRPC
    # and writes them to the registry. Localhost by default because the port
    # is plaintext (no TLS, no authentication). Range checks are in
    # `ManagerServerSettings`.
    worker_manager_host: str = os.getenv("WORKER_MANAGER_HOST", "127.0.0.1")
    worker_manager_port: int = env_int("WORKER_MANAGER_PORT", 50052)
    worker_manager_shutdown_grace_seconds: int = env_int("WORKER_MANAGER_SHUTDOWN_GRACE_SECONDS", 5)

    # M4.4d: the gRPC inference worker reports itself to the WorkerManager at
    # WORKER_MANAGER_HOST:WORKER_MANAGER_PORT every heartbeat interval. It
    # advertises WORKER_ADVERTISE_HOST (or WORKER_GRPC_HOST when empty) with
    # its actual port; set it when the worker binds a wildcard such as
    # 0.0.0.0. Disable heartbeats to run a standalone worker (M4.3 smoke test).
    worker_heartbeat_enabled: bool = env_bool("WORKER_HEARTBEAT_ENABLED", True)
    worker_advertise_host: str = os.getenv("WORKER_ADVERTISE_HOST", "")

    # M4.5e: the scheduler process (`python -m app.workers.scheduler`). On
    # SIGINT/SIGTERM it stops taking messages and lets the current job finish
    # for up to SCHEDULER_SHUTDOWN_GRACE_SECONDS (default 35 = the 30 s remote
    # call deadline plus a margin) before cancelling it unACKed.
    scheduler_shutdown_grace_seconds: int = env_int("SCHEDULER_SHUTDOWN_GRACE_SECONDS", 35)

    # M4 monitoring: Prometheus metrics endpoint of a process without its own
    # HTTP server (`app.core.metrics.start_metrics_server`). METRICS_PORT=0
    # (the default) disables it, so local `.venv` runs are unchanged. Set it
    # per process (each Compose service, or each local terminal), because two
    # processes on one host cannot share a port. Localhost by default because
    # the endpoint has no authentication. METRICS_PORT is the gRPC inference
    # worker's; the scheduler has its own SCHEDULER_METRICS_PORT (also 0 = off)
    # because local runs share one `.env`, so one variable cannot give the two
    # processes different ports. Both use METRICS_HOST.
    metrics_host: str = os.getenv("METRICS_HOST", "127.0.0.1")
    metrics_port: int = env_port("METRICS_PORT", 0)
    scheduler_metrics_port: int = env_port("SCHEDULER_METRICS_PORT", 0)

    # M2: job submission limits and lifetimes.
    max_upload_bytes: int = env_int("MAX_UPLOAD_BYTES", 10 * 1024 * 1024)
    job_ttl_seconds: int = env_int("JOB_TTL_SECONDS", 3600)
    job_max_attempts: int = env_int("JOB_MAX_ATTEMPTS", 3)
    # M3.3: a worker's lease on a claimed job lasts JOB_LEASE_SECONDS and is
    # renewed every JOB_LEASE_RENEW_INTERVAL_SECONDS while inference runs, so a
    # crashed worker's job is recovered within about one lease. Renewal stops
    # after JOB_MAX_PROCESSING_SECONDS so a hung job is eventually released.
    # The combination is validated by `HeartbeatTiming` when the worker starts.
    job_lease_seconds: int = env_int("JOB_LEASE_SECONDS", 30)
    job_lease_renew_interval_seconds: int = env_int("JOB_LEASE_RENEW_INTERVAL_SECONDS", 10)
    job_max_processing_seconds: int = env_int("JOB_MAX_PROCESSING_SECONDS", 300)

    # M2: Redis (job records). Defaults match docker-compose.yml.
    redis_host: str = os.getenv("REDIS_HOST", "127.0.0.1")
    redis_port: int = env_int("REDIS_PORT", 6379)
    redis_db: int = int(os.getenv("REDIS_DB", "0"))
    redis_password: str = field(default=os.getenv("REDIS_PASSWORD", ""), repr=False)
    redis_timeout_seconds: int = env_int("REDIS_TIMEOUT_SECONDS", 2)

    # M2: RabbitMQ (job queue). Defaults match docker-compose.yml.
    rabbitmq_host: str = os.getenv("RABBITMQ_HOST", "127.0.0.1")
    rabbitmq_port: int = env_int("RABBITMQ_PORT", 5672)
    rabbitmq_vhost: str = os.getenv("RABBITMQ_VHOST", "/")
    rabbitmq_user: str = os.getenv("RABBITMQ_USER", "")
    rabbitmq_password: str = field(default=os.getenv("RABBITMQ_PASSWORD", ""), repr=False)
    rabbitmq_connect_timeout_seconds: int = env_int("RABBITMQ_CONNECT_TIMEOUT_SECONDS", 3)
    publish_confirm_timeout_seconds: int = env_int("PUBLISH_CONFIRM_TIMEOUT_SECONDS", 5)
    job_exchange: str = os.getenv("JOB_EXCHANGE", "ml.jobs")
    job_queue: str = os.getenv("JOB_QUEUE", "ml.jobs.image_classification")
    job_routing_key: str = os.getenv("JOB_ROUTING_KEY", "image_classification")

    # M3.1: dead-lettering. Messages the worker rejects (permanent failures,
    # malformed bodies) are routed by RabbitMQ to this exchange and queue.
    job_dead_letter_exchange: str = os.getenv("JOB_DEAD_LETTER_EXCHANGE", "ml.jobs.dlx")
    job_dead_letter_queue: str = os.getenv("JOB_DEAD_LETTER_QUEUE", "ml.jobs.dead")
    job_dead_letter_routing_key: str = os.getenv(
        "JOB_DEAD_LETTER_ROUTING_KEY", "image_classification.dead"
    )
    job_dead_letter_max_length: int = env_int("JOB_DEAD_LETTER_MAX_LENGTH", 10000)

    # M3.2: delayed retries. One durable delay queue per delay, named
    # "<prefix>.<delay>ms" with a fixed message TTL; expired messages return
    # to the job exchange. Retry delays are used per attempt (1st, 2nd, ...);
    # the busy delay is used when another worker holds the job's lease.
    job_delay_queue_prefix: str = os.getenv("JOB_DELAY_QUEUE_PREFIX", "ml.jobs.delay")
    job_retry_delays_ms: tuple[int, ...] = env_int_list("JOB_RETRY_DELAYS_MS", (5000, 15000))
    job_busy_delay_ms: int = env_int("JOB_BUSY_DELAY_MS", 5000)

    # M3.4: recovery sweep run by `python -m app.workers.maintenance`. Every
    # JOB_RECOVERY_INTERVAL_SECONDS it republishes QUEUED jobs untouched for
    # JOB_RECOVERY_QUEUED_STALE_SECONDS and PROCESSING jobs whose lease expired
    # JOB_RECOVERY_PROCESSING_GRACE_SECONDS ago, at most once per
    # JOB_RECOVERY_REMARK_INTERVAL_SECONDS per job and at most
    # JOB_RECOVERY_MAX_MARKS_PER_SWEEP jobs per sweep (SCAN COUNT
    # JOB_RECOVERY_SCAN_COUNT). All must be positive integers.
    job_recovery_interval_seconds: int = env_int("JOB_RECOVERY_INTERVAL_SECONDS", 60)
    job_recovery_queued_stale_seconds: int = env_int("JOB_RECOVERY_QUEUED_STALE_SECONDS", 300)
    job_recovery_processing_grace_seconds: int = env_int("JOB_RECOVERY_PROCESSING_GRACE_SECONDS", 60)
    job_recovery_remark_interval_seconds: int = env_int("JOB_RECOVERY_REMARK_INTERVAL_SECONDS", 300)
    job_recovery_max_marks_per_sweep: int = env_int("JOB_RECOVERY_MAX_MARKS_PER_SWEEP", 100)
    job_recovery_scan_count: int = env_int("JOB_RECOVERY_SCAN_COUNT", 100)

    # M3R: Redis token-bucket rate limit for `POST /v1/jobs` and
    # `POST /v1/predict`, one bucket per client IP. Each bucket holds at most
    # RATE_LIMIT_CAPACITY tokens and regains RATE_LIMIT_REFILL_PER_SECOND per
    # second; both must be positive integers. When enabled, both routes need
    # Redis and answer 503 if it is unreachable (fail-closed). When disabled,
    # no limiter Redis client is created and no request is limited.
    rate_limit_enabled: bool = env_bool("RATE_LIMIT_ENABLED", True)
    rate_limit_capacity: int = env_int("RATE_LIMIT_CAPACITY", 10)
    rate_limit_refill_per_second: int = env_int("RATE_LIMIT_REFILL_PER_SECOND", 2)

    @property
    def grpc_max_message_bytes(self) -> int:
        """Largest gRPC message the worker server and its clients accept.

        Derived from `max_upload_bytes` plus a 1 MiB margin for the Protobuf
        envelope, so any image the API accepts also fits in a `PredictRequest`
        and the two limits can never drift apart. Read by
        `app.workers.inference_server` and `scripts/grpc_predict_smoke.py` when
        building gRPC options.
        """
        return self.max_upload_bytes + GRPC_MESSAGE_MARGIN_BYTES


settings = Settings()
