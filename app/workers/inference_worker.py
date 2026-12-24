"""RabbitMQ consumer that runs MobileNetV2 inference for queued jobs.

Run from the project root (with the containers up and `.env` present):

    python -m app.workers.inference_worker

The worker loads the existing classifier once, takes one message at a time
(prefetch=1), hands each body to `JobProcessor`, and then ACKs, requeues,
rejects or delays it (a delayed retry is a confirmed copy in a delay queue,
published before the original is ACKed). If the process stops mid-job (Ctrl+C, crash, `kill`), the
unacknowledged message is returned to the queue by RabbitMQ automatically.

The consumer loop itself (`consume`, `handle_delivery`, ...) lives in the
torch-free `app.workers.job_consumer` since M4.5e and is re-exported here
unchanged, so existing imports keep working.
"""

import asyncio
import logging

from app.core.config import Settings, settings
from app.models.image_classification_model import MobileNetV2Classifier, configure_torch_threads
from app.services.image_storage import LocalImageStorage
from app.services.inference_service import InferenceService
from app.services.job_queue import JobTopologyMismatchError
from app.services.job_store import JobStore, create_redis_client
from app.workers.job_consumer import (  # re-exported for backward compatibility
    PREFETCH_COUNT,
    RECONNECT_DELAY_SECONDS,
    DelayedPublisher,
    Delivery,
    MessageProcessor,
    consume,
    handle_delivery,
    publish_delayed_copy,
)
from app.workers.job_processor import JobProcessor
from app.workers.lease_heartbeat import HeartbeatTiming

__all__ = [
    "PREFETCH_COUNT",
    "RECONNECT_DELAY_SECONDS",
    "DelayedPublisher",
    "Delivery",
    "MessageProcessor",
    "consume",
    "create_job_processor",
    "handle_delivery",
    "main",
    "publish_delayed_copy",
    "run_worker",
]

logger = logging.getLogger(__name__)


def create_job_processor(config: Settings) -> tuple[JobProcessor, JobStore]:
    """Build the processor with the existing classifier, storage and Redis store.

    Called by `run_worker` once at startup; loads MobileNetV2 a single time
    (reusing `InferenceService` and `MobileNetV2Classifier` unchanged) and
    returns the processor plus the store so it can be closed on exit. The
    lease heartbeat timing is validated before the model is loaded, so bad
    lease settings fail at once with a `ValueError` naming the problem, and
    `TORCH_NUM_THREADS` is applied once before the model loads.
    """
    HeartbeatTiming(
        lease_seconds=config.job_lease_seconds,
        interval_seconds=config.job_lease_renew_interval_seconds,
        max_processing_seconds=config.job_max_processing_seconds,
    )
    configure_torch_threads(config.torch_num_threads)
    store = JobStore(create_redis_client(config), config.job_ttl_seconds)
    processor = JobProcessor(
        store=store,
        storage=LocalImageStorage(config.image_storage_dir),
        inference_service=InferenceService(MobileNetV2Classifier()),
        max_attempts=config.job_max_attempts,
        lease_seconds=config.job_lease_seconds,
        renew_interval_seconds=config.job_lease_renew_interval_seconds,
        max_processing_seconds=config.job_max_processing_seconds,
        retry_delays_ms=config.job_retry_delays_ms,
        busy_delay_ms=config.job_busy_delay_ms,
    )
    return processor, store


async def run_worker(config: Settings = settings) -> None:
    """Run the worker forever, reconnecting to RabbitMQ after connection loss.

    Called by `main` with settings. The model is loaded before connecting, so
    a reconnect never reloads it. An incompatible existing queue is logged
    as an error with the migration instruction (nothing is deleted), and the
    worker keeps retrying so it recovers once the migration is done. Closes
    Redis when the worker stops.
    """
    processor, store = create_job_processor(config)
    logger.info("Model loaded; images from %s.", config.image_storage_dir)
    try:
        while True:
            try:
                await consume(config, processor)
            except asyncio.CancelledError:
                raise
            except JobTopologyMismatchError as exc:
                logger.error("%s Retrying in %.0f s.", exc, RECONNECT_DELAY_SECONDS)
            except Exception:
                logger.warning(
                    "RabbitMQ connection failed or was lost; retrying in %.0f s.",
                    RECONNECT_DELAY_SECONDS,
                    exc_info=True,
                )
            await asyncio.sleep(RECONNECT_DELAY_SECONDS)
    finally:
        await store.close()


def main() -> None:
    """Command-line entry point: configure logging and run until Ctrl+C.

    Called by `python -m app.workers.inference_worker` with no arguments.
    Stopping mid-job is safe: the unacknowledged message is requeued.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        asyncio.run(run_worker())
    except KeyboardInterrupt:
        logger.info("Worker stopped.")


if __name__ == "__main__":
    main()
