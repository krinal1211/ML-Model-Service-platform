# M0 architecture notes

M0 establishes only the HTTP application shell. Uvicorn is the ASGI server that accepts local HTTP connections, and FastAPI routes each request. The `/health` route returns a small Pydantic-validated JSON response.

Application metadata is held in `app.core.config`; the API route lives under `app.api.routes`; response models live in `app.schemas`. `app.services` is reserved for business logic when later milestones need it. There is no model, queue, worker, database, or background processing in M0.

```text
Client -> Uvicorn -> FastAPI app -> /health router -> HealthResponse -> JSON
```
