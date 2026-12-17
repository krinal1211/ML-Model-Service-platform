# Miniature Distributed ML Model Serving Platform

A local-first M.Tech CSE project that will grow into a miniature distributed machine-learning inference platform. The target is CPU-based development on Windows 11 with an Intel i5-10300H and 8 GB RAM.

## Current status: M0 — Project Foundation

Implemented: a modular FastAPI application, centralized application metadata, a typed health response, and one automated health endpoint test.

Not implemented yet: prediction APIs, models, queues, workers, dynamic batching, result storage, failure recovery, monitoring, autoscaling, containers, and orchestration. These are future milestones.

The technical reference PDF is kept at the project root. Its contents could not be extracted in the current environment because no PDF reader was available and network access prevented installing one.

## Initial architecture

The ASGI server loads `app.main:app`. The entry point reads metadata from `app.core.config` and mounts the health router. The route returns a Pydantic response schema from `app.schemas`. Later milestones can add request routes and business logic in `app.services` without putting that logic in the entry point.

```text
HTTP client -> Uvicorn (ASGI server) -> FastAPI app -> health router -> response schema -> JSON
```

## Folder structure

```text
app/
  api/routes/       HTTP endpoints
  core/             Shared configuration
  schemas/          Pydantic API models
  services/         Business logic as it is introduced
  main.py           FastAPI application entry point
tests/              Automated tests
docs/               Project design notes (for future milestones)
requirements.txt    Python dependencies
README.md           Project guide
```

## Requirements

- Windows 11
- Python 3.11 or newer
- Git (for version control)

## Installation (Windows PowerShell)

From the project folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks virtual environment activation, run this once in the current terminal: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again. Alternatively, use Command Prompt with `.venv\Scripts\activate.bat`.

## Run the application

With the virtual environment active:

```powershell
python -m uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000/health>. The expected response is `{"status":"ok"}`. Interactive API documentation is at <http://127.0.0.1:8000/docs>.

## Run tests

```powershell
python -m pytest
```

The test sends an in-process HTTP request to `/health` and checks its status code and JSON body; no separate server is needed for pytest.
