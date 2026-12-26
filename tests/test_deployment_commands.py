"""Guard the API start commands in the deployment files (M3R).

The API's rate limiter keys each bucket on the TCP peer address. Uvicorn would
rewrite that address from `X-Forwarded-For` for trusted peers (by default
127.0.0.1 and ::1), so every API start command must pass `--no-proxy-headers`.
These tests read the three files that start the API in containers and fail if
the flag disappears or the commands drift apart. They read files only; no
Docker, Compose or Kubernetes is needed.
"""

import json
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml", reason="PyYAML (installed with uvicorn[standard]) is needed")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
API_ENTRY = ["python", "-m", "uvicorn", "app.main:app"]
PROXY_FLAG = "--no-proxy-headers"


def dockerfile_ml_command() -> list[str]:
    """Return the default `CMD` of the Dockerfile's `ml` target as a list.

    Called by the tests with no input; reads the root `Dockerfile`, finds the
    `FROM ... AS ml` stage and parses the JSON (exec-form) `CMD` inside it.
    Fails the test if the stage or its `CMD` is missing.
    """
    lines = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8").splitlines()
    in_ml_stage = False
    command: list[str] | None = None
    for line in lines:
        stripped = line.strip()
        if stripped.upper().startswith("FROM "):
            in_ml_stage = stripped.lower().endswith(" as ml")
        elif in_ml_stage and stripped.startswith("CMD "):
            command = json.loads(stripped[len("CMD "):])
    assert command is not None, "the Dockerfile's ml stage has no exec-form CMD"
    return command


def compose_api_command() -> list[str]:
    """Return the `command` of the Compose service `api`.

    Called by the tests with no input; parses `docker-compose.yml` without
    interpolating any variables.
    """
    compose = yaml.safe_load((PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    return compose["services"]["api"]["command"]


def kubernetes_api_command() -> list[str]:
    """Return the container `command` of the Kubernetes Deployment `api`.

    Called by the tests with no input; parses every document in
    `k8s/api.yaml` and picks the Deployment named `api`.
    """
    documents = yaml.safe_load_all((PROJECT_ROOT / "k8s" / "api.yaml").read_text(encoding="utf-8"))
    for document in documents:
        if document and document.get("kind") == "Deployment" and document["metadata"]["name"] == "api":
            return document["spec"]["template"]["spec"]["containers"][0]["command"]
    raise AssertionError("k8s/api.yaml has no Deployment named api")


API_COMMANDS = {
    "Dockerfile ml CMD": dockerfile_ml_command,
    "docker-compose.yml api": compose_api_command,
    "k8s/api.yaml Deployment api": kubernetes_api_command,
}


@pytest.mark.parametrize("source", sorted(API_COMMANDS))
def test_api_command_starts_uvicorn_without_proxy_headers(source: str) -> None:
    """Verify one deployment file starts the API with `--no-proxy-headers`.

    Called by pytest with the name of a command source; asserts the command
    starts uvicorn with `app.main:app` and contains the flag exactly once.
    """
    command = API_COMMANDS[source]()

    assert command[: len(API_ENTRY)] == API_ENTRY
    assert command.count(PROXY_FLAG) == 1


def test_all_api_commands_are_identical() -> None:
    """Verify the image default, Compose and Kubernetes start the API the same way.

    Called by pytest with no input; asserts the three commands are equal, as
    the comments in `docker-compose.yml` and `k8s/api.yaml` state.
    """
    commands = {source: read() for source, read in API_COMMANDS.items()}

    assert len({tuple(command) for command in commands.values()}) == 1, commands


def test_only_the_api_service_uses_the_proxy_flag() -> None:
    """Verify no other Compose service was given the uvicorn-only flag.

    Called by pytest with no input; the other services are not uvicorn
    processes, so the flag there would be a mistake.
    """
    compose = yaml.safe_load((PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    others = {
        name: service.get("command") or []
        for name, service in compose["services"].items()
        if name != "api"
    }

    assert all(PROXY_FLAG not in command for command in others.values()), others
