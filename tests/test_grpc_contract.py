"""Tests for the M4.0 gRPC contract (`proto/inference.proto`) and its generated code.

They check that the generated modules in `app/generated/` import from the
project root, that the messages and services have the agreed fields, numbers,
types and methods, that the stubs and servicer helpers exist, and that the
generated files are still exactly what `grpc_tools.protoc` produces from the
current `.proto` file. No gRPC server is started and no network call is made.
"""

import subprocess
import sys
from pathlib import Path

import grpc
import pytest
from google.protobuf.descriptor import FieldDescriptor

from app.generated import inference_pb2, inference_pb2_grpc

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROTO_DIR = PROJECT_ROOT / "proto"
GENERATED_DIR = PROJECT_ROOT / "app" / "generated"
PACKAGE = "mlserving.inference.v1"

# (field name, number, protobuf type, repeated?) per message, as agreed for M4.0
# (HeartbeatRequest.address added in M4.4).
EXPECTED_FIELDS = {
    "PredictRequest": [
        ("job_id", 1, FieldDescriptor.TYPE_STRING, False),
        ("image", 2, FieldDescriptor.TYPE_BYTES, False),
    ],
    "Prediction": [
        ("label", 1, FieldDescriptor.TYPE_STRING, False),
        ("score", 2, FieldDescriptor.TYPE_DOUBLE, False),
    ],
    "PredictResponse": [
        ("job_id", 1, FieldDescriptor.TYPE_STRING, False),
        ("predictions", 2, FieldDescriptor.TYPE_MESSAGE, True),
    ],
    "HealthRequest": [],
    "HealthResponse": [("status", 1, FieldDescriptor.TYPE_ENUM, False)],
    "HeartbeatRequest": [
        ("worker_id", 1, FieldDescriptor.TYPE_STRING, False),
        ("active_jobs", 2, FieldDescriptor.TYPE_UINT32, False),
        ("capacity", 3, FieldDescriptor.TYPE_UINT32, False),
        ("address", 4, FieldDescriptor.TYPE_STRING, False),
    ],
    "HeartbeatResponse": [("accepted", 1, FieldDescriptor.TYPE_BOOL, False)],
}

# service -> {method: (request type, response type)}; all methods are unary.
EXPECTED_SERVICES = {
    "Inference": {
        "Predict": ("PredictRequest", "PredictResponse"),
        "Health": ("HealthRequest", "HealthResponse"),
    },
    "WorkerManager": {"Heartbeat": ("HeartbeatRequest", "HeartbeatResponse")},
}


class FakeServicerContext:
    """Minimal stand-in for `grpc.ServicerContext` used by the servicer tests.

    Passed to the generated base servicer methods, which only call
    `set_code` and `set_details`; it records both so tests can assert that
    an unimplemented method reports UNIMPLEMENTED.
    """

    def __init__(self) -> None:
        """Start with no status code or details recorded."""
        self.code = None
        self.details = None

    def set_code(self, code) -> None:
        """Record the gRPC status code set by the servicer."""
        self.code = code

    def set_details(self, details) -> None:
        """Record the status details set by the servicer."""
        self.details = details


def is_repeated(field: FieldDescriptor) -> bool:
    """Return True if a field descriptor is a repeated field.

    Called by `test_message_fields_match_contract`; uses `is_repeated` when the
    installed protobuf provides it and falls back to the older `label` check.
    """
    if hasattr(field, "is_repeated"):
        return field.is_repeated
    return field.label == FieldDescriptor.LABEL_REPEATED


def normalized(path: Path) -> bytes:
    """Read a file's bytes with CRLF turned into LF.

    Called by `test_generated_code_matches_proto` so a Git checkout that
    converts line endings on Windows does not count as a difference.
    """
    return path.read_bytes().replace(b"\r\n", b"\n")


def test_file_descriptor_uses_expected_package_and_path():
    """The generated module describes `app/generated/inference.proto` in the agreed package."""
    descriptor = inference_pb2.DESCRIPTOR
    assert descriptor.package == PACKAGE
    assert descriptor.name == "app/generated/inference.proto"


@pytest.mark.parametrize("message_name", sorted(EXPECTED_FIELDS))
def test_message_fields_match_contract(message_name):
    """Each message has exactly the agreed field names, numbers, types and cardinality."""
    descriptor = inference_pb2.DESCRIPTOR.message_types_by_name[message_name]
    actual = [(f.name, f.number, f.type, is_repeated(f)) for f in descriptor.fields]
    assert actual == EXPECTED_FIELDS[message_name]


def test_no_unexpected_messages():
    """The contract defines only the agreed messages."""
    assert set(inference_pb2.DESCRIPTOR.message_types_by_name) == set(EXPECTED_FIELDS)


def test_predict_messages_round_trip_through_bytes():
    """PredictRequest and PredictResponse keep their values through serialization."""
    request = inference_pb2.PredictRequest(job_id="0f8fad5b-d9cb-469f-a165-70867728950e", image=b"\x89PNG\x00\xff")
    decoded_request = inference_pb2.PredictRequest.FromString(request.SerializeToString())
    assert decoded_request == request
    assert decoded_request.image == b"\x89PNG\x00\xff"

    response = inference_pb2.PredictResponse(
        job_id=request.job_id,
        predictions=[
            inference_pb2.Prediction(label="tabby", score=0.8125),
            inference_pb2.Prediction(label="tiger cat", score=0.1),
        ],
    )
    decoded_response = inference_pb2.PredictResponse.FromString(response.SerializeToString())
    assert [(p.label, p.score) for p in decoded_response.predictions] == [("tabby", 0.8125), ("tiger cat", 0.1)]


def test_heartbeat_messages_round_trip_and_reject_negative_counts():
    """Heartbeat messages round-trip, and the uint32 counts refuse negative values."""
    request = inference_pb2.HeartbeatRequest(
        worker_id="worker-1", active_jobs=3, capacity=8, address="127.0.0.1:50051"
    )
    assert inference_pb2.HeartbeatRequest.FromString(request.SerializeToString()) == request
    assert inference_pb2.HeartbeatResponse.FromString(
        inference_pb2.HeartbeatResponse(accepted=True).SerializeToString()
    ).accepted is True
    with pytest.raises(ValueError):
        inference_pb2.HeartbeatRequest(active_jobs=-1)


def test_heartbeat_address_is_field_4_and_backward_compatible():
    """`address` (M4.4) is string field 4; messages without it still decode unchanged.

    A heartbeat encoded before M4.4 (fields 1-3 only) must parse with an empty
    address and the same values, and an M4.4 heartbeat's fields 1-3 must use
    exactly the bytes of the old encoding, so old and new peers interoperate.
    """
    field = inference_pb2.HeartbeatRequest.DESCRIPTOR.fields_by_name["address"]
    assert (field.number, field.type) == (4, FieldDescriptor.TYPE_STRING)

    old_bytes = inference_pb2.HeartbeatRequest(worker_id="w", active_jobs=1, capacity=4).SerializeToString()
    decoded = inference_pb2.HeartbeatRequest.FromString(old_bytes)
    assert (decoded.worker_id, decoded.active_jobs, decoded.capacity, decoded.address) == ("w", 1, 4, "")

    new_bytes = inference_pb2.HeartbeatRequest(
        worker_id="w", active_jobs=1, capacity=4, address="127.0.0.1:50051"
    ).SerializeToString()
    assert new_bytes.startswith(old_bytes)
    assert new_bytes[len(old_bytes)] == (4 << 3) | 2  # field 4, length-delimited


def test_worker_manager_heartbeat_method_path_is_unchanged():
    """The Heartbeat RPC keeps its full method path, so existing clients still reach it."""
    method = inference_pb2.DESCRIPTOR.services_by_name["WorkerManager"].methods_by_name["Heartbeat"]
    assert method.full_name == f"{PACKAGE}.WorkerManager.Heartbeat"
    source = (GENERATED_DIR / "inference_pb2_grpc.py").read_text(encoding="utf-8")
    assert f"'/{PACKAGE}.WorkerManager/Heartbeat'" in source


def test_serving_status_enum_and_default():
    """ServingStatus has the agreed values, and an unset status reads as UNSPECIFIED (0)."""
    enum = inference_pb2.ServingStatus
    assert {name: enum.Value(name) for name in enum.keys()} == {
        "SERVING_STATUS_UNSPECIFIED": 0,
        "SERVING": 1,
        "NOT_SERVING": 2,
    }
    assert inference_pb2.HealthResponse().status == inference_pb2.SERVING_STATUS_UNSPECIFIED
    assert inference_pb2.HealthResponse(status=inference_pb2.SERVING).status == 1


def test_services_and_methods_match_contract():
    """Both services expose exactly the agreed unary methods with the agreed types."""
    services = inference_pb2.DESCRIPTOR.services_by_name
    assert set(services) == set(EXPECTED_SERVICES)
    for service_name, methods in EXPECTED_SERVICES.items():
        service = services[service_name]
        assert service.full_name == f"{PACKAGE}.{service_name}"
        actual = {
            m.name: (m.input_type.name, m.output_type.name)
            for m in service.methods
        }
        assert actual == methods
        for method in service.methods:
            assert not method.client_streaming and not method.server_streaming


def test_client_stubs_expose_every_method():
    """The generated stubs build on a channel and expose one callable per RPC.

    The channel is lazy: nothing listens on the address and no call is made.
    """
    channel = grpc.insecure_channel("127.0.0.1:1")
    try:
        inference_stub = inference_pb2_grpc.InferenceStub(channel)
        manager_stub = inference_pb2_grpc.WorkerManagerStub(channel)
        assert callable(inference_stub.Predict)
        assert callable(inference_stub.Health)
        assert callable(manager_stub.Heartbeat)
    finally:
        channel.close()


@pytest.mark.parametrize(
    ("servicer_class", "method_name", "request_message"),
    [
        (inference_pb2_grpc.InferenceServicer, "Predict", inference_pb2.PredictRequest()),
        (inference_pb2_grpc.InferenceServicer, "Health", inference_pb2.HealthRequest()),
        (inference_pb2_grpc.WorkerManagerServicer, "Heartbeat", inference_pb2.HeartbeatRequest()),
    ],
)
def test_base_servicers_report_unimplemented(servicer_class, method_name, request_message):
    """Unoverridden servicer methods set UNIMPLEMENTED and raise NotImplementedError."""
    context = FakeServicerContext()
    with pytest.raises(NotImplementedError):
        getattr(servicer_class(), method_name)(request_message, context)
    assert context.code == grpc.StatusCode.UNIMPLEMENTED


def test_server_registration_helpers_exist():
    """The generated `add_*Servicer_to_server` helpers are present for both services."""
    assert callable(inference_pb2_grpc.add_InferenceServicer_to_server)
    assert callable(inference_pb2_grpc.add_WorkerManagerServicer_to_server)


def test_generated_code_matches_proto(tmp_path):
    """The committed stubs equal a fresh `grpc_tools.protoc` run on the current `.proto`.

    Fails when someone edits `proto/inference.proto` without regenerating, or
    edits the generated files by hand. Uses the same command as the README.
    """
    result = subprocess.run(
        [
            sys.executable, "-m", "grpc_tools.protoc",
            f"--proto_path=app/generated={PROTO_DIR}",
            f"--python_out={tmp_path}",
            f"--grpc_python_out={tmp_path}",
            "app/generated/inference.proto",
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    for name in ("inference_pb2.py", "inference_pb2_grpc.py"):
        assert normalized(tmp_path / "app" / "generated" / name) == normalized(GENERATED_DIR / name), (
            f"{name} is out of date; regenerate it with the command in proto/inference.proto."
        )


def test_generated_package_does_not_import_torch():
    """Importing the generated code loads grpc and protobuf only, never torch.

    Runs in a fresh interpreter so modules imported by other tests do not count.
    """
    code = (
        "import sys; import app.generated.inference_pb2_grpc; "
        "print('torch' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "False"
