"""Lower production evaluation graphs using abstract inputs on CPU devices."""

import importlib.util
from pathlib import Path

import pytest

jax = pytest.importorskip("jax")
# Avoid importing the unrelated stdlib trace module.
spec = importlib.util.spec_from_file_location("study_trace", Path(__file__).with_name("trace.py"))
study_trace = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study_trace)
from identities import PARAMS


@pytest.fixture(scope="module")
def mesh():
    return study_trace.engine.device_mesh(jax.devices("cpu")[:8])


@pytest.mark.parametrize("kind", ["ska", "mimo", "siso"])
@pytest.mark.parametrize("task", ["nll", "retrieval"])
def test_256k_shapes(mesh, kind, task):
    info = study_trace.trace(kind, 262144, mesh, task=task)
    assert info["parameters"] == PARAMS[kind]
    assert info["task"] == task and info["replicated_weights"]
    assert not info["compiled"] and not info["executed"]
    assert info["input_shape"] == [mesh.size, 262144]
    assert info["target_shape"] == [mesh.size, 256 if task == "nll" else 8]
    assert info["output_shape"] == ([mesh.size] if task == "nll" else [mesh.size, 10])
    assert info["stablehlo_chars"] > 0
    assert info["all_gathers"] == info["reduce_scatters"] == 0


def test_validation_and_ska_reset(mesh):
    validation = study_trace.trace("mimo", 2048, mesh, task="validate")
    assert validation["input_shape"] == validation["target_shape"] == [2 * mesh.size, 2048]
    assert validation["output_shape"] == [2 * mesh.size]
    intervention = study_trace.trace("ska", 262144, mesh, task="retrieval", reset="last2")
    assert intervention["reset"] == "last2"
    assert intervention["output_shape"] == [mesh.size, 10]


def test_default_training_and_guards(mesh):
    train = study_trace.trace("siso", 8192, mesh)
    assert train["task"] == "train" and train["micro_tokens"] == 8192
    with pytest.raises(RuntimeError, match="actual TPU"):
        study_trace.trace("siso", 2048, mesh, compile_tpu=True, task="nll")
    for kind, length, task, reset in [
        ("ska", 131072, "train", "none"),
        ("mimo", 8192, "retrieval", "both"),
        ("ska", 2048, "nll", "last2"),
        ("ska", 8192, "train", "ska"),
        ("ska", 524288, "nll", "none"),
        ("siso", 9999, "retrieval", "none"),
    ]:
        with pytest.raises(ValueError):
            study_trace.trace(kind, length, mesh, task=task, reset=reset)
