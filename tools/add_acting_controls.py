# /// script
# requires-python = "==3.11.*"
# dependencies = [
#     "numpy==2.4.6",
#     "onnx==1.24.0",
#     "protobuf==7.37.1",
# ]
# ///
"""Adds pitch controls to the Kokoro speech model.

Kokoro decides the pitch of every moment before it makes the sound. This inserts a few
operations after that decision, steered by two new inputs:

- ``pitch_scale`` multiplies the pitch.
- ``pitch_range`` widens (above 1) or flattens (below 1) the melody around its average.

Without these inputs the model speaks exactly as before. The application itself does not need
the packages above, so uv installs them into a separate place:
``uv run tools/add_acting_controls.py input output``. The versions are fixed so that everybody
gets exactly the same file.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import GraphProto, NodeProto, TensorProto, helper, numpy_helper

PITCH_OUTPUT = "/F0_proj/Conv_output_0"
# Pitch is in hertz and close to 0 where there is no voice.
VOICED_ABOVE_HZ = 30.0
CONTROLS = {"pitch_scale": 1.0, "pitch_range": 1.0}


def pitch_nodes(raw: str) -> list[NodeProto]:
    """Return ``(raw + (pitch_range - 1) * (raw - average) * voiced) * pitch_scale``.

    Written this way, neutral controls change not a single number.
    """
    nodes = [
        ("Greater", [raw, "voiced_above_hz"], "is_voiced"),
        ("Cast", ["is_voiced"], "voiced"),
        ("Mul", [raw, "voiced"], "voiced_pitch"),
        ("ReduceSum", ["voiced_pitch"], "pitch_sum"),
        ("ReduceSum", ["voiced"], "voiced_count"),
        ("Max", ["voiced_count", "one"], "voiced_divisor"),
        ("Div", ["pitch_sum", "voiced_divisor"], "average_pitch"),
        ("Sub", [raw, "average_pitch"], "above_average"),
        ("Sub", ["pitch_range", "one"], "widening"),
        ("Mul", ["above_average", "widening"], "widened"),
        ("Mul", ["widened", "voiced"], "widened_voiced"),
        ("Add", [raw, "widened_voiced"], "wider_pitch"),
        ("Mul", ["wider_pitch", "pitch_scale"], PITCH_OUTPUT),
    ]
    return [_node(*node) for node in nodes]


def _node(operation: str, inputs: list[str], output: str) -> NodeProto:
    attributes = {"to": TensorProto.FLOAT} if operation == "Cast" else {}
    return helper.make_node(operation, inputs, [output], f"/acting/{output}", **attributes)


def _insert_after_pitch(graph: GraphProto, nodes: list[NodeProto], raw: str) -> None:
    """Let ``nodes`` turn the model's own pitch into what the rest of the graph reads."""
    index, producer = next((i, n) for i, n in enumerate(graph.node) if PITCH_OUTPUT in n.output)
    producer.output[list(producer.output).index(PITCH_OUTPUT)] = raw
    for offset, node in enumerate(nodes, 1):
        graph.node.insert(index + offset, node)


def add_controls(model: onnx.ModelProto) -> None:
    """Change the model in place."""
    graph = model.graph
    _insert_after_pitch(graph, pitch_nodes("raw_pitch"), "raw_pitch")
    constants = {"voiced_above_hz": VOICED_ABOVE_HZ, "one": 1.0}
    for name, value in {**constants, **CONTROLS}.items():
        graph.initializer.append(numpy_helper.from_array(np.array([value], np.float32), name))
    # An input that also has a stored value may be left out, and then takes that value.
    for name in CONTROLS:
        graph.input.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, [1]))


def main(source: Path, target: Path) -> None:
    """Write a copy of the model that has the controls."""
    model = onnx.load(source)
    add_controls(model)
    onnx.checker.check_model(model)
    onnx.save(model, target)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
