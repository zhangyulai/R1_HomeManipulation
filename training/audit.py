"""Offline audit of sampled reference files, R1 joints and published policy dimensions."""

import hashlib
import json
from xml.etree import ElementTree as ET

import onnx
import yaml

from training.policy import safe, save_json
from training.sources import REPOS


def verify(key):
    base = safe("third_party/" + key)
    data = json.loads(safe(base / "files.json").read_text())
    assert data["repo"] == REPOS[key]
    actual = {}
    for rel, digest in data["tree"].items():
        # Only a small subset of the upstream tree has been materialized.
        file = safe(base / rel)
        if not file.is_file():
            continue
        raw = file.read_bytes()
        assert hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\x00" + raw).hexdigest() == digest
        actual[rel] = hashlib.sha256(raw).hexdigest()
    return dict(repo=data["repo"], commit=data["commit"], sha256=actual)


def read_deploy(name):
    cfg = yaml.safe_load(safe("third_party/" + name).read_text())
    size = sum(len(v["scale"]) * v["history_length"] for v in cfg["observations"].values())
    return dict(input_dim=size, output_dim=len(cfg["joint_ids_map"]), **cfg)


def inspect():
    repositories = {k: verify(k) for k in REPOS}
    prefix = "walk/logs/rsl_rl/unitree_r1_26dof_velocity/2026-02-09_15-06-57"
    onnx_path = safe("third_party/" + prefix + "/exported/policy.onnx")
    graph = onnx.load(onnx_path, load_external_data=False).graph

    def shape(t):
        return [d.dim_value for d in t.type.tensor_type.shape.dim]

    original = read_deploy("mjlab/deploy/robots/r1/config/policy/velocity/v0/params/deploy.yaml")
    exported = read_deploy(prefix + "/params/deploy.yaml")
    assert shape(graph.input[0]) == [1, exported["input_dim"]]
    assert shape(graph.output[0]) == [1, exported["output_dim"]]
    xml = ET.parse(safe("third_party/mjlab/src/assets/robots/unitree_r1/xmls/r1.xml"))
    joints = [j.get("name") for j in xml.findall("worldbody//joint") if j.get("type") != "free"]
    actuators = [
        node.get("joint")
        for node in ET.parse(safe("assets/robots/r1/r1.xml")).findall("actuator/*")
    ]
    assert actuators[:24] == joints and len(joints) == original["output_dim"]
    report = dict(
        repositories=repositories,
        unitree_r1_joint_names=joints,
        xml_actuators=len(xml.findall("actuator/*")),
        home_motor_names=actuators,
        original=original,
        published_onnx=exported,
        onnx_input=shape(graph.input[0]),
        onnx_output=shape(graph.output[0]),
        onnx_ops=[node.op_type for node in graph.node],
    )
    save_json("outputs/reports/training_sources.json", report)
    print("Verified", sum(len(repo["sha256"]) for repo in repositories.values()), "files")
    print(
        "Unitree flat",
        original["input_dim"],
        original["output_dim"],
        "published",
        exported["input_dim"],
        exported["output_dim"],
    )


if __name__ == "__main__":
    inspect()
