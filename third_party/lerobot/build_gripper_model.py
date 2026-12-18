"""Regenerate the Hub models from the original G1 model and HIW-500 Dex1-1 URDF.

Run with Python 3.10+. No MuJoCo import is needed to regenerate the XML.
Source files remain unchanged. See README.md for provenance.
"""
from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
SOURCE_URDF = ROOT / "reference/hiw500/assets/dex1_1/g1_29dof_mode_15_with_dex1_1.urdf"


def write_xml(root, path):
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def add_inertial(body, link):
    """Keep the full URDF tensor, including off-diagonal terms."""
    src = link.find("inertial")
    origin = src.find("origin")
    assert origin.get("rpy", "0 0 0") == "0 0 0"
    inertia = src.find("inertia")
    old = body.find("inertial")
    if old is not None:
        body.remove(old)
    body.insert(0, ET.Element("inertial", {
        "pos": origin.get("xyz"),
        "mass": src.find("mass").get("value"),
        "fullinertia": " ".join(inertia.get(k) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")),
    }))


def add_gripper(root, urdf, side, closure_trim):
    wrist = root.find(f'.//body[@name="{side}_wrist_yaw_link"]')
    # The old wrist inertial includes the old palm. Restore the bare wrist.
    add_inertial(wrist, urdf.find(f'link[@name="{side}_wrist_yaw_link"]'))
    for child in list(wrist):
        if child.tag == "body" and child.get("name", "").startswith(side + "_hand_"):
            wrist.remove(child)
        elif child.tag == "geom" and "hand_palm" in child.get("mesh", ""):
            wrist.remove(child)

    mount = urdf.find(f'joint[@name="{side}_base_joint"]')
    base = ET.SubElement(wrist, "body", name=f"{side}_dex1_base_link", pos=mount.find("origin").get("xyz"))
    links = {link.get("name"): link for link in urdf.findall("link")}
    for part, body in [("base", base)] + [
        (f"finger_{k}", ET.SubElement(base, "body", name=f"{side}_dex1_finger_link_{k}")) for k in (1, 2)
    ]:
        link = links[body.get("name")]
        add_inertial(body, link)
        for kind in ("visual", "collision"):
            source = link.find(kind)
            filename = Path(source.find("geometry/mesh").get("filename")).name
            name = Path(filename).stem
            attributes = {
                "name": f"{side}_dex1_{part}_{kind}", "type": "mesh", "mesh": name,
                "pos": source.find("origin").get("xyz", "0 0 0"),
                "group": "1" if kind == "visual" else "3",
            }
            if kind == "visual":
                attributes.update(contype="0", conaffinity="0", density="0", rgba=source.find("material/color").get("rgba"))
            else:
                attributes.update(friction="1 0.005 0.0001", condim="4", rgba="0.25 0.25 0.25 1")
            ET.SubElement(body, "geom", attributes)
        if part == "base":
            continue
        k = part[-1]
        name = f"{side}_dex1_finger_joint_{k}"
        joint = urdf.find(f'joint[@name="{name}"]')
        limits = joint.find("limit")
        lower = -0.023 if closure_trim else float(limits.get("lower"))
        travel = f"{lower} {limits.get('upper')}"
        ET.SubElement(body, "joint", name=name, type="slide", axis=joint.find("axis").get("xyz"),
                      range=travel, damping="0.2", armature="0.001", limited="true")
        ET.SubElement(root.find("actuator"), "motor", name=name, joint=name,
                      ctrlrange="-20 20", ctrllimited="true",
                      forcerange="-20 20", forcelimited="true")
        for tag, suffix in (("jointpos", "pos"), ("jointvel", "vel"), ("jointactuatorfrc", "force")):
            ET.SubElement(root.find("sensor"), tag, name=name + "_" + suffix, joint=name)

    # Exact camera configuration from HIW-500 model_builder.ONROBOT_CAMERAS.
    # The repo explicitly calls these approximate, uncalibrated extrinsics.
    length = math.hypot(0.75, 0.66)
    ET.SubElement(base, "camera", name=f"{side}_wrist_cam", mode="fixed",
                  pos="0.05 0 0.075", xyaxes=f"0 -1 0 {0.66/length:.12g} 0 {0.75/length:.12g}", fovy="95")
    ET.SubElement(base, "site", name=f"{side}_grasp_site", pos="0.12 0 0", size="0.003",
                  rgba="0.1 0.8 0.6 0", group="4")


def write_scene(model_file, filename):
    # Keep the existing floor, lighting, global camera and simulation scene.
    scene = ET.parse(ASSETS / "scene_43dof.xml").getroot()
    scene.find("include").set("file", model_file)
    scene.set("model", Path(model_file).stem + " scene")
    scene.find("visual/global").set("offwidth", "640")
    scene.find("visual/global").set("offheight", "480")
    write_xml(scene, ASSETS / filename)


def build(closure_trim=True):
    urdf = ET.parse(SOURCE_URDF).getroot()
    root = ET.parse(ASSETS / "g1_29dof_with_hand.xml").getroot()
    root.set("model", "g1_29dof_with_grippers")
    root.insert(1, ET.Element("option", timestep="0.004", integrator="implicitfast"))
    root.find("compiler").set("meshdir", ".")
    for mesh in list(root.find("asset")):
        if "_hand_" in mesh.get("name", ""):
            root.find("asset").remove(mesh)
        else:
            mesh.set("file", "meshes/" + mesh.get("file"))
    for name in ["Dex1_base_link.STL", "Dex1_finger_link_1.STL", "Dex1_finger_link_2.STL", "dex1_col_1.stl", "dex1_col_2.stl"]:
        ET.SubElement(root.find("asset"), "mesh", name=Path(name).stem, file="dex1_1/meshes/" + name)
    for section in ("actuator", "sensor"):
        for element in list(root.find(section)):
            if "_hand_" in element.get("joint", ""):
                root.find(section).remove(element)
    for side in ("left", "right"):
        add_gripper(root, urdf, side, closure_trim)
    # Preserve the Hub's interleaved body/left-hand/right-arm/right-hand order.
    joint_order = {joint.get("name"): i for i, joint in enumerate(root.find("worldbody").iter("joint"))}
    actuator = root.find("actuator")
    actuator[:] = sorted(actuator, key=lambda item: joint_order[item.get("joint")])
    write_xml(root, ASSETS / "g1_29dof_with_grippers.xml")
    write_scene("g1_29dof_with_grippers.xml", "scene_33dof.xml")

    # The original hand files are retained verbatim; this variant adds cameras.
    hands = ET.parse(ASSETS / "g1_29dof_with_hand.xml").getroot()
    for side in ("left", "right"):
        wrist = hands.find(f'.//body[@name="{side}_wrist_yaw_link"]')
        camera = copy.deepcopy(root.find(f'.//camera[@name="{side}_wrist_cam"]'))
        camera.set("pos", "0.0915 0 0.075")  # Includes the Dex1 mount's 0.0415 m offset.
        wrist.append(camera)
    write_xml(hands, ASSETS / "g1_29dof_with_hand_cameras.xml")
    write_scene("g1_29dof_with_hand_cameras.xml", "scene_hands_cameras.xml")

    # The reference URDF names newer body meshes absent from that repository.
    # Graft its Dex1 links onto the matching, portable G1 body URDF instead.
    portable = ET.parse(ASSETS / "g1_body29_hand14.urdf").getroot()
    portable.set("name", "g1_29dof_with_dex1_1")
    for element in list(portable):
        if "_hand_" in element.get("name", ""):
            portable.remove(element)
    for element in urdf:
        name = element.get("name", "")
        if "dex1" in name or name in ("left_base_joint", "right_base_joint"):
            portable.append(copy.deepcopy(element))
    compiler = portable.find("mujoco/compiler")
    if compiler is not None:
        compiler.set("meshdir", ".")
        compiler.set("strippath", "false")
    for mesh in portable.iter("mesh"):
        name = Path(mesh.get("filename")).name
        mesh.set("filename", ("dex1_1/meshes/" if "dex1" in name.lower() else "meshes/") + name)
    write_xml(portable, ASSETS / "g1_29dof_with_dex1_1.urdf")
    print("Generated gripper and hand camera scenes, plus the portable gripper URDF.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-limits", action="store_true", help="Keep the URDF -0.020 m lower limit; leaves a 5.88 mm pad gap.")
    args = parser.parse_args()
    build(closure_trim=not args.official_limits)
