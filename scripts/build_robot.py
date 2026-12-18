"""Assemble an R1 EDU robot from pinned Unitree and SONIC sources."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import xml.etree.ElementTree as ET
import argparse
import hashlib
import json
import time
import urllib.request

from scripts.safety import inside as safe

HASHES = json.loads(safe("assets/robots/source_hashes.json").read_text())


def verify_source(path, data):
    if hashlib.sha256(data).hexdigest() != HASHES[path]:
        raise ValueError(f"Checksum mismatch for {path}. No original files replaced.")


def store_generated(path, data):
    """Keep every pre-existing result intact, including user adjustments."""
    dst = safe(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if dst.read_bytes() != data:
            raise FileExistsError(f"{dst} differs from proposed build. Preserving existing result.")
        return
    with dst.open("xb") as out:
        out.write(data)


def fetch(path, url):
    f = safe(path)
    f.parent.mkdir(exist_ok=True, parents=True)
    if f.is_file():
        verify_source(path, f.read_bytes())
        return f
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                data = resp.read()
            verify_source(path, data)
            with f.open("xb") as out:
                out.write(data)
            print(path, len(data), flush=True)
            return f
        except Exception as ex:
            if attempt == 3:
                raise
            print("retry", path, ex, flush=True)
            time.sleep(1 + attempt)


ROS = "https://raw.githubusercontent.com/unitreerobotics/unitree_ros/42af0795621533717003885bdcbe1c88266a1ce4/"
SONIC = "https://raw.githubusercontent.com/Jay-Ye/GR00T-WholeBodyControl-R1/9acf090c028c576f760997643f7082b3bc54c65a/"
URLS = {
    "third_party/sonic/r1.xml": SONIC + "gear_sonic/data/assets/robot_description/mjcf/r1.xml",
    "third_party/sonic/LICENSE": SONIC + "LICENSE",
    "third_party/sonic/simulate.py": SONIC + "r1_port/tools/simulate.py",
    "third_party/sonic/README.md": SONIC + "README.md",
    "third_party/sonic/pyproject.toml": SONIC + "pyproject.toml",
    "third_party/unitree_ros/R1.urdf": ROS + "robots/r1_description/R1.urdf",
    "third_party/unitree_ros/README.md": ROS + "README.md",
    "third_party/unitree_ros/LICENSE": ROS + "LICENSE",
}


def get_robot():
    with ThreadPoolExecutor(9) as pool:
        work = [pool.submit(fetch, k, v) for k, v in URLS.items()]
        r = ET.parse(work[0].result())
        for mesh in r.findall(".//mesh"):
            f = Path(mesh.get("file")).name
            work.append(
                pool.submit(
                    fetch, "assets/robots/r1/meshes/" + f, ROS + "robots/r1_description/meshes/" + f
                )
            )
        for w in work:
            w.result()


def bare():
    root = ET.parse(safe("third_party/sonic/r1.xml")).getroot()
    root.find("compiler").set("meshdir", "meshes")
    ET.SubElement(
        root,
        "option",
        timestep=".002",
        integrator="implicitfast",
        cone="elliptic",
        impratio="10",
        solver="Newton",
        iterations="50",
        tolerance="1e-10",
    )
    urdf = ET.parse(safe("third_party/unitree_ros/R1.urdf")).getroot()
    for j in root.findall(".//joint"):
        if j.get("type") == "free":
            continue
        name = j.get("name")
        lim = urdf.find(f"joint[@name='{name}']/limit")
        j.set("range", lim.get("lower") + " " + lim.get("upper"))
        rng = "-" + lim.get("effort") + " " + lim.get("effort")
        j.set("actuatorfrcrange", rng)
        j.set(
            "armature",
            ".014" if any(s in name for s in ("hip", "ankle", "knee", "waist")) else ".004",
        )
        j.set(
            "damping", ".15" if any(s in name for s in ("hip", "ankle", "knee", "waist")) else ".08"
        )
        motor = root.find(f"actuator/motor[@joint='{name}']")
        motor.set("ctrlrange", rng)
        motor.set("ctrllimited", "true")
    for b in root.findall(".//body"):
        for g in b.findall("geom"):
            if g.get("contype") == "0":
                continue
            if "ankle_roll_link" in b.get("name"):
                b.remove(g)
            else:
                g.set("group", "3")
                g.set("rgba", "0 0 0 0")
    for side in ("left", "right"):
        foot = root.find(f".//body[@name='{side}_ankle_roll_link']")
        ET.SubElement(
            foot,
            "geom",
            name=side + "_foot",
            type="box",
            pos=".04 0 -.04125",
            size=".094 .0355 .012",
            condim="4",
            friction="1.0 .008 .0001",
            solref=".006 1",
            solimp=".95 .99 .001",
            group="3",
            rgba="0 0 0 0",
        )
        ET.SubElement(
            foot, "site", name=side + "_sole", pos=".04 0 -.05325", size=".002", rgba="0 0 0 0"
        )
    return root


def write(root, xml="assets/robots/r1/r1.xml"):
    ET.indent(root, space="  ")
    store_generated(xml, (ET.tostring(root, encoding="unicode") + "\n").encode())


HF = "https://huggingface.co/lerobot/unitree-g1-mujoco/resolve/b00f8b114c3d5d98b44b7ad0285d631af73f4bc5/"
DEXROOT = ROS + "robots/dexterous_hand_description/dex1_1/"
DEXFILES = ("Dex1_base_link.STL", "Dex1_finger_link_1.STL", "Dex1_finger_link_2.STL")


def download_dex(references=False):
    with ThreadPoolExecutor(6) as pool:
        jobs = [
            pool.submit(fetch, "third_party/unitree_ros/" + Path(path).name, DEXROOT + path)
            for path in ["dex1_1.urdf"] + ["meshes/" + f for f in DEXFILES]
        ]
        for p in [
            "README.md",
            "build_gripper_model.py",
            "assets/g1_29dof_with_grippers.xml",
            "assets/g1_29dof_with_dex1_1.urdf",
            "assets/scene_33dof.xml",
            "reference/hiw500/LICENSE",
            "reference/hiw500/NOTICE",
        ] + ["assets/dex1_1/meshes/" + f for f in (*DEXFILES, "dex1_col_1.stl", "dex1_col_2.stl")]:
            ref = "third_party/lerobot/" + Path(p).name
            if references or safe(ref).is_file():
                jobs.append(pool.submit(fetch, ref, HF + p))
        for j in jobs:
            j.result()


def fmt(x):
    return " ".join(f"{f:.10g}" for f in x)


def trim_palm(root, side):
    """Only the wrist shell is retained. Close the cut face with a mount plate."""
    import numpy as np, trimesh

    name = side + "_wrist_roll_link"
    body = root.find(f".//body[@name='{name}']")
    orig = trimesh.load_mesh(safe("assets/robots/r1/meshes/" + name + ".STL"))
    cut = 0.066
    t = orig.triangles
    inside = t[:, :, 0] <= cut
    keep = list(t[inside.all(axis=1)])
    for tri in t[inside.any(axis=1) & ~inside.all(axis=1)]:
        poly = []
        for a, b in zip(tri, np.roll(tri, -1, axis=0)):
            if a[0] <= cut:
                poly.append(a)
            if (a[0] <= cut) != (b[0] <= cut):
                poly.append(a + (b - a) * ((cut - a[0]) / (b[0] - a[0])))
        keep.extend([[poly[0], poly[i], poly[i + 1]] for i in range(1, len(poly) - 1)])
    xyz = np.array(keep).reshape(-1, 3)
    stem = side + "_socket.STL"
    trimmed = trimesh.Trimesh(vertices=xyz, faces=np.arange(len(xyz)).reshape(-1, 3), process=False)
    store_generated("assets/robots/r1/meshes/" + stem, trimmed.export(file_type="stl"))
    root.find(f"./asset/mesh[@name='{name}']").set("file", stem)
    # Estimate the inertia of the retained motor housing from its convex shell.
    hull = trimmed.convex_hull
    inertia = body.find("inertial")
    mass = float(inertia.get("mass")) * hull.volume / orig.convex_hull.volume
    hull.density = mass / hull.volume
    inertia.attrib.clear()
    inertia.set("mass", str(mass))
    inertia.set("pos", fmt(hull.center_mass))
    inertia.set("fullinertia", fmt(hull.moment_inertia[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]))
    ET.SubElement(
        body,
        "geom",
        type="cylinder",
        fromto=".063 0 0 .067 0 0",
        size=".029",
        group="1",
        contype="0",
        conaffinity="0",
        density="0",
        rgba=".26 .29 .32 1",
    )
    return body


def coupled():
    from scripts import wrist_modules

    root = bare()
    wrist_modules.assets(root, store_generated)
    dex = ET.parse(safe("third_party/unitree_ros/dex1_1.urdf"))
    for name in DEXFILES:
        store_generated(
            "assets/robots/dex1/" + name, safe("third_party/unitree_ros/" + name).read_bytes()
        )
        ET.SubElement(root.find("asset"), "mesh", name=Path(name).stem, file="../../dex1/" + name)
    vis = dict(type="mesh", density="0", group="1", contype="0", conaffinity="0")
    col = dict(group="3", rgba="0 0 0 0")

    def link(parent, name, side, pos):
        b = ET.SubElement(parent, "body", pos=pos, name=side + "_" + name)
        desc = dex.find(f"./link[@name='{name}']")
        j = desc.find("inertial")
        ET.SubElement(
            b,
            "inertial",
            pos=j.find("origin").get("xyz"),
            mass=j.find("mass").get("value"),
            fullinertia=" ".join(
                j.find("inertia").get(k) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")
            ),
        )
        ET.SubElement(
            b, "geom", mesh=name, rgba=desc.find("visual/material/color").get("rgba"), **vis
        )
        return b

    for side in ("left", "right"):
        wrist = trim_palm(root, side)
        base = link(wrist, "Dex1_base_link", side, ".066 0 0")
        ET.SubElement(
            base, "geom", name=side + "_dex_housing", type="mesh", mesh="Dex1_base_link", **col
        )
        ET.SubElement(
            base, "site", name=side + "_gripper_tcp", pos=".115 0 0", size=".002", rgba="0 0 0 0"
        )
        wrist_modules.attach(base, side)
        for k, s in [(1, -1), (2, 1)]:
            finger = side + f"_finger_{k}"
            src = dex.find(f"./joint[@name='Dex1_finger_joint_{k}']")
            off = list(map(float, src.find("origin").get("xyz").split()))
            off[1] += s * 0.001
            b = link(base, "Dex1_finger_link_" + str(k), side, fmt(off))
            # The unmodified Dex1 STL gripping face has a one-degree taper.
            # Align the mesh face to the plane y=0 at zero opening. The joint,
            # collision pad and inertial frame remain in their calibrated poses.
            visual = b.find("geom[@type='mesh']")
            visual.set("pos", fmt([0.000433879, -s * 0.001392083, 0.0]))
            visual.set("quat", fmt([0.999961923, 0.0, 0.0, s * 0.0087265355]))
            ET.SubElement(
                b,
                "joint",
                name=finger,
                type="slide",
                axis=src.find("axis").get("xyz"),
                range="0 .0425",
                limited="true",
                damping="1",
                armature=".004",
            )
            ET.SubElement(
                root.find("actuator"),
                "motor",
                name=finger,
                joint=finger,
                gear="1",
                ctrlrange="-30 30",
                forcerange="-30 30",
                ctrllimited="true",
                forcelimited="true",
            )
            # Pad positions in Dex1 frame are measured from its longitudinal axis.
            xyz = fmt([0.115 - off[0], s * 0.006 - off[1], -off[2]])
            ET.SubElement(
                b,
                "geom",
                type="box",
                name=side + f"_pad_{k}",
                pos=xyz,
                size=".026 .006 .0145",
                condim="4",
                friction="1.55 .011 .0001",
                solref=".004 1",
                solimp=".97 .996 .0005",
                priority="2",
                **col,
            )
            # The stock Dex1 mesh is the only visible finger surface.
            ET.SubElement(
                b,
                "geom",
                type="box",
                name=side + f"_carrier_{k}",
                pos=fmt([0.081 - off[0], s * 0.0115 - off[1], -off[2]]),
                size=".008 .0045 .014",
                **col,
            )
    head = root.find(".//body[@name='head_yaw_link']")
    ET.SubElement(
        head,
        "camera",
        name="head_camera",
        pos=".098 0 .004",
        xyaxes="0 -1 0 .469 0 .883",
        fovy="90",
    )
    return root


def verify_model():
    """Check inertial validity, named limits, finger geometry and actuator response."""
    import mujoco as mj
    import numpy as np
    import yaml

    src = ET.parse(safe("third_party/unitree_ros/R1.urdf"))
    path = safe("assets/robots/r1/r1.xml")
    bare_path = safe("assets/robots/r1/bare.xml")
    m = mj.MjModel.from_xml_path(str(path))
    body = mj.MjModel.from_xml_path(str(bare_path))
    report = {
        "mujoco": mj.__version__,
        "xml_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "nu": m.nu,
        "nq": m.nq,
        "nv": m.nv,
        "hinges": int(np.sum(m.jnt_type == mj.mjtJoint.mjJNT_HINGE)),
        "sliders": int(np.sum(m.jnt_type == mj.mjtJoint.mjJNT_SLIDE)),
        "body_only_mass_kg": float(body.body_mass.sum()),
        "mass_kg": float(m.body_mass.sum()),
        "bodies": {},
        "tcp": {},
        "sole": {},
        "independent_motor_speed_after_step": {},
        "pad_clearance_m": {},
    }
    assert (body.nq, body.nv, body.nu) == (33, 32, 26)
    assert (m.nq, m.nv, m.nu, report["hinges"], report["sliders"]) == (37, 36, 30, 26, 4)
    assert m.jnt_type[0] == mj.mjtJoint.mjJNT_FREE
    assert len(set(m.actuator_trnid[:, 0])) == m.nu
    assert m.neq == 0 and m.nexclude == 0
    assert np.all(m.body_inertia[1:] > 0.0)
    assert np.all(m.body_mass[1:] > 0.0)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    assert d.ncon == 0
    report.update(
        excluded_pairs=m.nexclude,
        contacts_at_reset=d.ncon,
        cameras=[m.camera(i).name for i in range(m.ncam)],
    )
    for k in range(1, m.nbody):
        report["bodies"][m.body(k).name] = {
            "mass": float(m.body_mass[k]),
            "inertia": m.body_inertia[k].tolist(),
            "ipos": m.body_ipos[k].tolist(),
            "iquat": m.body_iquat[k].tolist(),
        }
    cfg = dict(
        model="Unitree R1 EDU + 2 x Dex1-1",
        xml="assets/robots/r1/r1.xml",
        joint_order="actuator",
        torque_control="controllers/whole_body.py",
        gripper_control="controllers/gripper.py",
        joints={},
    )
    for i, j in enumerate(m.actuator_trnid[:, 0]):
        name = m.joint(j).name
        qi, vi = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
        limits = m.jnt_range[j]
        limit = float(m.actuator_ctrlrange[i, 1])
        row = dict(
            actuator=m.actuator(i).name,
            ctrl=i,
            qpos=qi,
            qvel=vi,
            type="hinge" if i < 26 else "slide",
            range=limits.tolist(),
            armature=float(m.dof_armature[vi]),
            damping=float(m.dof_damping[vi]),
        )
        if i < 26:
            official = src.find(f"./joint[@name='{name}']/limit")
            assert np.allclose(limits, [float(official.get(k)) for k in ["lower", "upper"]])
            assert np.isclose(limit, float(official.get("effort")))
            row.update(effort_Nm=limit, velocity_rad_s=float(official.get("velocity")))
        else:
            row.update(force_N=limit)
        cfg["joints"][name] = row
        # Independent freefall response avoids any ground reaction.
        mj.mj_resetData(m, d)
        d.qpos[m.jnt_qposadr[m.actuator_trnid[26:, 0]]] = 0.02
        d.ctrl[i] = 0.5
        mj.mj_step(m, d)
        report["independent_motor_speed_after_step"][name] = float(d.qvel[vi])
        assert d.qvel[vi] > 0 and not np.any(d.warning.number)
    mj.mj_resetData(m, d)
    mj.mj_forward(m, d)
    for side in ("left", "right"):
        base = m.body(side + "_Dex1_base_link").id
        report[side + "_gripper_mass_kg"] = float(m.body_subtreemass[base])
        assert np.isclose(m.body_subtreemass[base], 0.549278)
        report["tcp"][side] = d.site(side + "_gripper_tcp").xpos.tolist()
        report["sole"][side] = d.site(side + "_sole").xpos.tolist()
        foot = m.geom(side + "_foot")
        assert foot.bodyid[0] == m.body(side + "_ankle_roll_link").id
        report["pad_clearance_m"][side] = []
        for q in (0.0, 0.033, 0.0425):
            for k in (1, 2):
                d.joint(side + f"_finger_{k}").qpos[0] = q
            mj.mj_forward(m, d)
            p1 = d.geom(side + "_pad_1")
            p2 = d.geom(side + "_pad_2")
            tcp = d.site(side + "_gripper_tcp")
            clearance = (p2.xpos - p1.xpos) @ tcp.xmat.reshape(3, 3)[:, 1] - 0.012
            assert np.allclose(clearance, 2 * q) and np.allclose(
                tcp.xpos, (p1.xpos + p2.xpos) * 0.5
            )
            assert d.ncon == 0
            report["pad_clearance_m"][side].append(float(clearance))
        mj.mj_resetData(m, d)
        mj.mj_forward(m, d)
    safe("outputs/reports/robot.json").write_text(json.dumps(report, indent=2) + "\n")
    store_generated("configs/robot.yaml", yaml.safe_dump(cfg, sort_keys=False).encode())
    print(
        "R1",
        m.nq,
        m.nv,
        m.nu,
        "mass",
        report["mass_kg"],
        "finger openings",
        report["pad_clearance_m"],
    )
    return report


def main(references=False):
    get_robot()
    download_dex(references)
    write(bare(), "assets/robots/r1/bare.xml")
    write(coupled())
    verify_model()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--references", action="store_true", help="Also fetch the inspected LeRobot reference files"
    )
    main(parser.parse_args().references)
