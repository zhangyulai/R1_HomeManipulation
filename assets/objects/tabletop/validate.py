"""Independent free-body tests and tabletop lineup, python -m assets.objects.tabletop.validate."""

from copy import deepcopy
import json
from hashlib import sha256
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image
from rendering.camera import view
from scripts.safety import inside, guard
from simulation.tabletop import SPECS, build


def compile_scene(root):
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def fixture(root, names):
    # Retain the home model's timestep, solver, contact pairs, mass and inertia.
    base = ET.Element("mujoco")
    base.append(deepcopy(root.find("option")))
    world = ET.SubElement(base, "worldbody")
    for g in ("table_A", "floor"):
        world.append(deepcopy(root.find(f"worldbody/geom[@name='{g}']")))
    for name in names:
        b = deepcopy(root.find(f"worldbody/body[@name='{name}']"))
        for g in b.findall("geom[@contype='0']"):
            b.remove(g)
        world.append(b)
    return compile_scene(base)


def trial(m, name, case):
    radius, h, mass = SPECS[name]
    d = mj.MjData(m)
    z = 0.74 + h / 2
    d.qpos[:3] = [0.50, -0.11, z + 0.00005]
    if case == "drop":
        d.qpos[2] += 0.15
    if case == "slide":
        d.qvel[0] = 0.35
    if case == "edge":
        d.qpos[0] = 0.322
        d.qvel[0] = -0.86
    row = dict(initial_xyz_m=d.qpos[:3].tolist(), initial_velocity_m_s=d.qvel[:3].tolist())
    normal = np.zeros(250)
    f = np.empty(6)
    for k in range(1000):
        mj.mj_step(m, d)
        if k == 49 and case == "drop":
            row["free_fall_vz_0.10s"] = float(d.qvel[2])
            assert not d.ncon and abs(d.qvel[2] + 0.981) < 1e-7
        if k == 4 and case == "slide":
            row["slide_vx_0.01s"] = float(d.qvel[0])
            assert 0 < d.qvel[0] < 0.35
        assert not (np.any(d.warning.number) or np.any(d.qfrc_applied) or np.any(d.xfrc_applied))
        if k >= 750:
            for j in range(d.ncon):
                mj.mj_contactForce(m, d, j, f)
                normal[k - 750] += f[0]
    support = sorted({m.geom(int(x)).name for c in d.contact for x in c.geom})
    tilt = float(np.degrees(np.arccos(np.clip(d.xmat[1, 8], -1.0, 1.0))))
    row.update(
        end_xyz_m=d.qpos[:3].tolist(),
        end_velocity_m_s=d.qvel[:3].tolist(),
        tilt_deg=tilt,
        contacts=support,
        mean_support_final_half_s_N=float(np.mean(normal)),
    )
    if case in ("rest", "drop", "slide"):
        assert "table_A" in support and tilt < 0.3 and abs(d.qpos[2] - z) < 0.0001, row
        assert abs(np.mean(normal) - 9.81 * mass) < 0.001, row
        assert np.linalg.norm(d.qvel[:3]) < 0.001, row
    if case == "edge":
        assert "floor" in support and d.qpos[2] < 0.08, row
    return row


def lineup(m):
    d = mj.MjData(m)
    from controllers.arm_ik import Arm
    from simulation.scene_builder import TASK

    d.qpos[:] = Arm(m).stand(np.array(TASK["start"]))
    for i, (name, (_, h, _)) in enumerate(SPECS.items()):
        d.joint(name + "_free").qpos[:3] = [0.65 + (i - 2) * 0.097, -0.22, 0.74 + h / 2]
    mj.mj_forward(m, d)
    m.vis.global_.fovy = 24
    with mj.Renderer(m, height=1080, width=1920, max_geom=2000) as renderer:
        renderer.update_scene(d, camera=view([0.572, -0.875, 1.062], [0.65, -0.22, 0.813]))
        Image.fromarray(renderer.render()).save(
            inside("assets/objects/tabletop/lineup.jpg"), quality=96
        )


def main():
    guard()
    root = build()
    full = compile_scene(root)
    report = dict(
        mujoco=mj.__version__,
        timestep_s=full.opt.timestep,
        fixture="One free object with the same A table and floor in each run. Only initial position and velocity are set.",
        steps_per_trial=1000,
        objects={},
        full_scene=dict(nq=full.nq, nv=full.nv, nu=full.nu, ngeom=full.ngeom),
    )
    assert (full.nq, full.nv, full.nu) == (72, 66, 30)
    for i, (name, (r, h, mass)) in enumerate(SPECS.items()):
        b = full.body(name).id
        j = full.joint(name + "_free").id
        geom = full.geom(name + "_collision").id
        mask = (full.geom_bodyid == b) & ((full.geom_contype | full.geom_conaffinity) != 0)
        assert np.flatnonzero(mask).tolist() == [geom]
        assert full.body_parentid[b] == 0 and full.jnt_type[j] == mj.mjtJoint.mjJNT_FREE
        assert full.jnt_qposadr[j] == 37 + 7 * i and full.body_mass[b] == mass
        m = fixture(root, [name])
        assert (m.nq, m.nv, m.neq, m.nu) == (7, 6, 0, 0)
        np.testing.assert_allclose(m.body_inertia[1], full.body_inertia[b])
        runs = {case: trial(m, name, case) for case in ("rest", "drop", "slide", "edge")}
        report["objects"][name] = dict(
            mass_kg=mass,
            radius_or_half_width_m=r,
            height_m=h,
            inertia_kg_m2=m.body_inertia[1].tolist(),
            collision_geometries=1,
            results=runs,
        )
        print(name, "passes", tuple(runs), "rest z", runs["rest"]["end_xyz_m"][2], flush=True)
    lineup(full)
    report["passed"] = True
    report["source_sha256"] = {
        path: sha256(inside(path).read_bytes()).hexdigest()
        for path in [
            "simulation/tabletop.py",
            "assets/objects/tabletop/artwork.py",
            "assets/objects/tabletop/validate.py",
        ]
    }
    inside("outputs/reports/tabletop_objects.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
