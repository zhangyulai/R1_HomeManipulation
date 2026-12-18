import os
from xml.etree import ElementTree as E
import numpy as np
import mujoco as mj
import yaml
from scripts.safety import ROOT, inside

TASK = yaml.safe_load(inside("configs/task.yaml").read_text())


def fmt(a):
    return " ".join(f"{v:.10g}" for v in a)


def shell():
    base = inside("assets/robots/r1/r1.xml")
    root = E.parse(base).getroot()
    root.set("model", "Home Delivery / R1")
    comp = root.find("compiler")
    meshdir = base.parent / comp.attrib.pop("meshdir", "")
    for a in root.findall("asset/mesh"):
        a.set("file", str(inside((meshdir / a.get("file")).resolve())))
    root.find("option").set("impratio", "30")
    w = root.find("worldbody")
    E.SubElement(
        w,
        "geom",
        name="floor",
        type="plane",
        size="7 7 .1",
        friction="1 .006 .0001",
        solref=".006 1",
        solimp=".97 .999 .001",
    )
    for key in ("table_A", "table_B"):
        x, y, h, l, b = TASK[key]
        E.SubElement(
            w,
            "geom",
            type="box",
            name=key,
            pos=fmt([x, y, h - 0.022]),
            size=fmt([l / 2, b / 2, 0.022]),
            friction=".83 .006 .0002",
            solref=".006 1",
            solimp=".95 .995 .0006",
        )
        for i in range(4):
            E.SubElement(
                w,
                "geom",
                type="box",
                name=key + "_leg" + str(i),
                pos=fmt(
                    [
                        x + (-1) ** i * (l / 2 - 0.065),
                        y + (-1) ** (i // 2) * (b / 2 - 0.065),
                        (h - 0.044) / 2,
                    ]
                ),
                size=fmt([0.028, 0.028, (h - 0.044) / 2]),
            )
    return root


def build(full=False, house=True):
    root = shell()
    w = root.find("worldbody")
    from simulation.cola import add_can

    add_can(root)
    for name, (eye, look, fovy) in yaml.safe_load(
        inside("configs/camera.yaml").read_text()
    ).items():
        z = np.subtract(eye, look)
        z = z / np.linalg.norm(z)
        x = np.cross([0.0, 0.0, 1.0], z)
        x = x / np.linalg.norm(x)
        y = np.cross(z, x)
        E.SubElement(w, "camera", name=name, pos=fmt(eye), xyaxes=fmt([*x, *y]), fovy=str(fovy))
    if house and inside("simulation/house.py").is_file():
        from simulation.house import add_house

        add_house(root, full)
    if root.find("visual") is None:
        vis = E.SubElement(root, "visual")
        E.SubElement(vis, "global", offwidth="1920", offheight="1080")
        E.SubElement(w, "light", pos="1 0 3", dir="-.15 -.1 -1", directional="true")
    if not full:
        for parent in (*w.iter("body"), *w.iter("frame")):
            for g in parent.findall("geom"):
                if g.get("contype") == "0" and g.get("conaffinity") == "0":
                    parent.remove(g)
        asset = root.find("asset")
        used = {g.get("mesh") for g in w.iter("geom")}
        for a in list(asset):
            if a.tag in ("material", "texture") or a.tag == "mesh" and a.get("name") not in used:
                asset.remove(a)
    return root


def model(full=False, house=True):
    return mj.MjModel.from_xml_string(E.tostring(build(full, house), encoding="unicode"))


def export(full):
    root = build(full)
    label = "home" if full else "train"
    p = inside(f"assets/scenes/{label}/{label}_scene.xml")
    for el in root.findall("asset/*"):
        for attr in list(el.attrib):
            if attr.startswith("file"):
                actual = inside(el.get(attr))
                assert actual.is_file()
                el.set(attr, os.path.relpath(actual, p.parent))
    E.indent(root)
    text = E.tostring(root, encoding="unicode")
    p.write_text(text)
    m = mj.MjModel.from_xml_path(str(p))
    return m


if __name__ == "__main__":
    import json

    a, b = export(False), export(True)
    results = {}
    for m, label in [(a, "train"), (b, "home")]:
        results[label] = dict(
            nq=m.nq,
            nv=m.nv,
            nu=m.nu,
            nbody=m.nbody,
            ngeom=m.ngeom,
            nmesh=m.nmesh,
            ntex=m.ntex,
            ncam=m.ncam,
            dt=m.opt.timestep,
        )
    for key in (
        "body_mass",
        "body_inertia",
        "body_ipos",
        "dof_armature",
        "jnt_range",
        "actuator_trnid",
        "actuator_ctrlrange",
    ):
        np.testing.assert_array_equal(getattr(a, key), getattr(b, key))

    def solids(m):
        out = []
        for i in range(m.ngeom):
            if m.geom_contype[i] or m.geom_conaffinity[i]:
                out.append(
                    [
                        m.geom_bodyid[i],
                        m.geom_type[i],
                        m.geom_contype[i],
                        m.geom_conaffinity[i],
                        m.geom_condim[i],
                        m.geom_priority[i],
                        *m.geom_pos[i],
                        *m.geom_quat[i],
                        *m.geom_size[i],
                        *m.geom_friction[i],
                        *m.geom_solref[i],
                        *m.geom_solimp[i],
                    ]
                )
        return out

    np.testing.assert_allclose(solids(a), solids(b), atol=1e-9)
    results["identical_collision_shapes"] = len(solids(a))
    inside("outputs/reports/scenes.json").write_text(json.dumps(results, indent=2))
    print(results)
