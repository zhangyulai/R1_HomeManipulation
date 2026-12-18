"""Move or copy a V2 table assembly in MJCF before compiling it with MuJoCo.

Displacements are in world metres relative to the current assembly. The caller
places all free objects and updates its own camera and navigation targets.
"""

from copy import deepcopy
from math import isfinite


def _key(name):
    return "table_" + name if len(name) == 1 else name


def _pos(g):
    return tuple(map(float, g.get("pos", "0 0 0").split()))


def _parts(root, table):
    """Resolve solids by name and original anonymous trim by material and anchor."""
    key = _key(table)
    geoms = root.find("worldbody").findall("geom")
    named = {g.get("name"): g for g in geoms if g.get("name")}
    solids = [named[key]] + [named[f"{key}_leg{i}"] for i in range(4)]
    # Cloned trim has stable names, even if the copy starts at the same pose.
    copied = [g for n, g in named.items() if n.startswith(key + "_visual_")]
    if copied:
        return solids + copied
    if not any(g.get("material") == "home_oak" for g in geoms):
        return solids
    skin = [
        g
        for g in geoms
        if not g.get("name") and g.get("contype") == g.get("conaffinity") == "0"
    ]
    parts = list(solids)

    def one(mat, anchor):
        found = [
            g
            for g in skin
            if g.get("material") == "home_" + mat
            and all(abs(a - b) < 0.0001 for a, b in zip(_pos(g), anchor))
        ]
        if len(found) != 1:
            raise ValueError(f"Missing or ambiguous {key} detail {mat} at {anchor}")
        parts.extend(found)

    x, y, z = _pos(solids[0])
    one("oak", (x, y, z))
    for leg in solids[1:]:
        one("brass", (*_pos(leg)[:2], 0.034))
    hx, hy, _ = map(float, solids[0].get("size").split())
    for s in (-1, 1):
        one("walnut", (x, y + s * (hy - 0.065), z - 0.049))
        one("walnut", (x + s * (hx - 0.065), y, z - 0.049))
    if key == "table_B":
        one("piece_vase_b_0", (x - 0.336, y + 0.184, z + 0.134892258))
        one("sage", (x - 0.292, y - 0.020, z + 0.039))
    return parts


def _translate(geoms, delta_xy):
    dx, dy = map(float, delta_xy)
    if not (isfinite(dx) and isfinite(dy)):
        raise ValueError("Table offset must be finite")
    for g in geoms:
        x, y, z = _pos(g)
        g.set("pos", f"{x+dx:.12g} {y+dy:.12g} {z:.12g}")


def shift(root, table, delta_xy) -> None:
    """Translate all static geometry of a table, e.g. shift(root, 'A', (.1, 0))."""
    _translate(_parts(root, table), delta_xy)


def clone(root, table, delta_xy, newname) -> None:
    """Copy a table, e.g. clone(root, 'table_A', (1.1, 0), 'table_C')."""
    key = _key(newname)
    if not key or any(c.isspace() for c in key):
        raise ValueError("Invalid table name")
    world = root.find("worldbody")
    copies = [deepcopy(g) for g in _parts(root, table)]
    _translate(copies, delta_xy)
    existing = {g.get("name") for g in world.iter("geom")}
    names = [key] + [f"{key}_leg{i}" for i in range(4)]
    names.extend(f"{key}_visual_{i}" for i in range(len(copies) - 5))
    for name, g in zip(names, copies):
        if name in existing:
            raise ValueError(f"Duplicate geom name {name}")
        g.set("name", name)
    world.extend(copies)
