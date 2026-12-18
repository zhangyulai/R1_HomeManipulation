"""Optional post-hoc recovery for a registered map clipped by the local grid.

Use patch.object(mission, "build", recenter.build) only for separate reruns.
The shift is selected from an aligned first-visit occupancy map at visual
registration. No robot, observation, landmark or Cartesian goal is moved.
"""

from unittest.mock import patch

import numpy as np

from v51 import revisit
from .mission import build as _build


def align(grid, prior, fit, log):
    """Translate the raster window on clipped axes, then resample the atlas once."""
    source = np.asarray(grid.origin, dtype=float).copy()
    res = float(grid.resolution)
    size = np.asarray(grid.static.shape[::-1])
    # Preserve the initial stance and the observed floor and obstacle extents.
    # A seven-cell border keeps a body-width lane off the clamped outer ring.
    j, i = np.nonzero(prior)
    points = source + (np.column_stack((i, j)) + 0.5) * res
    t = np.asarray(fit[:2])
    ca, sa = np.cos(fit[2]), np.sin(fit[2])
    rotation = np.array([[ca, -sa], [sa, ca]])
    local = np.vstack((np.zeros(2), (points - t) @ rotation))
    lo, hi = local.min(axis=0), local.max(axis=0)
    margin = 7 * res
    move = (lo < source + margin) | (hi > source + size * res - margin)
    middle = (lo + hi) / 2
    # Select an integer shift, keeping the zero stance inside even if a
    # narrow observation lies at the far end of an unusually large home.
    mid_cell = (middle - source) / res - size / 2
    cells = np.where(move, np.rint(mid_cell), 0).astype(int)
    cells = np.clip(cells, 7 - size // 2, size // 2 - 7)
    target = source + cells * res

    def clipped(origin):
        outside = (local < origin) | (local >= origin + size * res)
        return int(np.count_nonzero(outside.any(axis=1)))

    log.update(
        origin_before=source.tolist(),
        origin_after=target.tolist(),
        shift_cells=cells.tolist(),
        resolution_m=res,
        projected_min=lo.tolist(),
        projected_max=hi.tolist(),
        clipped_before=clipped(source),
        clipped_after=clipped(target),
    )
    # Assign only this navigation instance. Never mutate the class origin,
    # the original survey, or the SE(2) estimate used for semantic objects.
    grid.origin = target
    j, i = np.indices(grid.static.shape)
    xy = grid.xy(np.stack((i, j), axis=-1))
    uv = np.floor((xy @ rotation.T + t - source) / res).astype(int)
    ok = ((uv >= 0) & (uv < np.asarray(prior.shape[::-1]))).all(axis=-1)
    result = np.zeros_like(grid.static)
    u, v = uv[ok].T
    result[ok] = prior[v, u]
    return result


def build(h, c, net, archive=False, verbose=False, update=None):
    """Wrap the unchanged mission for a separate, read-only-map diagnostic."""
    task, contacts = _build(h, c, net, archive, verbose, update)
    from .recenter_safe import install

    install(task)
    locate, run = task.locate, task.run
    log = {}
    original = revisit.align_grid

    def shift(grid, prior, fit):
        if grid is not task.nav.grid:
            return original(grid, prior, fit)
        return align(grid, prior, fit, log)

    def register():
        # memory() validates the unshifted atlas geometry before this call
        # and rebuilds static, votes, distances and the first snapshot after.
        with patch.object(revisit, "align_grid", shift):
            return locate()

    def record():
        result = run()
        result["recenter"] = log
        return result

    task.locate = register
    task.run = record
    return task, contacts
