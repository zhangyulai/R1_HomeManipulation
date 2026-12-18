"""Paired held-out tests of nominal and residual locomotion under identical perturbations."""

from collections import Counter
from hashlib import sha256
import argparse
import json
import math

import numpy as np
import torch

from training.env import Episode, model, variations
from training.policy import config, safe, save_json, Residual
from training.ppo import ActorCritic
from training.preflight import geometry_hash


def summarize(rows):
    return dict(
        count=len(rows),
        outcomes=dict(Counter(e["status"] for e in rows)),
        routes=dict(Counter(e["route"] for e in rows)),
        reached=sum(e["status"] == "reached" for e in rows),
        success_rate=sum(e["status"] == "reached" for e in rows) / len(rows),
        mean_final_error_m=np.mean([e["final_tracking_error_m"] for e in rows]),
        mean_final_yaw_error_deg=np.mean([e["final_yaw_error_deg"] for e in rows]),
        mean_return_per_step=np.mean([e["return_total"] / e["steps"] for e in rows]),
        mean_rms_rad=np.mean([e["residual_rms_rad"] for e in rows]),
        min_finger_force_N=min(e["min_finger_force_N"] for e in rows),
        peak_can_tilt_deg=max(e["max_tilt_deg"] for e in rows),
        peak_can_offset_m=max(e["max_offset_change_m"] for e in rows),
    )


@torch.no_grad()
def evaluate(n):
    torch.set_num_threads(1)
    c = config()
    m = model(house=False)
    policy = Residual(m)
    pt = torch.load(safe("checkpoints/best.pt"), weights_only=True, map_location="cpu")
    net = ActorCritic(policy.sense, c)
    net.load_state_dict(pt["network"])
    weights_hash = sha256(safe("checkpoints/leg_policy.npz").read_bytes()).hexdigest()
    rows = []
    diff = 0.0
    for seed in range(510001, 510001 + n):
        [(mi, domain)] = variations(m, 1, seed, 8)
        pair = dict(seed=seed, domain=domain)
        for name in ["residual", "baseline"]:
            e = Episode(mi, c, seed, 8, domain)
            while not e.done:
                if name == "residual":
                    a = policy.mean(e.obs)
                    if seed == 510001:
                        pt_a = net.actor(torch.from_numpy(e.obs)).numpy()
                        diff = max(diff, float(np.abs(pt_a - a).max()))
                else:
                    a = np.zeros(e.sensor.nleg, dtype=np.float32)
                e.step(a)
            R = e.d.xmat[e.sensor.base]
            error = math.atan2(R[3], R[0]) - e.walk.yaw[e.i]
            yaw_error = abs(math.degrees(math.remainder(error, 2 * math.pi)))
            pair[name] = dict(**e.metrics(), delay_ticks=e.delay, final_yaw_error_deg=yaw_error)
        rows.append(pair)
        print(
            seed,
            e.kind,
            [
                (pair[k]["status"], round(pair[k]["final_tracking_error_m"], 6))
                for k in ("residual", "baseline")
            ],
            flush=True,
        )
    assert diff < 1e-5
    result = {k: summarize([row[k] for row in rows]) for k in ("residual", "baseline")}
    print(json.dumps(result, indent=2))
    save_json(
        "outputs/reports/training_evaluation.json",
        dict(
            checkpoint_sha256=weights_hash,
            selected_iteration=len(pt["records"]),
            train_geometry_sha256=geometry_hash(m),
            actor_max_abs_diff=diff,
            summary=result,
            pairs=rows,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("Positive seeds required")
    evaluate(args.seeds)
