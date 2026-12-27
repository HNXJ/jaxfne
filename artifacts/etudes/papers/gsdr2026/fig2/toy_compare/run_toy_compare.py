"""Toy comparison of the GSDR-MCDP optimizer: old, corrected, plain SGD, random search.

Criteria: PREREG_toy.md (written before this ran). Two toy functions, 100 seeds,
equal loss-evaluation budget. Writes toy_compare.json next to this file.

    JAX_PLATFORMS=cpu python run_toy_compare.py --workers 4
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, str(Path(__file__).resolve().parents[6]))
N_EVAL = 150          # loss evaluations per run (one value_and_grad call counts as one)
N_SEEDS = 100
OFFSET = 4.0          # the loss given to GSDR is f + OFFSET (as in the Fig. 2 run)
BOX = 5.12
# Inner learning rate per function, fixed before running; momentum 0.4 throughout.
LR = {"rastrigin2d": 0.005, "quadratic2d": 0.05}
ARMS = ("sgd", "random", "gsdr_old", "gsdr_corrected")
CORRECTED = dict(a_rule="judged", lambda_schedule="authors", reset_inner_state=True)


def _functions():
    import jax.numpy as jnp

    def rastrigin(x):
        return 20.0 + jnp.sum(x**2 - 10.0 * jnp.cos(2.0 * jnp.pi * x))

    def quadratic(x):
        return 0.5 * (x[0] ** 2 + 10.0 * x[1] ** 2)

    return {"rastrigin2d": rastrigin, "quadratic2d": quadratic}


def run_one(task):
    fn_name, arm, seed = task
    import jax
    import jax.numpy as jnp
    import optax

    from jaxfne.optim.gsdr import gsdr_mcdp_transform

    f = _functions()[fn_name]
    vg = jax.jit(jax.value_and_grad(f))
    rng = np.random.default_rng(10_000 + seed)
    x0 = rng.uniform(-BOX, BOX, size=2).astype(np.float32)
    rs_points = rng.uniform(-BOX, BOX, size=(N_EVAL, 2)).astype(np.float32)
    best = np.inf
    if arm == "random":
        for p in rs_points:
            best = min(best, float(f(jnp.asarray(p))))
        return task, float(best)
    x = jnp.asarray(x0)
    lr = LR[fn_name]
    if arm == "sgd":
        tx = optax.sgd(lr, momentum=0.4)
        state = tx.init(x)
        for _ in range(N_EVAL):
            v, g = vg(x)
            best = min(best, float(v))
            upd, state = tx.update(g, state, x)
            x = x + upd
        return task, float(best)
    kw = CORRECTED if arm == "gsdr_corrected" else {}
    tx = gsdr_mcdp_transform(inner_optimizer=optax.sgd(lr, momentum=0.4), **kw)
    state = tx.init(x)
    key = jax.random.PRNGKey(seed)
    ones = jnp.ones(2, dtype=jnp.float32)
    for t in range(N_EVAL):
        v, g = vg(x)
        best = min(best, float(v))
        upd, state = tx.update(
            g, state, x, loss=float(v) + OFFSET, key=jax.random.fold_in(key, t), mcdp=ones
        )
        x = x + upd
    return task, float(best)


def analyse(res):
    from scipy.stats import wilcoxon

    out = {}
    thresholds = {"rastrigin2d": 1.0, "quadratic2d": 1e-3}
    for fn in LR:
        arr = {a: np.asarray(res[fn][a]) for a in ARMS}
        block = {"n_seeds": N_SEEDS, "success_threshold": thresholds[fn], "arms": {}, "paired": {}}
        for a in ARMS:
            v = arr[a]
            k = int((v <= thresholds[fn]).sum())
            block["arms"][a] = {
                "median_best": float(np.median(v)),
                "q25": float(np.quantile(v, 0.25)),
                "q75": float(np.quantile(v, 0.75)),
                "success": k,
                "success_rate": k / len(v),
            }
        for a, b in (("gsdr_corrected", "gsdr_old"), ("gsdr_corrected", "sgd"),
                     ("gsdr_corrected", "random"), ("gsdr_old", "sgd"), ("gsdr_old", "random")):
            floor = 1e-12  # keeps log10 finite when a run lands exactly on the minimum
            d = np.log10(np.maximum(arr[a], floor)) - np.log10(np.maximum(arr[b], floor))
            try:
                p = float(wilcoxon(d).pvalue)
            except ValueError:
                p = float("nan")
            med = float(np.median(d))
            block["paired"]["%s_vs_%s" % (a, b)] = {
                "median_log10_ratio": med, "median_ratio": float(10.0**med), "wilcoxon_p": p,
                "n_a_lower": int((d < 0).sum()), "n_b_lower": int((d > 0).sum()),
                "verdict": "a better" if (med <= np.log10(0.5) and p < 0.025)
                else "a worse" if (med >= np.log10(2.0) and p < 0.025) else "no difference by the rule",
            }
        out[fn] = block
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--out", default=os.path.join(HERE, "toy_compare.json"))
    args = ap.parse_args()
    import jaxfne

    print("jaxfne from", jaxfne.__file__, flush=True)
    tasks = [(fn, arm, s) for fn in LR for arm in ARMS for s in range(args.seeds)]
    res = {fn: {a: [None] * args.seeds for a in ARMS} for fn in LR}
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for (fn, arm, seed), best in pool.imap_unordered(run_one, tasks, chunksize=4):
            res[fn][arm][seed] = best
    print("runtime_s", round(time.time() - t0, 1), flush=True)
    summary = analyse(res) if args.seeds == N_SEEDS else None
    payload = {"n_eval": N_EVAL, "offset": OFFSET, "lr": LR, "corrected_kwargs": CORRECTED,
               "best_loss_per_seed": res, "summary": summary}
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1)
    print(json.dumps(summary, indent=1) if summary else "partial run, no summary")


if __name__ == "__main__":
    sys.exit(main())
