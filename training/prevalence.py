"""T06. Estimate supervised ink prevalence on eight fixed target crops."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from extensions import draw, strata

BUDGETS = (256, 1024, 4096)
SEEDS = range(100)
ORIGINAL = ("PHerc0500P2", "PHerc0841")
EXTRA = ("PHerc0500P2-A", "PHerc0500P2-B", "PHerc0500P2-C", "PHerc0841-A", "PHerc0841-B")
EXTERNAL = "PHerc0814"
METHODS = ("uniform", "binary", "T06")


def load(path):
    a = np.load(path, allow_pickle=False)
    if a.shape != (1024, 1024) or a.dtype != np.uint8:
        raise ValueError(f"Expected a 1024-square byte image in {path.name}")
    return a


def digest(a):
    return hashlib.sha256(a.tobytes(order="C")).hexdigest()


def simulate(groups, budget, labels, frame, truth):
    # The design and all sample sizes depend only on score and eligibility.
    n = np.asarray([len(g) for g in groups])
    which = np.full(frame.size, -1, np.int16)
    for h, g in enumerate(groups):
        which[g] = h
    if n.sum() != frame.sum() or not np.array_equal(which >= 0, frame):
        raise ValueError("Invalid sampling partition")
    estimates = []
    alloc = None
    for seed in SEEDS:
        idx, weights = draw(groups, budget, seed)
        if len(idx) != budget or np.unique(idx).size != budget or not frame[idx].all():
            raise ValueError("Invalid draw")
        h = which[idx]
        actual = np.bincount(h, minlength=len(n))
        if alloc is None:
            alloc = actual.copy()
        expected = n[h] / (n.sum() * actual[h])
        if (not np.array_equal(alloc, actual) or np.any(actual == 0)
                or not np.allclose(weights, expected, rtol=0, atol=1e-14)
                or not np.isclose(weights.sum(), 1)):
            raise ValueError("Invalid allocation or weight")
        estimates.append(float(np.sum(labels[idx] * weights)))
    # Full-frame outcomes enter this oracle only after sampling.
    p = np.array([labels[g].mean() for g in groups])
    s2 = p * (1 - p) * n / np.maximum(n - 1, 1)
    variance = np.sum((n / n.sum()) ** 2 * (1 - alloc / n) * s2 / alloc)
    err = np.array(estimates) - truth
    return dict(allocation=alloc.tolist(), mae=float(np.abs(err).mean()),
                mean_signed_error=float(err.mean()), rmse=float(np.sqrt((err**2).mean())),
                exact_rmse=float(np.sqrt(variance)), estimates=estimates)


def evaluate(folder, score_path):
    score = load(score_path)
    supervision = load(folder / "supervision.npy")
    eligible = supervision > 0
    frames = {"uniform": [np.flatnonzero(eligible)],
              "binary": strata(np.uint8(score >= 128) * 255, eligible),
              "T06": strata(score, eligible)}
    ink = load(folder / "inklabels.npy")
    labels = (ink > 0).ravel()
    frame = eligible.ravel()
    truth = float(labels[frame].mean())
    results = {}
    for budget in BUDGETS:
        results[str(budget)] = {k: simulate(g, budget, labels, frame, truth)
                                for k, g in frames.items()}
    return dict(sha256={"score": digest(score), "supervision": digest(supervision),
                        "inklabels": digest(ink)}, supervised=int(frame.sum()),
                positive=int(labels[frame].sum()), truth=truth,
                populations={k: list(map(len, g)) for k, g in frames.items()}, budgets=results)


def summarize(cases, names):
    out = {}
    for b in map(str, BUDGETS):
        cells = [cases[k]["budgets"][b] for k in names]
        out[b] = {}
        for metric in ("mae", "exact_rmse"):
            means = {k: float(np.mean([c[k][metric] for c in cells])) for k in METHODS}
            wins = {k: sum(c["T06"][metric] < c[k][metric] for c in cells)
                    for k in ("uniform", "binary")}
            out[b][metric] = dict(mean=means, T06_lower_than=wins)
    return out


def run(inputs, original, extra, independent):
    cases = {}
    for name in ORIGINAL:
        cases[name] = evaluate(inputs / name, original / "training/scores" / (name + "-native_state.npy"))
    for name in EXTRA:
        cases[name] = evaluate(extra / "inputs" / name, extra / "scores" / (name + ".npy"))
    cases[EXTERNAL] = evaluate(independent / "inputs" / EXTERNAL,
                               independent / "scores" / (EXTERNAL + ".npy"))
    summary = {"seven": summarize(cases, ORIGINAL + EXTRA),
               "PHerc0814": summarize(cases, (EXTERNAL,)),
               "eight": summarize(cases, tuple(cases))}
    return dict(seeds=list(SEEDS), budgets=BUDGETS, units="fraction",
                frame="All supervised target pixels", summary=summary, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "original", "extra", "independent"):
        parser.add_argument(name, type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", type=Path, help="Save a new JSON report")
    group.add_argument("--verify", action="store_true", help="Recompute and compare the bundled report")
    args = parser.parse_args()
    result = run(args.inputs, args.original, args.extra, args.independent)
    text = json.dumps(result, indent=2, allow_nan=False, sort_keys=True) + "\n"
    if args.verify:
        expected = json.loads(Path(__file__).with_name("prevalence.json").read_text())
        if json.loads(text) != expected:
            raise SystemExit("T06 replay differs from the bundled results")
        print("Verified 8 crops, 3 budgets, 3 designs, 100 seeds and all input digests.")
    else:
        with args.out.open("x", encoding="utf-8") as f:
            f.write(text)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
