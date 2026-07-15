"""Analyze Exp 2: SP Long Sequence — 3 SP variants at 720p."""

import argparse, json, os, sys
from collections import defaultdict

import numpy as np

NUM_FRAMES = 33
NUM_STEPS = 8

CONFIGS = {
    "sp_standard":          ("sp_standard.jsonl",          "wall_sp_standard.txt",          "SP standard (uniform)"),
    "sp_balanced_blocks":   ("sp_balanced_blocks.jsonl",   "wall_sp_balanced_blocks.txt",   "SP bal (active_blocks)"),
    "sp_balanced_sparsity": ("sp_balanced_sparsity.jsonl", "wall_sp_balanced_sparsity.txt", "SP bal (sparsity)"),
}


def parse_wall(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        try:
            return float(f.read().strip())
        except ValueError:
            return None


def parse_jsonl(path):
    if not os.path.exists(path):
        return []
    recs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return recs


def per_step(recs):
    steps = defaultdict(lambda: {"total": 0, "compute": 0, "comm": 0, "kmeans": 0})
    for r in recs:
        ts = r.get("step", 0)
        total = r.get("total_ms", 0)
        mode = r.get("mode", "")
        if mode in ("ulysses_standard", "ulysses_balanced"):
            comm = r.get("kmeans_ms", 0) + r.get("a2a_fwd_ms", 0) + r.get("a2a_rev_ms", 0)
            comp = r.get("compute_ms", 0) + r.get("stats_ms", 0)
            kmeans = r.get("kmeans_ms", 0)
        else:
            comm = 0; comp = total; kmeans = 0
        steps[ts]["total"] += total
        steps[ts]["compute"] += comp
        steps[ts]["comm"] += comm
        steps[ts]["kmeans"] += kmeans
    return dict(steps)


def pcts(ps):
    totals   = [v["total"]   for ts, v in ps.items() if ts > 0]
    computes = [v["compute"] for ts, v in ps.items() if ts > 0]
    comms    = [v["comm"]    for ts, v in ps.items() if ts > 0]
    kmeanses = [v["kmeans"]  for ts, v in ps.items() if ts > 0]
    if not totals:
        return {}
    t = np.array(totals); c = np.array(computes); m = np.array(comms); k = np.array(kmeanses)
    return {
        "n_steps": len(totals),
        "mean": float(np.mean(t)), "p50": float(np.percentile(t, 50)),
        "p95": float(np.percentile(t, 95)), "p99": float(np.percentile(t, 99)),
        "mean_comp": float(np.mean(c)), "mean_comm": float(np.mean(m)),
        "mean_kmeans": float(np.mean(k)),
        "comm_pct": float(np.mean(m) / np.mean(t) * 100) if np.mean(t) > 0 else 0,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True)
    args = p.parse_args()

    if not os.path.isdir(args.dir):
        print(f"ERROR: not found: {args.dir}"); sys.exit(1)

    results = {}
    for key, (jf, wf, label) in CONFIGS.items():
        wall = parse_wall(os.path.join(args.dir, wf))
        recs = parse_jsonl(os.path.join(args.dir, jf))
        ps = per_step(recs) if recs else {}
        lp = pcts(ps) if ps else {}
        results[key] = {"label": label, "wall": wall, "latency": lp,
                        "n_records": len(recs), "n_steps": len(ps)}

    # ── Report ──
    print()
    print("=" * 85)
    print("  Exp 2: SP Long Sequence — 720×1280×33, 8 steps, 4 GPUs")
    print("=" * 85)

    print()
    print("  ── Throughput ──")
    print(f"  {'Mode':<28s} {'Wall(s)':>8s} {'FPS':>8s} {'Step/s':>8s}")
    print("  " + "-" * 56)
    for key in ["sp_standard", "sp_balanced_blocks", "sp_balanced_sparsity"]:
        r = results[key]
        w = r["wall"]
        if w:
            print(f"  {r['label']:<28s} {w:7.1f}  {NUM_FRAMES/w:7.3f}  {NUM_STEPS/w:7.3f}")
        else:
            print(f"  {r['label']:<28s} {'N/A':>8s}")

    # Speedup vs standard
    base_wall = results["sp_standard"]["wall"]
    if base_wall:
        print()
        print("  ── Speedup vs Standard ──")
        for key in ["sp_standard", "sp_balanced_blocks", "sp_balanced_sparsity"]:
            r = results[key]
            w = r["wall"]
            if w:
                print(f"  {r['label']:<28s} {w:7.1f}s  {base_wall/w:6.2f}x")

    print()
    print("  ── Per-Step Latency ──")
    print(f"  {'Mode':<28s} {'Mean':>7s} {'P50':>7s} {'P95':>7s} {'P99':>7s}  {'Comm%':>6s}")
    print("  " + "-" * 66)
    for key in ["sp_standard", "sp_balanced_blocks", "sp_balanced_sparsity"]:
        r = results[key]
        lp = r["latency"]
        if lp:
            print(f"  {r['label']:<28s} {lp['mean']:6.0f}  {lp['p50']:6.0f}  "
                  f"{lp['p95']:6.0f}  {lp['p99']:6.0f}  {lp['comm_pct']:5.1f}%")

    print()
    print("  ── Breakdown (ms) ──")
    print(f"  {'Mode':<28s} {'Total':>7s} {'KMeans':>7s} {'Compute':>7s} {'Comm':>7s}")
    print("  " + "-" * 60)
    for key in ["sp_standard", "sp_balanced_blocks", "sp_balanced_sparsity"]:
        r = results[key]
        lp = r["latency"]
        if lp:
            print(f"  {r['label']:<28s} {lp['mean']:6.0f}  {lp['mean_kmeans']:6.0f}  "
                  f"{lp['mean_comp']:6.0f}  {lp['mean_comm']:6.0f}")

    print()
    print("=" * 85)

    # JSON
    out = os.path.join(args.dir, "exp2_results.json")
    with open(out, "w") as f:
        json.dump({"results": {k: {"label": v["label"], "wall": v["wall"],
                                    "fps": NUM_FRAMES/v["wall"] if v["wall"] else None,
                                    "latency": v["latency"]}
                               for k, v in results.items()}}, f, indent=2)
    print(f"  JSON → {out}")
    print()


if __name__ == "__main__":
    main()
