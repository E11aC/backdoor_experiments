"""
Runs the full experiment grid in ONE Python process (data is loaded onto the GPU once),
skips runs whose result JSON already exists (so a Colab disconnect costs you one run, not all),
and can split the grid across machines/teammates with --shard.

Default grid = {gtsrb, cifar10} x {resnet18, vit_small} x (clean + {wanet, sig, refool} x {1%, 5%, 10%}) per seed.
  per dataset x model: 10 runs per seed, 30 runs for 3 seeds (120 runs for the full 2 x 2 grid)

Examples
  # one team member per dataset x model (recommended split)
  python run_experiments.py --datasets gtsrb   --models resnet18  --seeds 0 1 2 --out results
  python run_experiments.py --datasets gtsrb   --models vit_small --seeds 0 1 2 --out results
  python run_experiments.py --datasets cifar10 --models resnet18  --seeds 0 1 2 --out results
  python run_experiments.py --datasets cifar10 --models vit_small --seeds 0 1 2 --out results

  # just print the plan
  python run_experiments.py --seeds 0 1 2 --dry_run
"""
import argparse
import os
import time

from train import Config, Data, add_args, data_path, pick_device, resolve_auto, run, run_name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["gtsrb", "cifar10"])
    ap.add_argument("--models", nargs="+", default=["resnet18", "vit_small"])
    ap.add_argument("--data", default=None, help="override the dataset file (only with a single dataset)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--attacks", nargs="+", default=["none", "wanet", "sig", "refool"])
    ap.add_argument("--pratios", nargs="+", type=float, default=[0.01, 0.05, 0.10])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th job starting at i")
    ap.add_argument("--dry_run", action="store_true")
    # any other Config field can be overridden, e.g. --epochs 40. (--model / --dataset work as short for --models / --datasets)
    add_args(ap, skip=("dataset", "model", "attack", "pratio", "seed"))
    a = vars(ap.parse_args())

    grid_keys = ["datasets", "models", "data", "out", "attacks", "pratios", "seeds", "shard", "dry_run"]
    g = {k: a.pop(k) for k in grid_keys}
    base = dict(a)
    if g["data"] and len(g["datasets"]) > 1:
        raise SystemExit("--data points at one file; use it with a single --datasets value")

    jobs = []
    for ds in g["datasets"]:
        for model in g["models"]:
            for seed in g["seeds"]:
                for atk in g["attacks"]:
                    for p in ([0.0] if atk == "none" else g["pratios"]):
                        jobs.append(resolve_auto(Config(dataset=ds, model=model, attack=atk, pratio=p,
                                                        seed=seed, **base)))
    i, n = map(int, g["shard"].split("/"))
    jobs = jobs[i::n]
    todo = [c for c in jobs if not os.path.exists(os.path.join(g["out"], run_name(c) + ".json"))]
    print(f"{len(jobs)} jobs in this shard, {len(jobs) - len(todo)} already done, {len(todo)} to run")
    for c in todo:
        print("  ", run_name(c))
    if g["dry_run"] or not todo:
        return

    device = pick_device()
    t0, data, loaded = time.time(), None, None
    for k, cfg in enumerate(todo, 1):
        if cfg.dataset != loaded:  # load each dataset onto the GPU once
            data = None
            data = Data(data_path(cfg.dataset, g["data"]), device)
            loaded = cfg.dataset
        print(f"\n[{k}/{len(todo)}] {run_name(cfg)}", flush=True)
        r = run(cfg, data, g["out"])
        f = r["final"]
        asr = ", ".join(f"{key}={v:.4f}" for key, v in f.items() if key.startswith("asr_") and "per_class" not in key)
        print(f"  done in {r['train_s']}s  clean={f['clean_acc']:.4f}  {asr}")
        el = time.time() - t0
        print(f"  elapsed {el / 60:.1f} min, est. remaining {el / k * (len(todo) - k) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
