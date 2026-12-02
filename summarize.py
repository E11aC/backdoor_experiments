"""
Collect every result JSON into report-ready tables.

    python summarize.py --results results

Writes:
  results/all_runs.csv        one row per run (every number, for your appendix)
  results/summary.csv         mean / SD / 95% CI across seeds, per (attack, trigger, poison rate)
  results/summary.md          same table in markdown (paste into the report)
  results/per_class_asr.csv   class-specific ASR averaged over seeds (promised on the midterm slide)
"""
import argparse
import glob
import json
import math
import os

import pandas as pd

T95 = {1: float("nan"), 2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}


def ci95(sd, n):
    return T95.get(n, 1.96) * sd / math.sqrt(n) if n > 1 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    args = ap.parse_args()

    rows, pc_rows = [], []
    for path in sorted(glob.glob(os.path.join(args.results, "*.json"))):
        r = json.load(open(path))
        c, f = r["config"], r["final"]
        triggers = ["wanet", "sig", "refool"] if c["attack"] == "none" else [c["attack"]]
        for trig in triggers:
            ds = c.get("dataset", "gtsrb")  # older ResNet runs predate the dataset field
            rows.append(dict(dataset=ds, model=c["model"], epochs=c["epochs"], target=c["target"],
                             attack=c["attack"], trigger=trig, pratio=c["pratio"],
                             actual_pratio=r["actual_pratio"], n_poison=r["n_poison"], seed=c["seed"],
                             clean_acc=f["clean_acc"], clean_acc_macro=f["clean_acc_macro"],
                             asr=f[f"asr_{trig}"], ra=f[f"ra_{trig}"], psnr=f[f"psnr_{trig}"],
                             wanet_noise_acc=f.get("wanet_noise_acc"), train_s=r["train_s"], gpu=r["gpu"]))
            for cls, v in f[f"asr_per_class_{trig}"].items():
                pc_rows.append(dict(dataset=ds, model=c["model"], attack=c["attack"], trigger=trig, pratio=c["pratio"], seed=c["seed"],
                                    source_class=int(cls), asr=v))
    if not rows:
        print("no results found")
        return
    df = pd.DataFrame(rows)
    df.loc[df.attack == "none", "pratio"] = 0.0  # a clean run made with train.py stores the default pratio
    df.to_csv(os.path.join(args.results, "all_runs.csv"), index=False)

    keys = ["dataset", "model", "epochs", "target", "attack", "trigger", "pratio"]
    base = (df[df.attack == "none"].groupby(["dataset", "model", "epochs", "target"]).clean_acc.mean()
            .rename("baseline_clean_acc").reset_index().drop_duplicates())
    out = []
    for k, g in df.groupby(keys):
        n = g.seed.nunique()
        row = dict(zip(keys, k))
        row.update(n_seeds=n, actual_pratio=g.actual_pratio.mean(), n_poison=int(g.n_poison.mean()))
        for m in ["clean_acc", "asr", "ra", "psnr", "train_s"]:
            mu, sd = g[m].mean(), g[m].std(ddof=1) if n > 1 else float("nan")
            row[f"{m}_mean"], row[f"{m}_sd"] = mu, sd
            if m in ("clean_acc", "asr"):
                row[f"{m}_ci95"] = ci95(sd, n)
        if g.wanet_noise_acc.notna().any():
            row["wanet_noise_acc_mean"] = g.wanet_noise_acc.mean()
        out.append(row)
    s = pd.DataFrame(out).merge(base, on=["dataset", "model", "epochs", "target"], how="left")
    s["clean_acc_drop_pp"] = 100 * (s.baseline_clean_acc - s.clean_acc_mean)
    order = {"none": 0, "wanet": 1, "sig": 2, "refool": 3}
    s = s.sort_values(by=["dataset", "model", "epochs", "attack", "trigger", "pratio"],
                      key=lambda col: col.map(order) if col.name == "attack" else col)
    s.to_csv(os.path.join(args.results, "summary.csv"), index=False)

    def pm(mu, sd, scale=100):
        return f"{scale * mu:.2f}" + ("" if pd.isna(sd) else f" ± {scale * sd:.2f}")

    lines = ["| Dataset | Model | Attack | Trigger | Poison rate (actual) | Seeds | Clean acc % | Drop (pp) | ASR % | RA % | PSNR dB |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in s.iterrows():
        atk = "clean baseline" if r.attack == "none" else r.attack
        rate = "0" if r.attack == "none" else f"{r.pratio:.0%} ({r.actual_pratio:.2%})"
        lines.append(f"| {r.dataset} | {r.model} | {atk} | {r.trigger} | {rate} | {r.n_seeds} | {pm(r.clean_acc_mean, r.clean_acc_sd)} | "
                     f"{r.clean_acc_drop_pp:.2f} | {pm(r.asr_mean, r.asr_sd)} | {100 * r.ra_mean:.2f} | "
                     f"{r.psnr_mean:.1f} |")
    md = "\n".join(lines)
    open(os.path.join(args.results, "summary.md"), "w").write(md + "\n")
    print(md)

    pc = pd.DataFrame(pc_rows).groupby(["dataset", "model", "attack", "trigger", "pratio", "source_class"]).asr.mean().unstack(
        "source_class")
    pc.to_csv(os.path.join(args.results, "per_class_asr.csv"))
    print(f"\nwrote all_runs.csv, summary.csv, summary.md, per_class_asr.csv to {args.results}/")


if __name__ == "__main__":
    main()
