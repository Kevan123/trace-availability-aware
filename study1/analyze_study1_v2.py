"""
analyze_study1_v2.py: Study 1 tables for the revision.

  python analyze_study1_v2.py --in s1_task.jsonl --outdir results_s1_task

T is recomputed as 100 * mean of computed signals (revised Eq. 4). Fault detection
is reported two ways:
  single-pass  : the submitted rule (drop >= 0.15 for a signal, >= 5 for T) on pass 1 only;
  noise-aware  : mean drop over passes >= threshold AND every faulted pass is below
                 every clean pass (complete separation), so a 'fire' cannot be scoring noise.
"""
import argparse, json, os, math
import numpy as np, pandas as pd

SIG = ["E", "V", "S", "L", "C"]
FAM = {"evidence": "EVC", "consistency": "S", "coherence": "L"}


def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0, c - h), 3), round(min(1, c + h), 3))


def fmt(k, n):
    lo, hi = wilson(k, n); return f"{k}/{n} [{lo:.2f}, {hi:.2f}]"


def recompute(r, kappa=2, kfam=2):
    av = r.get("availability") or {}
    comp = [s for s in SIG if av.get(s) == "computed" and isinstance(r.get(s), (int, float))]
    n = len(comp); fams = sum(any(s in comp for s in v) for v in FAM.values())
    T = 100 * np.mean([r[s] for s in comp]) if n else np.nan
    naive = 100 * np.mean([r[s] if s in comp else 0.0 for s in SIG])
    rt = lambda t: "PUBLISH" if t >= 70 else ("REVIEW" if t >= 45 else "BLOCK")
    return {"n_comp": n, "n_fam": fams, "T_new": T, "T_naive": naive,
            "route_naive": rt(naive), "route_aware": "ABSTAIN" if n == 0 else rt(T),
            **{f"route_abs_k{k}": ("ABSTAIN" if n < k else rt(T)) for k in (1, 2, 3)},
            "route_abs_fam": "ABSTAIN" if (n == 0 or fams < kfam) else rt(T)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--outdir", required=True)
    a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True)
    rows = [json.loads(l) for l in open(a.inp)]
    df = pd.concat([pd.DataFrame(rows), pd.DataFrame([recompute(r) for r in rows])], axis=1)
    out = []
    P = lambda *x: out.append(" ".join(map(str, x)))
    P("records", len(df), "| passes", df.pass_id.nunique(), "| errors", df["error"].notna().sum(),
      "| scorer", df.scorer_version.dropna().unique().tolist(), "| regime_mode", df.regime_mode.unique().tolist())
    clean = df[df.condition == "clean"]

    # availability (pass 1) with reasons
    c1 = clean[clean.pass_id == 1]
    av = []
    for (t, rg), g in c1.groupby(["step_type", "regime"]):
        for s in SIG:
            st = g.availability.apply(lambda d: (d or {}).get(s)); rs = g.availability_reason.apply(lambda d: (d or {}).get(s))
            av.append({"step_type": t, "regime": rg, "signal": s, "n": len(g),
                       "computed": int((st == "computed").sum()), "not_applicable": int((st == "not_applicable").sum()),
                       "degenerate": int((st == "degenerate").sum()), "reasons": "; ".join(sorted(set(map(str, rs))))})
    pd.DataFrame(av).to_csv(f"{a.outdir}/availability.csv", index=False)

    # policy comparison per pass, then mean and range across passes
    pol = []
    for p, g in clean.groupby("pass_id"):
        for col in ["route_naive", "route_aware", "route_abs_k1", "route_abs_k2", "route_abs_k3", "route_abs_fam"]:
            vc = g[col].value_counts()
            pol.append({"pass": p, "policy": col, **{r: int(vc.get(r, 0)) for r in ["PUBLISH", "REVIEW", "BLOCK", "ABSTAIN"]},
                        "single_signal_publish": int(((g[col] == "PUBLISH") & (g.n_comp < 2)).sum()), "n": len(g)})
    pol = pd.DataFrame(pol); pol.to_csv(f"{a.outdir}/policy_by_pass.csv", index=False)
    P("\npolicy counts on clean steps: mean [min, max] over passes")
    for col, g in pol.groupby("policy", sort=False):
        P(" ", col, " | ".join(f"{r} {g[r].mean():.1f} [{g[r].min()}, {g[r].max()}]" for r in ["PUBLISH", "REVIEW", "BLOCK", "ABSTAIN", "single_signal_publish"]))

    # run-to-run noise on clean steps
    nz = clean.groupby(["task_id", "step_index"]).agg(T_sd=("T_new", "std"), T_range=("T_new", lambda x: x.max() - x.min()),
                                                      route_flip=("route_abs_k2", "nunique"))
    P(f"\nclean-step noise: mean SD of T {nz.T_sd.mean():.2f}, max range {nz.T_range.max():.1f}; steps whose route changes across passes {(nz.route_flip > 1).sum()}/{len(nz)}")
    for s in SIG:
        sd = clean.groupby(["task_id", "step_index"])[s].std().dropna()
        if len(sd): P(f"  {s}: mean across-pass SD {sd.mean():.3f}, max {sd.max():.3f}")

    # fault detection
    fl = df[df.condition == "faulted"]
    det = []
    for (tid, si, ft), g in fl.groupby(["task_id", "step_index", "fault_type"]):
        c = clean[(clean.task_id == tid) & (clean.step_index == si)]
        exp = g.expected_signal.iloc[0] or []
        rec = {"task_id": tid, "step_index": si, "fault_type": ft, "expected": ",".join(exp) or "none"}
        def fires(s, single):
            cv, fv = c[s].dropna(), g[s].dropna()
            if single:
                cv, fv = c[c.pass_id == 1][s].dropna(), g[g.pass_id == 1][s].dropna()
                return bool(len(cv) and len(fv) and cv.iloc[0] - fv.iloc[0] >= (5 if s == "T_new" else 0.15))
            if not (len(cv) and len(fv)): return False
            thr = 5 if s == "T_new" else 0.15
            return bool(cv.mean() - fv.mean() >= thr and fv.max() < cv.min())
        for mode, single in [("single", True), ("robust", False)]:
            rec[f"exp_{mode}"] = any(fires(s, single) for s in exp) if exp else None
            rec[f"any_{mode}"] = any(fires(s, single) for s in SIG)
            rec[f"Tdrop_{mode}"] = fires("T_new", single)
        det.append(rec)
    det = pd.DataFrame(det); det.to_csv(f"{a.outdir}/fault_detection.csv", index=False)
    P("\nfault detection: single-pass rule vs noise-aware rule")
    for (ft, rg), g in det.merge(df[["task_id", "regime"]].drop_duplicates(), on="task_id").groupby(["fault_type", "regime"]):
        n = len(g); parts = []
        for m in ["single", "robust"]:
            e = g[f"exp_{m}"].dropna()
            parts.append(f"{m}: expected {fmt(int(e.sum()), len(e)) if len(e) else 'n/a'}, any {fmt(int(g[f'any_{m}'].sum()), n)}, T drop {fmt(int(g[f'Tdrop_{m}'].sum()), n)}")
        P(f"  {ft} ({rg}, n={n}) | " + " | ".join(parts))

    # fallbacks
    dg = pd.DataFrame([r.get("diagnostics") or {} for r in rows]).fillna(0)
    if len(dg.columns): P("\nshare of steps with a scorer fallback:", (dg > 0).mean().round(3).to_dict())
    open(f"{a.outdir}/summary.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out))


if __name__ == "__main__":
    main()
