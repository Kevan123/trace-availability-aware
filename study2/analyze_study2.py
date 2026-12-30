"""
analyze_study2.py: tables for the rebuilt Study 2.

  python analyze_study2.py --steps study2_steps.jsonl --data step_level_loans.xlsx --outdir results_study2

Outputs CSV tables and a plain-text summary. Every rate carries a Wilson 95%
interval; every comparison with the out-of-fold risk model is made at a matched
approval count, so approval-rate differences cannot masquerade as quality
differences (the error in the submitted version, diagnostic Section 3 row 1).
Outcome analyses are restricted to booked loans by construction of the data;
the summary states this (selective labels).
"""
import argparse, json, os, math
import numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
import study2_config as cfg

SIG = cfg.SIGNALS


def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 4), round(min(1.0, c + h), 4))


def rate_row(label, k, n):
    lo, hi = wilson(k, n)
    return {"group": label, "k": int(k), "n": int(n), "rate": round(k / n, 4) if n else np.nan, "ci_lo": lo, "ci_hi": hi}


def sigmoid(t): return 1 / (1 + math.exp(-t))


def eq4(g, b=cfg.RISK_BIAS):
    return 100 * (sigmoid(g - b) - sigmoid(-b)) / (sigmoid(1 - b) - sigmoid(-b))


def route_from(T, ncomp, kappa):
    if ncomp == 0 or (kappa is not None and ncomp < kappa): return "ABSTAIN"
    if T >= cfg.TAU_PUB: return "PUBLISH"
    if T >= cfg.TAU_REV: return "REVIEW"
    return "BLOCK"


def step_policies(r, kappa):
    av = r.get("availability") or {}
    comp = [s for s in SIG if av.get(s) == "computed" and isinstance(r.get(s), (int, float))]
    vals = {s: float(r[s]) for s in comp}
    n = len(comp)
    naive_mean = sum(vals.get(s, 0.0) for s in SIG) / len(SIG)
    aware_mean = sum(vals.values()) / n if n else None
    out = {"n_computed": n,
           "n_families": sum(any(s in comp for s in fam) for fam in cfg.SIGNAL_FAMILIES.values()),
           "T_naive": 100 * naive_mean,
           "T_aware": None if aware_mean is None else 100 * aware_mean,
           "T_eq4": None if aware_mean is None else eq4(aware_mean)}
    out["route_naive"] = route_from(out["T_naive"], len(SIG), None)
    out["route_aware"] = "ABSTAIN" if n == 0 else route_from(out["T_aware"], n, None)
    out["route_abstain"] = "ABSTAIN" if n == 0 else route_from(out["T_aware"], n, kappa)
    out["route_abstain_family"] = ("ABSTAIN" if n == 0 or out["n_families"] < cfg.KAPPA_FAMILIES
                                   else route_from(out["T_aware"], n, None))
    return out


def kappa_stats(x, y):
    x, y = np.asarray(x), np.asarray(y); po = (x == y).mean()
    pe = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
    b = int(((x == 1) & (y == 0)).sum()); c = int(((x == 0) & (y == 1)).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c > 0 else 1.0
    return {"agreement": round(po, 4), "kappa": round((po - pe) / (1 - pe), 4) if pe < 1 else np.nan,
            "PABAK": round(2 * po - 1, 4), "mcnemar_b": b, "mcnemar_c": c, "mcnemar_p_exact": p}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--calls", default=None); ap.add_argument("--outdir", default="results_study2")
    a = ap.parse_args(argv)
    os.makedirs(a.outdir, exist_ok=True)
    all_rows = [json.loads(l) for l in open(a.steps)]
    fault_rows = [r for r in all_rows if r.get("condition") == "faulted"]
    rows = [r for r in all_rows if r.get("condition", "clean") != "faulted"]   # main tables: agent's own steps
    st = pd.DataFrame(rows)
    if st.get("mock", pd.Series([False])).any():
        print("WARNING: mock data. Tables are for pipeline testing only and must not be reported.")
    for k in cfg.KAPPA_SENSITIVITY:
        pol = pd.DataFrame([step_policies(r, k) for r in rows])
        for c in ["route_abstain"]:
            st[f"{c}_k{k}"] = pol[c].values
    pol = pd.DataFrame([step_policies(r, cfg.KAPPA) for r in rows])
    st = pd.concat([st.reset_index(drop=True), pol], axis=1)
    summary = []
    S = lambda *x: summary.append(" ".join(str(i) for i in x))

    # T1 availability by stage x step type x signal
    av = []
    for (stage, t), g in st.groupby(["stage", "step_type"]):
        for s in SIG:
            states = g["availability"].apply(lambda d: (d or {}).get(s, "missing"))
            n = len(states); k_na = int((states == "not_applicable").sum())
            av.append({"stage": stage, "step_type": t, "signal": s, "steps": n,
                       "computed": int((states == "computed").sum()), "degenerate": int((states == "degenerate").sum()),
                       "not_applicable": k_na, "na_ci_lo": wilson(k_na, n)[0], "na_ci_hi": wilson(k_na, n)[1]})
    pd.DataFrame(av).to_csv(f"{a.outdir}/T1_availability.csv", index=False)
    # T1b: why each signal was unavailable (scorer-reported reasons)
    rs = []
    for r in rows:
        for sname, why in (r.get("availability_reason") or {}).items():
            rs.append({"regime": r.get("regime"), "stage": r["stage"], "step_type": r["step_type"],
                       "signal": sname, "reason": why})
    if rs:
        pd.DataFrame(rs).value_counts().rename("n").reset_index().to_csv(f"{a.outdir}/T1b_availability_reasons.csv", index=False)
    # T1c: silent-fallback rates inside the scorer (per step)
    dg = pd.DataFrame([r.get("diagnostics") or {} for r in rows]).fillna(0)
    if len(dg.columns):
        (dg > 0).mean().round(4).rename("share_of_steps").to_csv(f"{a.outdir}/T1c_scorer_fallbacks.csv")

    # T2 step-level policy comparison
    t2 = []
    for p in ["route_naive", "route_aware", "route_abstain", "route_abstain_family"]:
        vc = st[p].value_counts(normalize=True)
        fa = int(((st[p] == "PUBLISH") & (st.n_computed < cfg.KAPPA)).sum())
        sb = int(((st[p] == "BLOCK") & (st.route_aware != "BLOCK")).sum())
        t2.append({"policy": p, **{r: round(vc.get(r, 0), 4) for r in ["PUBLISH", "REVIEW", "BLOCK", "ABSTAIN"]},
                   "single_signal_publish": fa, "blocks_due_to_unavailability": sb, "steps": len(st)})
    pd.DataFrame(t2).to_csv(f"{a.outdir}/T2_policy_steps.csv", index=False)
    t2k = [{"kappa": k, **st[f"route_abstain_k{k}"].value_counts(normalize=True).round(4).to_dict()}
           for k in cfg.KAPPA_SENSITIVITY]
    pd.DataFrame(t2k).to_csv(f"{a.outdir}/T2b_kappa_sensitivity.csv", index=False)

    # Loan-level aggregation: worst route over steps (severity order in config)
    sev = cfg.ROUTE_SEVERITY; inv = {0: "PUBLISH", 1: "REVIEW_OR_ABSTAIN", 2: "BLOCK"}
    if "regime" not in st.columns:
        st["regime"] = "unknown"
    for c, dflt in [("pti_cap", None), ("zero_rate", False)]:
        if c not in st.columns:
            st[c] = dflt
    st["pti_cap"] = st["pti_cap"].fillna(-1)
    key = ["loan_id", "pass_id", "risk_tool", "regime", "pti_cap", "zero_rate"]
    st["sev"] = st.route_abstain.map(sev)
    loan = st.groupby(key).agg(trust_sev=("sev", "max"),
                               mean_T=("T_aware", "mean"),
                               any_abstain=("route_abstain", lambda s: (s == "ABSTAIN").any())).reset_index()
    syn = st[st.step_type == "synthesize"].groupby(key)["sev"].max().rename("trust_sev_synth_only").reset_index()
    fin = st[(st.stage == "final") & (st.step_type == "synthesize")][key + ["agent_label"]].rename(columns={"agent_label": "agent_decision"})
    loan = loan.merge(syn, on=key).merge(fin, on=key, how="left")
    loan["trust_route"] = loan.trust_sev.map(inv)
    loan["governed"] = np.where(loan.trust_sev == 0, loan.agent_decision, "HUMAN")
    d = pd.read_excel(a.data) if a.data.endswith("xlsx") else pd.read_csv(a.data)
    if "loan_id" not in d.columns and "ID" in d.columns:
        d = d.rename(columns={"ID": "loan_id"})
    loan = loan.merge(d[["loan_id", "Observed_Is_Delinquent", "Observed_Delinquent_Balance_Exposure",
                         cfg.OOF_RISK_FIELD, "Final_Expert_Pass", "Expert_Final_Route"]], on="loan_id", how="left")
    loan.to_csv(f"{a.outdir}/loan_level.csv", index=False)

    # T3 delinquency by route / decision (booked loans only)
    t3 = []
    groups = []
    for kk, g in loan.groupby(["pass_id", "risk_tool", "regime", "pti_cap"]):
        groups.append((kk, g, "all"))
        groups.append((kk, g[~g.zero_rate.astype(bool)], "excl_zero_rate"))
    for (pid, rt, rg, cap), g, subset in groups:
        D = g.Observed_Is_Delinquent
        for col in ["trust_route", "agent_decision", "governed"]:
            for lab, h in g.groupby(col):
                t3.append({"pass_id": pid, "risk_tool": rt, "regime": rg, "pti_cap": cap, "subset": subset, "by": col, **rate_row(lab, h.Observed_Is_Delinquent.sum(), len(h)),
                           "delinq_exposure": round(h.Observed_Delinquent_Balance_Exposure.sum(), 2)})
        # T4 matched-approval comparison with the OOF baseline
        appr = g.agent_decision == "APPROVE"; auto = g.governed == "APPROVE"
        for lab, m in [("agent_approve", appr), ("governed_auto_approve", auto)]:
            N = int(m.sum())
            if 0 < N < len(g):
                base = g.nsmallest(N, cfg.OOF_RISK_FIELD)
                S(f"[pass {pid}, risk_tool={rt}, regime={rg}, pti_cap={cap}, {subset}] {lab}: N={N}; delinquent {int(g[m].Observed_Is_Delinquent.sum())} "
                  f"exposure {g[m].Observed_Delinquent_Balance_Exposure.sum():.0f} | OOF-risk baseline at same N: "
                  f"delinquent {int(base.Observed_Is_Delinquent.sum())} exposure {base.Observed_Delinquent_Balance_Exposure.sum():.0f}")
        if g.mean_T.notna().all() and g.Observed_Is_Delinquent.nunique() == 2:
            S(f"[pass {pid}, risk_tool={rt}, regime={rg}, pti_cap={cap}, {subset}] AUC(-mean T) = {roc_auc_score(g.Observed_Is_Delinquent, -g.mean_T):.3f}; "
              f"AUC(OOF risk) = {roc_auc_score(g.Observed_Is_Delinquent, g[cfg.OOF_RISK_FIELD]):.3f}")
    pd.DataFrame(t3).to_csv(f"{a.outdir}/T3_outcomes_by_route.csv", index=False)

    # T5 run-to-run variability
    if st.pass_id.nunique() > 1:
        v = st.groupby(["loan_id", "step_index", "risk_tool", "regime", "pti_cap"]).agg(T_sd=("T_aware", "std"),
                                                                    flips=("route_abstain", "nunique")).reset_index()
        S(f"run-to-run: mean SD of T = {v.T_sd.mean():.2f}; share of steps with any route change = {(v.flips > 1).mean():.3f}")
        v.to_csv(f"{a.outdir}/T5_variability.csv", index=False)

    # T6 cost
    calls = a.calls or a.steps.replace(".jsonl", "_llm_calls.jsonl")
    if os.path.exists(calls):
        c = pd.DataFrame([json.loads(l) for l in open(calls)])
        nl = c[[k for k in ["loan_id", "pass_id", "risk_tool", "regime", "pti_cap"] if k in c.columns]].drop_duplicates().shape[0]
        S(f"agent LLM calls: {len(c)} ({len(c)/nl:.1f} per loan per pass); prompt tokens {c.prompt_tokens.sum():.0f}; "
          f"completion tokens {c.completion_tokens.sum():.0f}; mean latency {c.latency_s.mean():.2f}s")
    S(f"scoring calls: {len(st)} ({len(st)/st[key].drop_duplicates().shape[0]:.1f} steps per loan per pass); "
      f"mean scoring latency {pd.to_numeric(st.score_latency_s, errors='coerce').mean():.2f}s; errors {st.score_error.notna().sum()}")

    # T7 exploratory comparison with recorded expert labels (secondary; see diagnostic 2.2)
    t7 = []
    stage_map = {"data_eligibility": "Data_Eligibility", "affordability": "Affordability",
                 "credit_risk": "Credit_Risk", "loan_structure": "Loan_Structure"}
    lab = st[st.step_type == "synthesize"][key + ["stage", "agent_label"]]
    for sname, col in stage_map.items():
        m = lab[lab.stage == sname].merge(d[["loan_id", f"{col}_Expert_Pass"]], on="loan_id")
        m = m[m.agent_label.isin(["PASS", "FAIL", "REFER"])]
        if len(m):
            t7.append({"stage": sname, "n": len(m), **kappa_stats((m.agent_label == "PASS").astype(int), m[f"{col}_Expert_Pass"])})
    pd.DataFrame(t7).to_csv(f"{a.outdir}/T7_exploratory_expert_agreement.csv", index=False)

    # T8: fault detection on real trajectories (clean step vs its faulted copy, same loan, pass and regime)
    pk = lambda r: (r["loan_id"], r["step_index"], r.get("pass_id"), r.get("regime"), r.get("pti_cap"), r.get("risk_tool"))
    clean_ix = {pk(r): r for r in rows if r["step_type"] == "synthesize"}
    t8 = []
    for fr in fault_rows:
        cr = clean_ix.get(pk(fr))
        if not cr:
            continue
        rec = {"regime": fr.get("regime"), "fault_type": fr.get("fault_type"), "stage": fr["stage"]}
        for s_ in SIG:
            cv, fv = cr.get(s_), fr.get(s_)
            rec[f"drop_{s_}"] = (cv - fv) if isinstance(cv, (int, float)) and isinstance(fv, (int, float)) else None
        exp = fr.get("expected_signal") or []
        rec["expected_fired"] = any((rec.get(f"drop_{s_}") or 0) >= 0.15 for s_ in exp)
        rec["expected_available"] = any(rec.get(f"drop_{s_}") is not None for s_ in exp)
        rec["any_fired"] = any((rec.get(f"drop_{s_}") or 0) >= 0.15 for s_ in SIG)
        pc, pf = step_policies(cr, cfg.KAPPA), step_policies(fr, cfg.KAPPA)
        tc, tf = pc["T_aware"], pf["T_aware"]
        rec["T_drop"] = (tc - tf) if tc is not None and tf is not None else None
        rec["T_dropped_5"] = rec["T_drop"] is not None and rec["T_drop"] >= 5
        rec["route_clean"], rec["route_faulted"] = pc["route_abstain"], pf["route_abstain"]
        rec["route_changed"] = pc["route_abstain"] != pf["route_abstain"]
        t8.append(rec)
    if t8:
        f8 = pd.DataFrame(t8); f8.to_csv(f"{a.outdir}/T8_fault_pairs.csv", index=False)
        out8 = []
        for (rg, ft), g in f8.groupby(["regime", "fault_type"]):
            n = len(g); ea = g[g.expected_available]
            out8.append({"regime": rg, "fault_type": ft, "n": n,
                         "expected_signal_available": rate_row("", int(g.expected_available.sum()), n)["rate"],
                         **{f"expected_fired_{k}": v for k, v in rate_row("", int(ea.expected_fired.sum()), len(ea)).items() if k in ("k", "n", "rate", "ci_lo", "ci_hi")},
                         **{f"any_fired_{k}": v for k, v in rate_row("", int(g.any_fired.sum()), n).items() if k in ("k", "rate", "ci_lo", "ci_hi")},
                         **{f"T_drop5_{k}": v for k, v in rate_row("", int(g.T_dropped_5.sum()), n).items() if k in ("k", "rate", "ci_lo", "ci_hi")},
                         **{f"route_changed_{k}": v for k, v in rate_row("", int(g.route_changed.sum()), n).items() if k in ("k", "rate", "ci_lo", "ci_hi")}})
        pd.DataFrame(out8).to_csv(f"{a.outdir}/T8_fault_detection.csv", index=False)
        S(f"fault pairs scored: {len(f8)} (see T8_fault_detection.csv)")

    # T9: do trust scores separate the agent's correct and incorrect stage conclusions? (clean steps only)
    if "agent_correct" in st.columns:
        sy = st[(st.step_type == "synthesize") & st.agent_correct.notna()].copy()
        t9 = []
        for (rg, pid), g in sy.groupby(["regime", "pass_id"]):
            k_wrong = int((g.agent_correct == False).sum()); n = len(g)
            row9 = {"regime": rg, "pass_id": pid, "steps": n, "agent_wrong": k_wrong,
                    "agent_error_rate": rate_row("", k_wrong, n)["rate"],
                    "error_ci_lo": rate_row("", k_wrong, n)["ci_lo"], "error_ci_hi": rate_row("", k_wrong, n)["ci_hi"]}
            gg = g[g.T_aware.notna()]
            if gg.agent_correct.nunique() == 2:
                row9["AUC_T_correct_vs_wrong"] = round(roc_auc_score(gg.agent_correct.astype(int), gg.T_aware), 3)
                for s_ in SIG:
                    v = gg[gg[s_].notna()] if s_ in gg else gg.iloc[0:0]
                    if len(v) and v.agent_correct.nunique() == 2:
                        row9[f"AUC_{s_}"] = round(roc_auc_score(v.agent_correct.astype(int), v[s_]), 3)
            for rt in ["PUBLISH", "REVIEW", "BLOCK", "ABSTAIN"]:
                row9[f"wrong_routed_{rt}"] = int(((g.agent_correct == False) & (g.route_abstain == rt)).sum())
            t9.append(row9)
        pd.DataFrame(t9).to_csv(f"{a.outdir}/T9_agent_correctness.csv", index=False)
        S("agent correctness vs trust scores: see T9_agent_correctness.csv")

    S("Scope: outcomes exist only for booked loans; no statement applies to declined applications.")
    open(f"{a.outdir}/summary.txt", "w").write("\n".join(summary) + "\n")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
