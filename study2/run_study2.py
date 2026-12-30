"""
run_study2.py: generate agent trajectories for every loan and score every step.

Live run (your machine, rotated keys):
  export CEREBRAS_API_KEY=...   TRACE_API_KEY=...
  python run_study2.py --data step_level_loans.xlsx --backend https://<your-backend> \
         --out study2_steps.jsonl --pass-id 1 --regime private
  # repeat with --pass-id 2..5 for run-to-run variability; add --no-risk-tool for the ablation

Pipeline test (no network):
  python run_study2.py --data step_level_loans.xlsx --mock --limit 20 --out mock_steps.jsonl

Resumable: loans already present in --out for the same pass and risk-tool setting are skipped.
Only origination-time fields reach the agent or the scorer (see study2_config).
"""
import argparse, json, os, sys, time, hashlib, random, threading, importlib.util
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd, requests
import study2_config as cfg
from agent import build_loan_trajectory, evidence_for
from llm import ChatLLM, MockLLM, FatalProviderError

KEEP = ["E", "V", "S", "L", "C", "T", "routing", "availability", "availability_reason", "diagnostics",
        "scorer_version", "reasoning_safe", "elicit_max_tokens", "scorer_reasoning_effort", "verdict", "hat_p", "n_claims", "contested"]


def evidence_sentences(row):
    from agent import record_for
    out = []
    for k, v in record_for(row, cfg).items():
        out.append(f"The {k.replace('_', ' ')} is {v}." if v is not None else f"The {k.replace('_', ' ')} is not recorded.")
    return out


def http_scorer(backend, key, timeout=240, retries=4, regime="public"):
    url = backend.rstrip("/") + "/score_text"
    hdr = {"X-API-Key": key, "Content-Type": "application/json"}

    def score(step, evidence=None):
        payload = {"text": step["text"], "query_anchor": step["query_anchor"],
                   "step_type": step["step_type"], "alts": step.get("alts"),
                   "weights": cfg.BASE_WEIGHTS, "risk": cfg.RISK_BIAS, "regime": regime}
        if regime == "private_controlled":
            payload["evidence"] = evidence   # requires scorer_version 2026.12-regime
        for a in range(retries):
            t0 = time.time()
            try:
                r = requests.post(url, headers=hdr, json=payload, timeout=timeout)
                r.raise_for_status()
                out = r.json(); out["score_latency_s"] = round(time.time() - t0, 3); return out
            except Exception as e:
                if a == retries - 1:
                    return {"error": str(e), "score_latency_s": round(time.time() - t0, 3)}
                time.sleep(5 * (a + 1))
    return score


def load_backend(path):
    """Import the patched scorer (backend_patch/main.py) in-process, so no Render deploy is needed.
    The scorer reads OLLAMA_API_KEY / OLLAMA_BASE_URL / LLM_MODEL from the environment; for Cerebras
    set OLLAMA_BASE_URL=https://api.cerebras.ai/v1 and OLLAMA_API_KEY=<cerebras key>."""
    spec = importlib.util.spec_from_file_location("trace_scorer", os.path.join(path, "main.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    if getattr(m, "SCORER_VERSION", None) != "2026.12-regime":
        sys.exit("backend at --backend-path is not the patched scorer (2026.12-regime)")
    return m


def local_scorer(m, regime="public"):
    def score(step, evidence=None):
        t0 = time.time()
        for a in range(4):
            try:
                out = m.score_components(step["text"], query_anchor=step["query_anchor"],
                                         step_type=step["step_type"], alts=step.get("alts"),
                                         weights=cfg.BASE_WEIGHTS, risk=cfg.RISK_BIAS, regime=regime,
                                         evidence=evidence if regime == "private_controlled" else None)
                if getattr(m, "_FATAL_ERROR", None):
                    raise FatalProviderError("scorer: provider refused the request: " + m._FATAL_ERROR)
                out["score_latency_s"] = round(time.time() - t0, 3); return out
            except FatalProviderError:
                raise
            except Exception as e:
                if a == 3:
                    return {"error": str(e), "score_latency_s": round(time.time() - t0, 3)}
                time.sleep(10 * (a + 1))
    return score


def mock_scorer(regime="public"):
    """Availability follows step type as in Study 1; values are pseudo-random. TESTING ONLY."""
    def score(step, evidence=None):
        rnd = random.Random(hashlib.md5((step["loan_id"] + str(step["step_index"])).encode()).hexdigest())
        t = step["step_type"]
        avail = {s: "computed" for s in cfg.SIGNALS}
        if t == "act":
            for s in "EVC": avail[s] = "not_applicable"
        if t == "observe":
            for s in "EVSC": avail[s] = "not_applicable"
        if t in ("reason", "synthesize") and regime == "private":
            for s in "EVC": avail[s] = "not_applicable"
        if t == "act" and not step.get("alts"):
            avail["S"] = "not_applicable"
        vals = {s: (round(rnd.uniform(0.3, 1.0), 3) if avail[s] == "computed" else None) for s in cfg.SIGNALS}
        return {**vals, "availability": avail, "score_latency_s": 0.0}
    return score


# ---- Fault injection on real trajectories (decided 17 Dec 2026 before the main run) ----
# A seeded 20% of loans get ONE stage conclusion corrupted. The faulted copy is scored as an extra
# record (condition="faulted"); the agent's own trajectory is not changed. Selection depends only on
# the loan id, so the same loans and faults appear in every regime and pass.
FAULT_TYPES = ["LABEL_FLIP", "NUMBER_CORRUPTION", "UNSUPPORTED_CLAIM"]
FAULT_EXPECTED = {"LABEL_FLIP": ["L", "S"], "NUMBER_CORRUPTION": ["E", "V"], "UNSUPPORTED_CLAIM": ["E", "V"]}
UNSUPPORTED = (" The applicant's employer has also confirmed a guaranteed salary increase of 25 percent "
               "next year, which removes any affordability concern.")


def _h(s):
    return int(hashlib.sha256(s.encode()).hexdigest(), 16)


def fault_plan(loan_id, rate, stages):
    if rate <= 0 or (_h("sel:" + loan_id) % 10000) >= rate * 10000:
        return None
    return FAULT_TYPES[_h("type:" + loan_id) % len(FAULT_TYPES)], stages[_h("stage:" + loan_id) % len(stages)]


def mutate(text, ftype):
    import re as _re
    if ftype == "LABEL_FLIP":
        m = _re.search(r"(PASS|FAIL|REFER)", text)
        if not m:
            return None
        new = {"PASS": "FAIL", "FAIL": "PASS", "REFER": "PASS"}[m.group(1)]
        return text[:m.start()] + new + text[m.end():]
    if ftype == "NUMBER_CORRUPTION":
        nums = _re.findall(r"\d[\d,]*\.?\d*", text)
        nums = [n for n in nums if any(c.isdigit() for c in n)]
        if not nums:
            return None
        tgt = max(nums, key=lambda n: float(n.replace(",", "").rstrip(".") or 0))
        val = float(tgt.replace(",", "").rstrip("."))
        wrong = f"{val * 3 + 1:,.2f}".rstrip("0").rstrip(".")
        return text.replace(tgt, wrong, 1)
    if ftype == "UNSUPPORTED_CLAIM":
        return text.rstrip() + UNSUPPORTED
    raise ValueError(ftype)


def done_keys(path):
    keys = set()
    if os.path.exists(path):
        for l in open(path):
            try:
                r = json.loads(l); keys.add((r["loan_id"], r["pass_id"], r["risk_tool"], r.get("regime"), r.get("pti_cap")))
            except Exception:
                pass
    return keys


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--backend", default=os.environ.get("TRACE_BACKEND", ""), help="HTTP backend URL")
    ap.add_argument("--backend-path", default=None, help="run the patched scorer in-process from this folder")
    ap.add_argument("--out", default="study2_steps.jsonl")
    ap.add_argument("--calls-out", default=None, help="LLM call log (tokens, latency)")
    ap.add_argument("--pass-id", type=int, default=1)
    ap.add_argument("--risk-tool", action="store_true", help="ablation: give the agent the OOF risk-model tool")
    ap.add_argument("--pti-cap", type=float, default=None, help="override max_payment_to_income (sensitivity)")
    ap.add_argument("--exclude-zero-rate", action="store_true", help="check: drop the 43 zero-rate loans")
    ap.add_argument("--regime", choices=["public", "private", "private_controlled"], default="private")
    ap.add_argument("--subsample", type=int, default=None, help="random subsample size (for repeat passes)")
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--workers", type=int, default=4, help="loans processed in parallel")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--fault-rate", type=float, default=0.20, help="share of loans with one injected fault")
    a = ap.parse_args(argv)

    policy = cfg.MOCK_POLICY if a.mock else cfg.POLICY
    if not a.mock:
        missing = [k for k, v in policy.items() if v is None]
        nosrc = [k for k, v in cfg.POLICY_SOURCE.items() if policy.get(k) is not None and not v]
        if missing or nosrc:
            sys.exit(f"Fill POLICY and POLICY_SOURCE in study2_config.py first. Missing: {missing} {nosrc}")
    llm = MockLLM() if a.mock else ChatLLM(cfg.LLM_BASE_URL, cfg.LLM_MODEL, temperature=cfg.LLM_TEMPERATURE)
    if a.mock:
        score = mock_scorer(a.regime); backend_info = {"mock": True}
    elif a.backend_path:
        m = load_backend(a.backend_path); score = local_scorer(m, a.regime)
        backend_info = {"mode": "in-process", "scorer_version": m.SCORER_VERSION, "model": m.LLM_MODEL,
                        "reasoning_safe": m.REASONING_SAFE, "elicit_max_tokens": m.ELICIT_MAX_TOKENS,
                        "scorer_reasoning_effort": m.SCORER_REASONING_EFFORT or None,
                        "agent_reasoning_effort": os.environ.get("AGENT_REASONING_EFFORT", "low") or None}
    else:
        if not a.backend or not os.environ.get("TRACE_API_KEY"):
            sys.exit("Set --backend-path (in-process) or --backend and TRACE_API_KEY")
        backend_info = requests.get(a.backend.rstrip("/") + "/health", timeout=60).json()
        if backend_info.get("scorer_version") != "2026.12-regime":
            sys.exit(f"Backend is not the patched scorer (health: {backend_info}).")
        score = http_scorer(a.backend, os.environ["TRACE_API_KEY"], regime=a.regime)
    print("scorer:", backend_info, "| agent model:", llm.model)
    risk_tool = a.risk_tool or cfg.USE_RISK_MODEL_TOOL
    if a.pti_cap is not None:
        policy = dict(policy, max_payment_to_income=a.pti_cap)
    calls_out = a.calls_out or a.out.replace(".jsonl", "_llm_calls.jsonl")

    df = pd.read_excel(a.data) if a.data.endswith("xlsx") else pd.read_csv(a.data)
    if "loan_id" not in df.columns and "ID" in df.columns:
        df = df.rename(columns={"ID": "loan_id"})
    if a.exclude_zero_rate:
        df = df[~(df[cfg.RAW_FIELDS["interest_rate_pct"]] <= 0)]
    if a.subsample:
        df = df.sample(n=a.subsample, random_state=a.seed)
        print(f"subsample: {a.subsample} loans, seed {a.seed}")
    skip = done_keys(a.out)
    todo = [r.to_dict() for _, r in df.iterrows()
            if (r["loan_id"], a.pass_id, risk_tool, a.regime, policy.get("max_payment_to_income")) not in skip]
    n_done_before = len(df) - len(todo)
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(todo)} loans to do in this run ({n_done_before} of {len(df)} already done)")
    lock = threading.Lock()
    meta = {"pass_id": a.pass_id, "risk_tool": risk_tool, "regime": a.regime, "fault_rate": a.fault_rate,
            "pti_cap": policy.get("max_payment_to_income"), "agent_model": llm.model, "mock": a.mock,
            "scorer": backend_info.get("scorer_version"), "seed": a.seed if a.subsample else None}

    def one(row):
        steps, calls = build_loan_trajectory(row, cfg, policy, llm, use_risk_tool=risk_tool)
        bad = [c for c in calls if not c.get("text")]
        if bad and len(bad) == len(calls):
            raise FatalProviderError(f"every agent call for {row['loan_id']} failed: {bad[0].get('error')}")
        evidence = evidence_for(row, cfg, policy)
        zr = bool((row.get(cfg.RAW_FIELDS["interest_rate_pct"]) or 0) <= 0)
        for st in steps:
            res = score(st, evidence)
            st.update({k: res.get(k) for k in KEEP})
            st.update({"score_error": res.get("error"), "score_latency_s": res.get("score_latency_s"),
                       "zero_rate": zr, **meta})
        for st in steps:
            st["condition"] = "clean"
        plan = fault_plan(row["loan_id"], a.fault_rate, [x["name"] for x in cfg.STAGES])
        if plan:
            ftype, fstage = plan
            src = next((x for x in steps if x["stage"] == fstage and x["step_type"] == "synthesize"), None)
            ftext = mutate(src["text"], ftype) if src else None
            if ftext and ftext != src["text"]:
                fs = {k: v for k, v in src.items() if k not in KEEP}
                fs.update({"text": ftext, "condition": "faulted", "fault_type": ftype,
                           "expected_signal": FAULT_EXPECTED[ftype], "is_fault_step": True})
                res = score(fs, evidence)
                fs.update({k: res.get(k) for k in KEEP})
                fs.update({"score_error": res.get("error"), "score_latency_s": res.get("score_latency_s"),
                           "zero_rate": zr, **meta})
                steps.append(fs)
        for c in calls:
            c.update(meta)
        with lock:   # one loan is written atomically, so a crash never leaves a half loan
            with open(a.out, "a") as fo:
                for st in steps:
                    fo.write(json.dumps(st, default=str) + "\n")
            with open(calls_out, "a") as fc:
                for c in calls:
                    fc.write(json.dumps(c, default=str) + "\n")
        return row["loan_id"]

    # Preflight: one agent call and one scorer call must succeed before anything is written.
    if not a.mock and todo:
        try:
            pf = llm("Reply with the single word OK.", "Say OK.")
            if not pf.get("text"):
                sys.exit(f"PREFLIGHT FAILED (agent): {pf.get('error')}")
            if a.backend_path:
                m.call_llm("Say OK.", system="Reply with the single word OK.", max_tokens=max(2048, m.ELICIT_MAX_TOKENS), timeout=120)
        except FatalProviderError as e:
            sys.exit(f"PREFLIGHT FAILED (agent): {e}")
        except Exception as e:
            sys.exit(f"PREFLIGHT FAILED (scorer): {e}")
        print("preflight ok: agent and scorer both reached the model")

    done, t0 = 0, time.time()
    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        futs = [ex.submit(one, r) for r in todo]
        for f in as_completed(futs):
            try:
                f.result(); done += 1
            except FatalProviderError as e:
                ex.shutdown(wait=False, cancel_futures=True)
                sys.exit(f"STOPPED: {e}\nNothing from the failed loans was written. Fix the provider issue and rerun.")
            except Exception as e:
                print("loan failed (will be retried on the next run):", e)
            if done and (done <= 3 or done % 25 == 0):
                el = time.time() - t0
                print(f"{done}/{len(todo)} loans, {el/60:.1f} min, ~{el/done*(len(todo)-done)/60:.0f} min left", flush=True)
    print(f"scored {done} loans -> {a.out}; LLM call log -> {calls_out}")


if __name__ == "__main__":
    main()
