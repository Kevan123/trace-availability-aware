"""
run_study1_v2.py: Study 1 rerun for the revision.

Differences from run_study.py (which produced the submitted results):
  * repeated scoring passes (--passes, default 5) so that signal movement can be
    compared with run-to-run noise;
  * the task-level "regime" field in tasks.json is sent to the patched scorer
    (scorer_version 2026.12-regime). Run once with --regime-mode task (private
    tasks scored as private) and once with --regime-mode public (the original
    behaviour), to show the effect of the regime input;
  * scorer diagnostics, availability reasons and scorer version are kept.

  export TRACE_API_KEY=...
  python run_study1_v2.py --backend https://<backend> --out s1_task.jsonl --regime-mode task
  python run_study1_v2.py --backend https://<backend> --out s1_public.jsonl --regime-mode public
"""
import argparse, json, os, sys, time, importlib.util
import requests
from run_study import build_records, load_tasks

KEEP = ["E", "V", "S", "L", "C", "T", "routing", "availability", "availability_reason",
        "diagnostics", "scorer_version", "reasoning_safe", "elicit_max_tokens", "scorer_reasoning_effort", "verdict", "hat_p", "n_claims", "contested"]


def score(url, key, rec, regime, timeout=240, retries=4):
    payload = {"text": rec["text"], "query_anchor": rec["query_anchor"], "step_type": rec["step_type"],
               "alts": rec["alts"], "weights": [0.2] * 5, "risk": 0.2, "regime": regime}
    for a in range(retries):
        try:
            r = requests.post(url, headers={"X-API-Key": key}, json=payload, timeout=timeout)
            r.raise_for_status(); return r.json()
        except Exception as e:
            if a == retries - 1:
                return {"error": str(e)}
            time.sleep(5 * (a + 1))


def load_backend(path):
    spec = importlib.util.spec_from_file_location("trace_scorer", os.path.join(path, "main.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    if getattr(m, "SCORER_VERSION", None) != "2026.12-regime":
        sys.exit("backend at --backend-path is not the patched scorer (2026.12-regime)")
    return m


def score_local(m, rec, regime):
    for a in range(4):
        try:
            out = m.score_components(rec["text"], query_anchor=rec["query_anchor"], step_type=rec["step_type"],
                                     alts=rec["alts"], weights=[0.2] * 5, risk=0.2, regime=regime)
            if getattr(m, "_FATAL_ERROR", None):
                sys.exit("STOPPED: provider refused the request: " + m._FATAL_ERROR +
                         "\nThe output file is incomplete; fix the provider issue and rerun.")
            return out
        except SystemExit:
            raise
        except Exception as e:
            if a == 3:
                return {"error": str(e)}
            time.sleep(10 * (a + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="tasks.json")
    ap.add_argument("--backend", default=None, help="HTTP backend URL")
    ap.add_argument("--backend-path", default=None, help="run the patched scorer in-process from this folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument("--regime-mode", choices=["task", "public"], default="task")
    a = ap.parse_args()
    if a.backend_path:
        m = load_backend(a.backend_path)
        h = {"mode": "in-process", "scorer_version": m.SCORER_VERSION, "model": m.LLM_MODEL,
             "reasoning_safe": m.REASONING_SAFE}
        try:
            m.call_llm("Say OK.", system="Reply with the single word OK.", max_tokens=max(2048, m.ELICIT_MAX_TOKENS), timeout=120)
        except Exception as e:
            sys.exit(f"PREFLIGHT FAILED (scorer): {e}")
        print("preflight ok: scorer reached the model")
        do = lambda rec, rg: score_local(m, rec, rg)
    else:
        key = os.environ.get("TRACE_API_KEY") or sys.exit("set TRACE_API_KEY or use --backend-path")
        h = requests.get(a.backend.rstrip("/") + "/health", timeout=60).json()
        if h.get("scorer_version") != "2026.12-regime":
            sys.exit(f"backend is not the patched scorer: {h}")
        url = a.backend.rstrip("/") + "/score_text"
        do = lambda rec, rg: score(url, key, rec, rg)
    tasks = load_tasks(a.tasks)
    regime_of = {t["task_id"]: (t.get("regime", "public") if a.regime_mode == "task" else "public") for t in tasks}
    n = 0
    with open(a.out, "w") as f:
        for p in range(1, a.passes + 1):
            for rec in build_records(tasks, h.get("model", "unknown")):
                rg = regime_of[rec["task_id"]]
                res = do(rec, rg)
                rec.update({k: res.get(k) for k in KEEP})
                rec.update({"pass_id": p, "regime": rg, "regime_mode": a.regime_mode, "error": res.get("error")})
                f.write(json.dumps(rec) + "\n"); f.flush(); n += 1
    print(f"wrote {n} records ({a.passes} passes) to {a.out}; backend {h}")


if __name__ == "__main__":
    main()
