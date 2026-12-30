# Scorer patch 2026.12-regime

Applies to the Ollama backend (`main.py` from TRACE_Ollama_Integration). Scoring code is identical to the Cerebras agentic backend, so the same diff applies there except for the client section.

## What changes
- `/score_text` accepts `regime` (`public`, `private`, `private_controlled`) and `evidence` (list of sentences).
  - `public` or omitted: identical to the September 2026 scorer. Tested: same E, V, S, L, C, T on a mocked step.
  - `private`: no retrieval; E, V and C are `not_applicable` with reason `private_regime_no_access`.
  - `private_controlled`: claims are scored only against the supplied evidence sentences (the applicant record).
- Responses add `availability_reason`, `diagnostics` (counts of silent fallbacks: keywords, article selection, entailment, confidence, semantic L, semantic S), `scorer_version` and `reasoning_safe`.
- `/health` reports `scorer_version` and `reasoning_safe`. The harness refuses to run against an unpatched backend.
- `REASONING_SAFE=1` (env var) gives keyword extraction and article selection enough token budget for reasoning models. The default is 0, which reproduces the Study 1 scorer exactly. Pick one setting for Study 2, report it, and use the same setting for any Study 1 rerun.

## Not changed
- Signal formulas, weights, prompts, the backend's own T and routing. The harness recomputes T as 100 times the mean of computed signals.

## Deploy
Replace `backend/main.py`, redeploy on Render, and check `GET /health` shows `"scorer_version": "2026.12-regime"`. Use rotated keys only.
