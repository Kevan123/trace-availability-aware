# Availability-aware trust scoring for multi-step AI decisions

Code, prompts, configuration and de-identified outputs for:

> Rajaram, K., Manohar, K., Hosein, P. and Addison, L. *Availability-Aware Trust Scoring for Multi-Step AI Decisions: A Mechanism Study and an Application to Loan Underwriting.* (Manuscript under review.)

## Contents

| Path | What it is |
|---|---|
| `scorer/main.py` | Trust scoring service, version `2026.12-regime`: five signals (E, V, S, L, C), per-signal availability states with reason codes, evidence regimes (public, private, private_controlled), fallback logging. |
| `scorer/scorer_regime_patch.diff`, `scorer/README_PATCH.md` | Changes relative to the September 2026 TRACE scorer. |
| `study1/` | Study 1: authored tasks (`tasks.json`), fault injection, five-pass runner (`run_study1_v2.py`) and analysis (`analyze_study1_v2.py`). `run_study.py` and `analyze.py` are the original single-pass versions. |
| `study2/` | Study 2: underwriting agent (`agent.py`, `llm.py`), runner (`run_study2.py`), policy limits and stage checks (`study2_config.py`), analysis (`analyze_study2.py`). |
| `analysis/analyze_study2_revision.py` | Produces the Study 2 numbers reported in the revised manuscript (main and check samples, regimes, faults, stability, outcomes, cost). |
| `reanalysis/` | Re-analysis of the earlier version of Study 2 requested by reviewers (aggregate output only). |
| `outputs/study1/` | Scored Study 1 steps for three configurations (regime by task; public retrieval for every step; original 512-token budget), five passes each, with summary tables. |
| `outputs/study2/study2_step_scores.csv` | One row per scored Study 2 step (17,734 rows): loan ID, regime, pass, stage, step type, the five signal values, composite T, availability state and reason for each signal, number of claims, agent label, reference label, whether the agent was correct, injected fault type, and a fallback flag. Step texts, alternatives and all loan values are removed. |
| `run_all.sh`, `run_all_colab.ipynb` | End-to-end run script and a Colab template (no outputs, no keys). |
| `data/` | Empty; see `data/README.md`. |

## Running

1. `pip install -r requirements.txt`
2. Set an OpenAI-compatible endpoint and key as environment variables (`LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`). The study used `gpt-oss:120b` on Ollama Cloud. Never commit keys.
3. Study 1: `STAGE=study1 bash run_all.sh`
4. Study 2 requires `data/step_level_loans.xlsx` (not distributed): `STAGE=study2 TIER=2 bash run_all.sh`
5. Revised Study 2 analysis: `python analysis/analyze_study2_revision.py <folder with s2.jsonl and s2_llm_calls.jsonl> data/step_level_loans.xlsx`

## Key settings

- Composite: T = 100 × mean of computed signals. Routing: ABSTAIN if fewer than 2 signals computed; otherwise PUBLISH if T ≥ 70, REVIEW if 45 ≤ T < 70, BLOCK if T < 45.
- Scorer: temperature 0.2, rating budget 2,048 tokens. Agent: temperature 0, low reasoning effort.
- Study 2 samples: main 300 loans (`random_state=20261217`), check 50 loans (`random_state=20261218`). Faults: 20% of loans, selected by hash of the loan ID.
- Policy limits are author-specified and are not the bank's policy (`study2/study2_config.py`).

## Notes

- Model outputs vary between runs; the manuscript reports five-pass variability.
- The scored outputs reflect the scorer and model versions listed in each record.
- Licence: see the Zenodo record.
