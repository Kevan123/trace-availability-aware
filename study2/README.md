# Study 2 rebuild: availability-aware scoring of a five-stage underwriting agent

This replaces the submitted Study 2, which compared rule-based stage scores with expert labels and never applied the E, V, S, L, C signals, availability states or abstention. Here every loan is processed by an LLM underwriting agent whose stages are sequences of typed steps, and every step is scored by the TRACE backend.

## Before the first live run

1. **Rotate keys.** Treat the keys exposed in the public notebook as compromised.
2. **Policy.** `study2_config.py` holds author-specified limits, fixed on 17 Dec 2026 and reported as author-specified, not bank policy:
   - Data-validity checks.
   - An amount, term and rate envelope at the 1st to 99th percentile of the booked loans.
   - PTI ≤ 0.40, with 0.30 and 0.50 as sensitivity runs.
   - Loan-to-annual-income ≤ 6.67.
   Each value's basis is recorded in `POLICY_SOURCE`. Do not change these after seeing results.
3. **Derived fields are recomputed.** The stored `Derived_*` columns are not used: income comes from the band midpoint, payment from amortisation, PTI and loan-to-income from those two. A recorded rate of 0 (43 loans) is treated as missing, so every value that depends on it is missing too.
4. **No risk model in the main run.** The out-of-fold risk model is partly driven by the zero-rate artefact (AUC 0.71 with those loans, 0.62 without). It is available only through `--risk-tool`, as an ablation.
5. **Deploy the patched scorer** (`backend_patch/`, scorer_version 2026.12-regime). The harness checks `/health`. Regimes, set with `--regime`:
   - `private` (default): E, V and C are not applicable.
   - `private_controlled`: the derived record is supplied as evidence.
   - `public`: the September 2026 behaviour.
6. **Check the backend's `/score_text`** returns `availability` and `availability_reason`.

## Runs

```bash
pip install pandas openpyxl requests scipy scikit-learn
export LLM_API_KEY=...  LLM_BASE_URL=https://ollama.com/v1  LLM_MODEL=gpt-oss:120b  TRACE_API_KEY=...
B=https://<backend>; D=step_level_loans.xlsx
# primary: all loans, three regimes
for R in private private_controlled public; do python run_study2.py --data $D --backend $B --out s2.jsonl --regime $R; done
# sensitivity and checks (private regime)
python run_study2.py --data $D --backend $B --out s2.jsonl --pti-cap 0.30
python run_study2.py --data $D --backend $B --out s2.jsonl --pti-cap 0.50
python run_study2.py --data $D --backend $B --out s2.jsonl --risk-tool          # ablation with OOF model
# run-to-run variability: passes 2..5 on a fixed random subsample of 200 loans (record the seed)
python analyze_study2.py --steps s2.jsonl --data $D --outdir results_study2
```

The analysis reports every outcome table twice: once for all loans, and once excluding the zero-rate loans.

The run is resumable: loans already written for the same pass and risk-tool setting are skipped.

**Budget.** Per loan per pass there are about 42 agent calls (generation, tool calls with two re-rolls each, and paraphrases) and 22 scoring calls, and each scoring call makes several model calls inside the backend. A full pass over 1,001 loans in one regime is therefore about 42,000 agent calls plus 22,000 scoring requests. The public regime also triggers retrieval and roughly 5 to 10 model calls inside each scoring request. A reasonable plan is to run pass 1 on all loans in both risk-tool settings, then passes 2 to 5 on a fixed random subsample of 200 loans. Generate that subsample with a recorded seed, and filter the input file to it.

**Pipeline test without network:** `python run_study2.py --data step_level_loans.xlsx --mock --limit 20 --out mock.jsonl`. Mock output is flagged and must never be reported.

## What the analysis produces

| File | Content | Reviewer point |
|---|---|---|
| T1_availability.csv | Availability by stage, step type and signal, with Wilson intervals | R1 Q1, R2.1, R3.1 |
| T2_policy_steps.csv, T2b_kappa_sensitivity.csv | Naive, availability-aware, and abstention policies at step level; sensitivity to kappa | Study 1 replication on real data |
| loan_level.csv | Loan trust route (worst step route), agent decision, governed outcome | R3 aggregation |
| T3_outcomes_by_route.csv | Delinquency by route and decision, Wilson intervals | R1 Q6 |
| summary.txt | Matched-approval comparison with the OOF-risk baseline, AUCs, cost, variability | R1 Q5, R3 cost |
| T5_variability.csv | Run-to-run SD of T and route-flip rate | R1 Q9 |
| T7_exploratory_expert_agreement.csv | Agent stage labels against recorded expert pass flags (kappa, PABAK, exact McNemar) | Secondary only, pending label documentation |

## Fixed definitions (to be stated in the paper)

- Primary composite: T = 100 × mean of computed signals. Eq. 4 with risk bias is also reported for comparability, but its offset barely changes T (diagnostic Section 4.1).
- Routing: PUBLISH if T ≥ 70, REVIEW if 45 ≤ T < 70, BLOCK if T < 45. With abstention, ABSTAIN if fewer than kappa = 2 signals are computed.
- Loan trust route: the worst step route over all steps, with severity PUBLISH < REVIEW = ABSTAIN < BLOCK. The synthesis-only variant is also saved.
- Governed outcome: the agent's final decision if the loan trust route is PUBLISH, otherwise human review.
- Outcome analyses cover booked loans only (selective labels).

## Second model

Set `LLM_MODEL` in `study2_config.py` (for example `zai-glm-4.7`) and use separate `--out` files to report robustness to the agent model. Changing the scorer model is a backend setting.
