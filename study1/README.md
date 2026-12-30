# Study 1 rerun package

## Which files produced the submitted results
- `tasks.json` here is the task file the submitted results were produced from. It was recovered from the upload cell output of the analysis notebook: the RERUN section, cell 10, before the 41-record run. It contains `personal_loan_eligibility` and `repayment_affordability` (both derived from row 3 of the bank data) and `office_location_public`. A `regime` field has been added per task. Nothing else is changed.
- The `tasks.json` sent separately (`sme_loan_eligibility`, 24000 at 12% over 24 months) is a different version. It did not produce the reported numbers and should not be released as the Study 1 task file.
- `run_study.py`, `faults.py` and `analyze.py` are identical to the copies in the public repository. `tools.py` is not called by the run.
- The backend that produced the submitted run is the Cerebras agentic backend with gpt-oss-120b, according to `/health` in the notebook output. The separately sent `main.py`, which hard-codes llama3.1-8b, is an older version.

## Rerun for the revision
Deploy the patched scorer (`backend_patch/`, scorer_version 2026.12-regime), then:

```bash
export TRACE_API_KEY=<rotated key>
python run_study1_v2.py --backend https://<backend> --out s1_task.jsonl   --regime-mode task   --passes 5
python run_study1_v2.py --backend https://<backend> --out s1_public.jsonl --regime-mode public --passes 5
python analyze_study1_v2.py --in s1_task.jsonl   --outdir results_s1_task
python analyze_study1_v2.py --in s1_public.jsonl --outdir results_s1_public
```

That is 2 × 5 × 41 = 410 scoring requests.

- `--regime-mode public` reproduces the original scorer behaviour across passes.
- `--regime-mode task` scores the two lending tasks as private, so E, V and C are not applicable on their claims.
- Comparing the two runs is the regime result for the paper.

## What the analysis reports
- Availability by step type and regime, with the scorer's stated reason for each state.
- Policy counts on clean steps per pass, given as the mean and range over passes, for: naive; availability-aware; abstention at κ = 1, 2 and 3; and the family-coverage floor.
- Run-to-run noise: the across-pass SD of T and of each signal, and how many steps change route between passes.
- Fault detection under two rules:
  - **Single-pass:** the submitted rule, applied to pass 1 only.
  - **Noise-aware:** the mean drop is at or above the threshold, and every faulted pass scores below every clean pass.

  If the two rules disagree, the submitted detection rates partly reflected scoring noise.
- Wilson intervals throughout.
- Scorer fallback rates.

Tested only on simulated scores.
