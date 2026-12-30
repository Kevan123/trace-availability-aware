#!/usr/bin/env bash
# TRACE revision: run Study 1 rerun and Study 2 rebuild end to end.
# Resumable: rerun the same command after any interruption; finished work is skipped.
#
# Required environment variables (use NEW keys, never the ones exposed in the repo):
#   LLM_API_KEY   provider key (Cerebras or Ollama Cloud)
#   LLM_BASE_URL  https://api.cerebras.ai/v1   or   https://ollama.com/v1
#   LLM_MODEL     gpt-oss-120b (Cerebras)      or   gpt-oss:120b (Ollama)
# Optional:
#   WORKERS       loans scored in parallel (default 4; lower it if you hit rate limits)
#   OUT           output folder (default ./outputs; on Colab point it at Google Drive)
#   STAGE         all | study1 | study2 | analyze   (default all)
#   TIER          1 | 2 | 3   how much of Study 2 to run (default 3 = everything; see README_RUN_FIRST)
#   FULL          1 runs the main regimes on all 1,001 loans instead of the 300-loan sample
set -uo pipefail
cd "$(dirname "$0")"
MOCK="${MOCK:-0}"   # MOCK=1: dry run of Study 2 plumbing with no model calls (Study 1 skipped)
if [[ "$MOCK" == 1 ]]; then export LLM_API_KEY=mock LLM_BASE_URL=mock LLM_MODEL=mock; fi
: "${LLM_API_KEY:?set LLM_API_KEY}"; : "${LLM_BASE_URL:?set LLM_BASE_URL}"; : "${LLM_MODEL:?set LLM_MODEL}"
D="$PWD/data/step_level_loans.xlsx"
WORKERS="${WORKERS:-4}"; OUT="${OUT:-$PWD/outputs}"; STAGE="${STAGE:-all}"; TIER="${TIER:-3}"
mkdir -p "$OUT"
# The scorer reads OLLAMA_* names; it works with any OpenAI-compatible endpoint, including Cerebras.
export OLLAMA_API_KEY="$LLM_API_KEY" OLLAMA_BASE_URL="$LLM_BASE_URL" LLM_MODEL
export REASONING_SAFE="${REASONING_SAFE:-0}"   # 0 reproduces the September 2026 scorer; fallbacks are logged
SCORER="$PWD/scorer"
[[ "$MOCK" == 1 ]] || python -c "import nltk; [nltk.download(p, quiet=True) for p in ('punkt','punkt_tab')]"
log(){ echo "[$(date '+%H:%M:%S')] $*" | tee -a "$OUT/run_log.txt"; }
export AGENT_REASONING_EFFORT="${AGENT_REASONING_EFFORT-low}"
export SCORER_ELICIT_MAX_TOKENS="${SCORER_ELICIT_MAX_TOKENS:-2048}" SCORER_REASONING_EFFORT="${SCORER_REASONING_EFFORT-}"
log "start: model=$LLM_MODEL base=$LLM_BASE_URL workers=$WORKERS reasoning_safe=$REASONING_SAFE agent_effort=${AGENT_REASONING_EFFORT:-none} scorer_elicit_tokens=$SCORER_ELICIT_MAX_TOKENS scorer_effort=${SCORER_REASONING_EFFORT:-none}"

if [[ "$MOCK" != 1 && ( "$STAGE" == all || "$STAGE" == study1 ) ]]; then
  for MODE in task public; do
    F="$OUT/s1_${MODE}.jsonl"
    if [[ -f "$F" && $(wc -l < "$F") -ge 205 ]]; then log "study1 $MODE already complete"; continue; fi
    log "study1 regime-mode=$MODE (5 passes x 41 steps)"
    (cd study1 && python run_study1_v2.py --backend-path "$SCORER" --tasks tasks.json --out "$F" --passes 5 --regime-mode $MODE) || { log "STOPPED in Study 1"; exit 1; }
    (cd study1 && python analyze_study1_v2.py --in "$F" --outdir "$OUT/results_s1_${MODE}")
  done
  # Same tasks with the ORIGINAL Sep 2026 rating budget, to show how far fallbacks affected the submitted Study 1.
  F="$OUT/s1_task_original_settings.jsonl"
  if [[ ! -f "$F" || $(wc -l < "$F") -lt 205 ]]; then
    log "study1 check: original scorer settings (512 tokens, no reasoning effort)"
    (cd study1 && SCORER_ELICIT_MAX_TOKENS=512 SCORER_REASONING_EFFORT= python run_study1_v2.py --backend-path "$SCORER" --tasks tasks.json --out "$F" --passes 5 --regime-mode task)
    (cd study1 && python analyze_study1_v2.py --in "$F" --outdir "$OUT/results_s1_task_original_settings")
  fi
fi

if [[ "$STAGE" == all || "$STAGE" == study2 ]]; then
  S2="$OUT/s2.jsonl"
  if [[ "$MOCK" == 1 ]]; then SRC=(--mock --limit 15); else SRC=(--backend-path "$SCORER"); fi
  run2(){ (cd study2 && python run_study2.py --data "$D" "${SRC[@]}" --out "$S2" --workers "$WORKERS" "$@") 2>&1 | tee -a "$OUT/run_log.txt"
          local rc=${PIPESTATUS[0]}; if [[ $rc -ne 0 ]]; then log "STOPPED (exit $rc). Fix the cause shown above and rerun; finished work is kept."; exit $rc; fi; }
  # Design fixed on 17 Dec 2026 before any real run: main sample 300 loans, check subsample 50 loans,
  # both random with seed 20261217 (the 50 are drawn from the full file, not nested in the 300).
  # FULL=1 runs the main regimes on all 1,001 loans instead.
  if [[ "${FULL:-0}" == 1 ]]; then MAIN=(); else MAIN=(--subsample 300 --seed 20261217); fi
  CHK=(--subsample 50 --seed 20261218)
  # ---- Tier 1: required (300-loan design: about 60k model calls) ----
  if [[ "$TIER" -ge 1 ]]; then
    log "T1 study2 primary: private regime, main sample";            run2 --regime private "${MAIN[@]}"
    log "T1 study2: private_controlled regime, main sample";         run2 --regime private_controlled "${MAIN[@]}"
    for P in 2 3 4 5; do
      log "T1 study2 repeat pass $P: 50-loan check subsample";        run2 --regime private --pass-id $P "${CHK[@]}"
    done
    log "T1 study2: pass 1 on the check subsample (baseline for the repeats)"; run2 --regime private "${CHK[@]}"
  fi
  # ---- Tier 2: public-retrieval regime (needs Wikipedia and DuckDuckGo; about 8k calls) ----
  if [[ "$TIER" -ge 2 ]]; then
    log "T2 study2: public regime, check subsample";                 run2 --regime public "${CHK[@]}"
  fi
  # ---- Tier 3: sensitivity and ablation on the check subsample (about 12k calls) ----
  if [[ "$TIER" -ge 3 ]]; then
    log "T3 PTI cap 0.30";  run2 --regime private --pti-cap 0.30 "${CHK[@]}"
    log "T3 PTI cap 0.50";  run2 --regime private --pti-cap 0.50 "${CHK[@]}"
    log "T3 OOF risk-model tool ablation"; run2 --regime private --risk-tool "${CHK[@]}"
  fi
fi

if [[ "$STAGE" == all || "$STAGE" == analyze ]]; then
  log "analysis"
  (cd study2 && python analyze_study2.py --steps "$OUT/s2.jsonl" --data "$D" --outdir "$OUT/results_study2") 2>&1 | tee -a "$OUT/run_log.txt"
  python reanalysis/reviewer_analyses.py data/step_level_loans.xlsx > "$OUT/reviewer_reanalysis.txt" 2>/dev/null
  (cd "$OUT" && zip -qr ../TRACE_revision_outputs.zip . -x "*.keep") && log "bundle written: $(dirname "$OUT")/TRACE_revision_outputs.zip  (send this file back)"
fi
log "done"
