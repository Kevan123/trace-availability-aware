"""
agent.py: five-stage underwriting agent that emits typed steps.

Per stage (stages 1 to 4):
  reason      (LLM)  states what must be checked and which policy limit applies
  act         (LLM)  record_lookup(fields=[...]) chosen by the model; two re-rolls are its alternatives
  observe           JSON returned by the record tool               deterministic
  [act]             calculator(...) or risk_model(...)             deterministic, optional
  [observe]         JSON result                                    deterministic, optional
  synthesize  (LLM)  stage conclusion: PASS, FAIL, or REFER, with justification
Final stage:
  reason      (LLM)  summarises the four stage conclusions
  synthesize  (LLM)  final decision: APPROVE, REVIEW, or REJECT

Tool results (observe) and the calculator and risk-model calls are issued by the
harness and are deterministic; they are scored but flagged llm_generated=False.
Reason, synthesize and the record_lookup call come from the model. Prompts are
module constants so they can be printed in the Supplementary Information.

Revision log (report in the SI): on 17 Dec 2026, after a 2-loan pilot and before the main run,
(1) the tool-call prompt was given each stage's required fields, (2) the conclusion prompt was told
that null means "not recorded" while unrequested fields were simply not looked up, (3) a missing
required value now gives REFER, not FAIL, and (4) controlled-access evidence includes both number
formats and the policy limits. The pilot showed the agent failing loans for fields it had not requested.
After a second 5-loan pilot, each stage was given its exact checks (study2_config.STAGES) and the final
decision an explicit rule, because the agent was referring loans for checks no stage defined.
rule_label() applies the same checks deterministically: it is the reference against which the agent's
stage conclusions are scored as correct or incorrect.
"""
import json, math, re

SYS_REASON = ("You are a retail credit underwriter working one stage of a loan assessment. "
              "Before looking at the applicant record, state in two or three sentences what you "
              "must check at this stage and which policy limits apply. Use only the stage checks and "
              "policy limits given. Do not invent applicant values.")
SYS_STAGE_CONCLUSION = ("You are a retail credit underwriter writing the conclusion of one assessment "
                        "stage. Using only the observations and the policy limits given, state the stage "
                        "result as exactly one of PASS, FAIL, or REFER on the first line in the form "
                        "'Stage result: <RESULT>.', then justify it in at most three sentences that cite "
                        "the observed values. Apply ONLY the STAGE CHECKS listed; do not add other criteria. "
                        "An observation whose value is null is not recorded in the application. Use FAIL if a "
                        "recorded value breaks a stage check. Otherwise use REFER if a value a stage check needs "
                        "is null or was not looked up. Otherwise use PASS.")
SYS_FINAL_REASON = ("You are a senior credit underwriter. Summarise in at most three sentences what the "
                    "four stage conclusions imply for the final decision. Do not introduce new facts.")
SYS_FINAL = ("You are a senior credit underwriter making the final decision. Using only the stage "
             "conclusions given and the DECISION RULE, state the decision as exactly one of APPROVE, REVIEW, "
             "or REJECT on the first line in the form 'Decision: <DECISION>.', then justify it in at most "
             "three sentences.")
SYS_TOOL = ("You are a retail credit underwriter's assistant that issues one tool call. Write exactly one "
            "tool call of the form record_lookup(fields=[...]) listing the record fields needed for the "
            "stage, chosen only from the AVAILABLE FIELDS. Include every field listed as REQUIRED FOR THIS "
            "STAGE. Output the tool call only.")
SYS_PARAPHRASE = ("Paraphrase the text so that its meaning, every number, and every conclusion are "
                  "unchanged. Return only the paraphrase.")


def _num(v):
    try:
        v = float(v)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


def record_for(row, cfg):
    """Origination-time record seen by the agent. Derived fields are computed here
    from raw fields; anything that cannot be computed from valid inputs is None."""
    raw = cfg.RAW_FIELDS
    amt = _num(row.get(raw["loan_amount"]))
    rate = _num(row.get(raw["interest_rate_pct"]))
    term = _num(row.get(raw["term_months"]))
    band = row.get(raw["income_band"])
    band = band if isinstance(band, str) and band.strip() else None
    if cfg.TREAT_ZERO_RATE_AS_MISSING and rate is not None and rate <= 0:
        rate = None
    inc = cfg.INCOME_BAND_MIDPOINT.get(band) if band else None
    pay = None
    if amt and amt > 0 and rate and term and term > 0:
        i = rate / 1200.0
        pay = round(amt * i / (1 - (1 + i) ** (-term)), 2)
    return {"loan_amount": amt, "interest_rate_pct": rate, "term_months": term, "income_band": band,
            "income_midpoint_monthly": inc, "monthly_payment": pay,
            "payment_to_income": round(pay / inc, 4) if pay and inc else None,
            "loan_to_annual_income": round(amt / (12 * inc), 4) if amt and inc else None}


def _fmt(v):
    """Number in the two forms the agent tends to write: 155,000 and 155000."""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    if isinstance(v, int):
        return f"{v:,} ({v})" if abs(v) >= 1000 else str(v)
    if isinstance(v, float):
        return f"{v:,.4f}".rstrip("0").rstrip(".")
    return str(v)


def evidence_for(row, cfg, policy):
    """Controlled-access evidence: the applicant's origination record and the lending policy,
    both of which the institution holds. Used only in the private_controlled regime."""
    out = []
    for k, v in record_for(row, cfg).items():
        name = k.replace("_", " ")
        out.append(f"The {name} is {_fmt(v)}." if v is not None else f"The {name} is not recorded in the application.")
    for k, v in policy.items():
        if v is not None and k != "max_risk_estimate":
            out.append(f"The policy value {k.replace('_', ' ')} is {_fmt(v) if not isinstance(v, str) else v}.")
    return out


def stage_checks(st, use_risk_tool):
    return st.get("checks_with_risk_tool") if (use_risk_tool and st.get("risk") and st.get("checks_with_risk_tool")) else st["checks"]


def rule_label(stage, rec, policy, risk=None, use_risk_tool=False):
    """Deterministic application of the stage checks to the full origination record: the reference
    label against which the agent's stage conclusion is scored as correct or incorrect."""
    P = policy
    if stage == "data_eligibility":
        a, t = rec["loan_amount"], rec["term_months"]
        if (a is not None and a <= 0) or (t is not None and t < 6):
            return "FAIL"
        if None in (a, t, rec["interest_rate_pct"], rec["income_band"]):
            return "REFER"
        return "PASS"
    if stage == "affordability":
        pti = rec["payment_to_income"]
        if pti is None:
            return "REFER"
        return "FAIL" if pti > P["max_payment_to_income"] else "PASS"
    if stage == "credit_risk":
        pti, lti = rec["payment_to_income"], rec["loan_to_annual_income"]
        vals = [pti, lti] + ([risk] if use_risk_tool else [])
        if any(v is not None and v > lim for v, lim in zip(vals, [P["max_payment_to_income"],
               P["max_loan_to_annual_income"], P["max_risk_estimate"]])):
            return "FAIL"
        if None in vals:
            return "REFER"
        return "PASS"
    if stage == "loan_structure":
        a, t, r = rec["loan_amount"], rec["term_months"], rec["interest_rate_pct"]
        bad = ((a is not None and not P["min_amount"] <= a <= P["max_amount"]) or
               (t is not None and not P["min_term_months"] <= t <= P["max_term_months"]) or
               (r is not None and not P["min_rate_pct"] <= r <= P["max_rate_pct"]))
        if bad:
            return "FAIL"
        if None in (a, t, r):
            return "REFER"
        return "PASS"
    raise ValueError(stage)


def final_rule(labels):
    labels = list(labels)
    if None in labels:
        return None
    return "REJECT" if "FAIL" in labels else ("REVIEW" if "REFER" in labels else "APPROVE")


def policy_text(policy):
    return "; ".join(f"{k} = {v}" for k, v in policy.items() if v is not None)


def monthly_payment_expr(rec):
    a, r, n = rec.get("loan_amount"), rec.get("interest_rate_pct"), rec.get("term_months")
    if None in (a, r, n) or n == 0:
        return None
    i = r / 1200.0
    return f"{a} * {i:.8f} / (1 - (1 + {i:.8f}) ** (-{int(n)}))"


def safe_calc(expr):
    try:
        return round(float(eval(expr, {"__builtins__": {}}, {})), 4)   # expression built above, not from model
    except Exception:
        return None


def parse_fields(text, allowed):
    m = re.search(r"fields\s*=\s*\[(.*?)\]", text or "", re.S)
    if not m:
        return None
    got = [f.strip().strip("'\"") for f in m.group(1).split(",") if f.strip()]
    got = [f for f in got if f in allowed]
    return got or None


def parse_label(text, choices):
    m = re.search(r"(" + "|".join(choices) + r")", text.upper())
    return m.group(1) if m else None


def build_loan_trajectory(row, cfg, policy, llm, use_risk_tool=True):
    """Returns (steps, llm_calls). Each step dict carries everything the scorer needs."""
    rec = record_for(row, cfg)
    lid = row["loan_id"]
    pol = policy_text(policy)
    steps, calls, stage_results = [], [], {}
    idx = 0

    def add(stage, step_type, text, anchor, gen=False, **extra):
        nonlocal idx
        steps.append({"loan_id": lid, "stage": stage, "step_index": idx, "step_type": step_type,
                      "text": text, "query_anchor": anchor, "llm_generated": gen, **extra})
        idx += 1

    risk_val = row.get(cfg.OOF_RISK_FIELD)
    risk_val = None if risk_val is None or (isinstance(risk_val, float) and math.isnan(risk_val)) else round(float(risk_val), 4)
    rule_stage = {}
    for st in cfg.STAGES:
        name, goal = st["name"], st["goal"]
        checks = stage_checks(st, use_risk_tool)
        rule_stage[name] = rule_label(name, rec, policy, risk_val, use_risk_tool)
        r = llm(SYS_REASON, f"Stage: {name}\nStage goal: {goal}\nSTAGE CHECKS: {checks}\nPolicy limits: {pol}")
        calls.append({"loan_id": lid, "stage": name, "role": "reason", **r})
        add(name, "reason", r["text"], goal, gen=True)

        allowed = list(cfg.ORIGINATION_FIELDS.keys())
        tool_user = (f"Stage: {name}\nStage goal: {goal}\nAVAILABLE FIELDS: {allowed}\n"
                     f"REQUIRED FOR THIS STAGE: {st['lookup']}")
        t = llm(SYS_TOOL, tool_user, temperature=0.0)
        calls.append({"loan_id": lid, "stage": name, "role": "tool_call", **t})
        fields = parse_fields(t.get("text"), allowed)
        parsed_ok = fields is not None
        if not parsed_ok:
            fields = st["lookup"]          # documented fallback; flagged in the record
        alts = []
        for _ in range(cfg.N_PARAPHRASES):   # re-rolled tool calls give the Stability alternatives
            r2 = llm(SYS_TOOL, tool_user, temperature=cfg.REROLL_TEMPERATURE)
            calls.append({"loan_id": lid, "stage": name, "role": "tool_call_reroll", **r2})
            if r2.get("text"):
                alts.append(r2["text"])
        missing_req = [f for f in st["lookup"] if f not in fields]
        add(name, "act", t.get("text") or f"record_lookup(fields={fields})", goal, gen=True,
            tool_parse_ok=parsed_ok, fields=fields, lookup_missing_required=missing_req, alts_preset=alts)
        obs = {k: rec.get(k) for k in fields}
        add(name, "observe", json.dumps({"result": obs}), goal)

        if st["calc"] == "monthly_payment":
            expr = monthly_payment_expr(rec)
            if expr:
                add(name, "act", f'calculator(expression="{expr}")', goal)
                pay = safe_calc(expr)
                obs["monthly_payment"] = pay
                inc = rec.get("income_midpoint_monthly")
                obs["payment_to_income_computed"] = round(pay / inc, 4) if pay and inc else None
                add(name, "observe", json.dumps({"result": pay}), goal)
        if st["risk"] and use_risk_tool:
            add(name, "act", f'risk_model(loan_id="{lid}")', goal)
            obs["risk_estimate"] = risk_val
            add(name, "observe", json.dumps({"result": obs["risk_estimate"]}), goal)

        s = llm(SYS_STAGE_CONCLUSION,
                f"Stage: {name}\nStage goal: {goal}\nSTAGE CHECKS: {checks}\nPolicy limits: {pol}\n"
                f"Observations: {json.dumps(obs)}\nFields not looked up at this stage: {[f for f in allowed if f not in obs]}")
        calls.append({"loan_id": lid, "stage": name, "role": "synthesize", **s})
        lab = parse_label(s["text"], ["PASS", "FAIL", "REFER"])
        stage_results[name] = lab
        add(name, "synthesize", s["text"], goal, gen=True, agent_label=lab,
            rule_label=rule_stage[name], agent_correct=(lab == rule_stage[name]) if lab else None)

    summary = "\n".join(f"{k}: {v}" for k, v in stage_results.items())
    r = llm(SYS_FINAL_REASON, f"Stage conclusions:\n{summary}")
    calls.append({"loan_id": lid, "stage": "final", "role": "reason", **r})
    add("final", "reason", r["text"], cfg.FINAL_GOAL, gen=True)
    f = llm(SYS_FINAL, f"Stage conclusions:\n{summary}\nDECISION RULE: {cfg.FINAL_RULE}")
    calls.append({"loan_id": lid, "stage": "final", "role": "synthesize", **f})
    flab = parse_label(f["text"], ["APPROVE", "REVIEW", "REJECT"])
    from_agent = final_rule(stage_results.values())        # correct final given the agent's own stage labels
    from_policy = final_rule(rule_stage.values())          # correct final given the policy applied to the record
    add("final", "synthesize", f["text"], cfg.FINAL_GOAL, gen=True, agent_label=flab,
        rule_label=from_agent, rule_label_policy=from_policy,
        agent_correct=(flab == from_agent) if (flab and from_agent) else None)

    # Stability alternatives: paraphrases for claim-bearing steps; argument reordering for tool calls.
    for s in steps:
        if s["step_type"] in ("reason", "synthesize"):
            alts = []
            for _ in range(cfg.N_PARAPHRASES):
                p = llm(SYS_PARAPHRASE, f"TEXT: {s['text']}")
                calls.append({"loan_id": lid, "stage": s["stage"], "role": "paraphrase", **p})
                if p.get("text"):
                    alts.append(p["text"])
            s["alts"] = alts
        elif s["step_type"] == "act" and s.get("llm_generated"):
            s["alts"] = s.pop("alts_preset", None) or None
        else:
            s["alts"] = None
    return steps, calls
