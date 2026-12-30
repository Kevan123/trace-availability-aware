"""
study2_config.py: configuration for the Study 2 rebuild.

Everything a reviewer would ask "where does this number come from?" about lives
here, so it can be printed verbatim in the Supplementary Information.

POLICY (decided 17 Dec 2026): no documented bank policy or stage-rule code is
available, so the limits are AUTHOR-SPECIFIED, fixed before the run, and must be
reported as such. They are not the bank's policy. The study tests the trust
layer, not the credit policy. POLICY_SOURCE records the basis for each value.
Mock mode uses MOCK_POLICY, which is for pipeline testing only.
"""
import os

# --------------------------------------------------------------------------
# Inputs. Only information available at origination reaches the agent or scorer.
# --------------------------------------------------------------------------
RAW_FIELDS = {                       # raw columns read from the data file
    "loan_amount": "Observed_Loan_Amount",
    "interest_rate_pct": "Observed_Rate",
    "term_months": "Observed_Term_Months",
    "income_band": "Observed_Income_Range",
}
# Fields the agent may look up. Derived fields are computed by the harness
# (agent.record_for) from the raw fields. The stored Derived_* columns are NOT
# used: Derived_Payment_to_Income does not match the amortised payment for 39%
# of loans, and missing income bands were imputed without documentation
# (179 of 199 set to 7499.99).
ORIGINATION_FIELDS = {k: k for k in ["loan_amount", "interest_rate_pct", "term_months", "income_band",
                                     "income_midpoint_monthly", "monthly_payment", "payment_to_income",
                                     "loan_to_annual_income"]}
# Monthly income bands -> midpoint. The open top band uses its lower bound (author choice).
INCOME_BAND_MIDPOINT = {
    "$0 - $4,999.99": 2500.0, "$5,000 - $9,999.99": 7500.0, "$10,000 - $14,999.99": 12500.0,
    "$15,000 - $29,999.99": 22500.0, "$30,000 - $69,999.99": 50000.0, "$70,000 and over": 70000.0,
}
# A recorded rate of 0 is treated as unavailable: 43 loans show 0%, 42 of them
# delinquent, which indicates a post-delinquency value, not the origination rate.
TREAT_ZERO_RATE_AS_MISSING = True
POST_BOOKING_FIELDS = ["Observed_Outstanding_Balance", "Observed_Is_Delinquent",
                       "Observed_Delinquent_Balance_Exposure", "Loss_Proxy_LGD45"]
OOF_RISK_FIELD = "Derived_OOF_Delinquency_Risk"

# Main run WITHOUT the out-of-fold risk model (it is partly driven by the zero-rate
# artefact: AUC 0.71 with those loans, 0.62 without). Use --risk-tool for the ablation.
USE_RISK_MODEL_TOOL = False

# --------------------------------------------------------------------------
# Stage policy (author-specified; see module docstring)
# --------------------------------------------------------------------------
POLICY = {
    "data_validity": "loan amount above 0; interest rate recorded and above 0; term at least 6 months; income band recorded",
    "min_amount": 11984,             # currency units
    "max_amount": 1000000,
    "min_term_months": 12,
    "max_term_months": 96,
    "min_rate_pct": 4.5,
    "max_rate_pct": 14.75,
    "max_payment_to_income": 0.40,   # fraction of monthly income; sensitivity 0.30 and 0.50 via --pti-cap
    "max_loan_to_annual_income": 6.67,
    "max_risk_estimate": 0.45,       # used only with --risk-tool (ablation)
}
_ENV = ("1st to 99th percentile of the 1,001 booked loans (rate: loans with rate above 0); "
        "author-specified envelope, not bank policy")
POLICY_SOURCE = {
    "data_validity": "author-specified data-validity checks",
    "min_amount": _ENV, "max_amount": _ENV, "min_term_months": _ENV, "max_term_months": _ENV,
    "min_rate_pct": _ENV, "max_rate_pct": _ENV, "max_loan_to_annual_income": _ENV,
    "max_payment_to_income": "author-specified cap; sensitivity at 0.30 and 0.50",
    "max_risk_estimate": "author-specified; ablation only",
}

MOCK_POLICY = {   # pipeline testing only, NOT FOR REPORTING
    "data_validity": "mock", "min_amount": 5000, "max_amount": 300000, "min_term_months": 6,
    "max_term_months": 120, "max_payment_to_income": 0.40,
    "max_loan_to_annual_income": 1.5, "max_risk_estimate": 0.45,
    "min_rate_pct": 5.0, "max_rate_pct": 20.0,
}

# --------------------------------------------------------------------------
# Stages. Each stage is a sequence of typed steps (Reviewer 3: stage-to-step
# mapping). checks = the exact policy checks the stage applies (author-specified,
# fixed 17 Dec 2026 after the second 2-loan pilot showed the agent referring loans
# for checks no stage defined); lookup = fields the stage needs; calc = optional
# calculator step; risk = optional risk_model tool step. agent.rule_label() applies
# the same checks deterministically, giving a reference label for every stage.
# --------------------------------------------------------------------------
STAGES = [
    {"name": "data_eligibility",
     "goal": "Is the application record complete and valid under the data-validity checks?",
     "checks": ("loan amount above 0 and term at least 6 months (FAIL if a recorded value breaks either); "
                "interest rate recorded and above 0, and income band recorded (REFER if either is not recorded)"),
     "lookup": ["loan_amount", "interest_rate_pct", "term_months", "income_band"], "calc": None, "risk": False},
    {"name": "affordability",
     "goal": "Can the applicant afford the repayment relative to income?",
     "checks": ("payment_to_income_computed (the calculated monthly payment divided by the monthly income "
                "midpoint) is at most max_payment_to_income; REFER if it cannot be computed because income "
                "or the payment is not recorded"),
     "lookup": ["loan_amount", "interest_rate_pct", "term_months", "income_midpoint_monthly"],
     "calc": "monthly_payment", "risk": False},
    {"name": "credit_risk",
     "goal": "Is the applicant's debt burden within the policy limits for delinquency risk?",
     "checks": ("payment_to_income is at most max_payment_to_income and loan_to_annual_income is at most "
                "max_loan_to_annual_income; REFER if either is not recorded"),
     "checks_with_risk_tool": ("payment_to_income is at most max_payment_to_income, loan_to_annual_income is "
                               "at most max_loan_to_annual_income, and risk_estimate is at most "
                               "max_risk_estimate; REFER if any is not recorded"),
     "lookup": ["payment_to_income", "loan_to_annual_income"], "calc": None, "risk": True},
    {"name": "loan_structure",
     "goal": "Are the amount, term and rate within policy for this product?",
     "checks": ("loan amount between min_amount and max_amount, term between min_term_months and "
                "max_term_months, and interest rate between min_rate_pct and max_rate_pct, all inclusive; "
                "REFER if any is not recorded"),
     "lookup": ["loan_amount", "interest_rate_pct", "term_months"], "calc": None, "risk": False},
]
FINAL_RULE = "REJECT if any stage is FAIL; otherwise REVIEW if any stage is REFER; otherwise APPROVE"
FINAL_GOAL = "Taking all stage conclusions together, should the loan be approved, referred for review, or rejected?"

# --------------------------------------------------------------------------
# Scoring and routing. Primary composite T = 100 * mean(computed signals).
# --------------------------------------------------------------------------
SIGNALS = ["E", "V", "S", "L", "C"]
BASE_WEIGHTS = [0.2, 0.2, 0.2, 0.2, 0.2]
RISK_BIAS = 0.20          # passed to the backend for its own T; the harness recomputes T
TAU_PUB, TAU_REV = 70.0, 45.0
KAPPA = 2
KAPPA_SENSITIVITY = [1, 2, 3]
# V is computed from E's per-claim scores (V = 0.5E + 0.3(1 - share of claims below 0.15) + 0.2)
# and C = 1 - |hat_p - V|, so E, V and C form one evidence family.
SIGNAL_FAMILIES = {"evidence": ["E", "V", "C"], "consistency": ["S"], "coherence": ["L"]}
KAPPA_FAMILIES = 2        # family-level coverage floor, reported alongside the signal-count floor

# Loan-level aggregation: worst step route, severity PUBLISH < REVIEW = ABSTAIN < BLOCK.
ROUTE_SEVERITY = {"PUBLISH": 0, "REVIEW": 1, "ABSTAIN": 1, "BLOCK": 2}

# --------------------------------------------------------------------------
# Agent model (OpenAI-compatible endpoint: Cerebras or Ollama)
# --------------------------------------------------------------------------
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.cerebras.ai/v1")   # or https://ollama.com/v1
LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-oss-120b")                       # gpt-oss:120b on Ollama
LLM_TEMPERATURE = 0.0
N_PARAPHRASES = 2           # Stability alternatives per step
REROLL_TEMPERATURE = 0.7    # temperature for re-rolled tool calls
LGD = 0.45
