"""
llm.py: minimal OpenAI-compatible chat client (Cerebras by default) and a mock.
Every call records prompt and completion tokens and latency, which feed the
cost table requested by Reviewer 3.
"""
import os, time, json, hashlib, requests

FATAL_STATUS = {400, 401, 402, 403, 404}   # bad request, auth, billing, permission, unknown model


class FatalProviderError(RuntimeError):
    """Raised when the provider refuses the request for a reason retrying cannot fix.
    The run must stop: writing steps built from failed calls would corrupt the dataset."""


class ChatLLM:
    def __init__(self, base_url, model, api_key=None, temperature=0.0, timeout=120, retries=4):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.temperature = model, temperature
        self.key = (api_key or os.environ.get("LLM_API_KEY") or os.environ.get("OLLAMA_API_KEY")
                    or os.environ.get("CEREBRAS_API_KEY", ""))
        self.timeout, self.retries = timeout, retries
        if not self.key:
            raise SystemExit("Set LLM_API_KEY (or OLLAMA_API_KEY / CEREBRAS_API_KEY)")

    def __call__(self, system, user, max_tokens=None, temperature=None):
        """gpt-oss is a reasoning model: its hidden reasoning counts against max_tokens, and if the
        budget runs out the visible answer comes back empty or null. We therefore (1) use a large
        budget, (2) ask for low reasoning effort where the provider supports it, and (3) retry an
        empty answer once with double the budget. Every call records finish_reason and token use."""
        budget = max_tokens or int(os.environ.get("AGENT_MAX_TOKENS", "4096"))
        effort = os.environ.get("AGENT_REASONING_EFFORT", "low")   # set to "" to omit the parameter
        hdr = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}
        last_err, empty_retries = None, 0
        for a in range(self.retries):
            payload = {"model": self.model,
                       "temperature": self.temperature if temperature is None else temperature,
                       "max_tokens": budget,
                       "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
            if effort:
                payload["reasoning_effort"] = effort
            t0 = time.time()
            try:
                r = requests.post(self.url, headers=hdr, json=payload, timeout=self.timeout)
                if r.status_code == 400 and effort and "reasoning" in r.text.lower():
                    effort = ""          # provider does not accept reasoning_effort; retry without it
                    continue
                if r.status_code in FATAL_STATUS:
                    raise FatalProviderError(f"provider refused the request: HTTP {r.status_code}: {r.text[:300]}")
                r.raise_for_status()
                j = r.json()
                ch = j["choices"][0]; msg = ch.get("message") or {}
                text = (msg.get("content") or "").strip()
                u = j.get("usage", {}) or {}
                det = u.get("completion_tokens_details") or {}
                out = {"text": text, "finish_reason": ch.get("finish_reason"),
                       "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                       "reasoning_tokens": det.get("reasoning_tokens"), "max_tokens": budget,
                       "reasoning_effort": effort or None, "empty_retries": empty_retries,
                       "latency_s": round(time.time() - t0, 3), "model": self.model}
                if not text and empty_retries < 1:
                    empty_retries += 1; budget = min(budget * 2, 16384)
                    continue
                if not text:
                    out["error"] = f"empty answer (finish_reason={ch.get('finish_reason')})"
                return out
            except FatalProviderError:
                raise
            except Exception as e:
                last_err = e
                time.sleep(5 * (a + 1))
        return {"text": "", "error": str(last_err) if last_err else "empty answer after retries",
                "max_tokens": budget, "model": self.model}


class MockLLM:
    """Deterministic stand-in for pipeline tests. Output is template text."""
    model = "mock"

    def __call__(self, system, user, max_tokens=None, temperature=None):
        if "tool call" in system.lower():
            f = ["loan_amount", "term_months", "income_band"]
            return {"text": f'record_lookup(fields={f})', "prompt_tokens": 50, "completion_tokens": 10,
                    "latency_s": 0.0, "model": "mock"}
        h = int(hashlib.md5(user.encode()).hexdigest(), 16)
        if "Paraphrase" in system:
            txt = "In other words: " + user.split("TEXT:")[-1].strip()
        elif "final" in system.lower():
            txt = ["Decision: APPROVE. All stages passed.", "Decision: REVIEW. One stage referred.",
                   "Decision: REJECT. Affordability failed."][h % 3]
        elif "conclusion" in system.lower():
            txt = ["Stage result: PASS. The observed values are within the policy limits.",
                   "Stage result: FAIL. The payment-to-income ratio exceeds the limit.",
                   "Stage result: REFER. The evidence is borderline."][h % 3]
        else:
            txt = "To assess this stage I need to check the policy limits against the applicant record."
        return {"text": txt, "prompt_tokens": len(user) // 4, "completion_tokens": len(txt) // 4,
                "latency_s": 0.0, "model": "mock"}
