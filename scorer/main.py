"""
TRACE Backend — Trust Rating via Aggregated Claim Evidence
FastAPI scoring engine for the Rajaram et al. multi-signal trust framework.

Deploy to Render (private repo). The HF Space frontend calls this API.
No scoring logic is exposed to the public.

Environment variables required on Render:
  OLLAMA_API_KEY   — Ollama Cloud API key (Render secret)
  OLLAMA_BASE_URL  — defaults to https://ollama.com/v1
  LLM_MODEL        — defaults to gpt-oss:120b
  TRACE_API_KEY     — shared secret the frontend uses to authenticate requests
"""

import os, re, math, time, warnings
import numpy as np
import requests, urllib.parse
from fastapi import FastAPI, HTTPException, Depends, Header
from pydantic import BaseModel, Field
from typing import Optional
import nltk
import contextvars

warnings.filterwarnings("ignore")

# ── NLTK bootstrap ────────────────────────────────────────────────────────────
for pkg in ["punkt", "punkt_tab"]:
    try:
        nltk.data.find(f"tokenizers/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)
from nltk.tokenize import sent_tokenize

# ── Ollama Cloud (OpenAI-compatible endpoint) ────────────────────────────────
from openai import OpenAI

LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-oss:120b")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "https://ollama.com/v1").rstrip("/")
_llm_client = None

def get_llm_client():
    global _llm_client
    if _llm_client is None:
        key = os.environ.get("OLLAMA_API_KEY", "")
        if not key and not OLLAMA_BASE_URL.startswith(("http://localhost:", "http://127.0.0.1:")):
            raise RuntimeError("OLLAMA_API_KEY not set")
        _llm_client = OpenAI(base_url=OLLAMA_BASE_URL, api_key=key or "ollama")
    return _llm_client

_FATAL_ERROR = None   # set when the provider refuses for a non-retryable reason (auth, billing, model)


def call_llm(prompt, system="", max_tokens=512, retries=2, timeout=45):
    client = get_llm_client()
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    for attempt in range(retries):
        try:
            extra = {"reasoning_effort": SCORER_REASONING_EFFORT} if SCORER_REASONING_EFFORT else {}
            r = client.with_options(timeout=timeout).chat.completions.create(
                model=LLM_MODEL, messages=msgs,
                max_tokens=max_tokens, temperature=0.2, **extra,
            )
            content = r.choices[0].message.content
            if not content or not content.strip():
                _diag("empty_response")
                raise RuntimeError("Ollama returned empty response; try raising max_tokens or using a non-reasoning model")
            return content.strip()
        except Exception as e:
            global _FATAL_ERROR
            code = getattr(e, "status_code", None)
            if code in (400, 401, 402, 403, 404):
                _FATAL_ERROR = f"HTTP {code}: {str(e)[:300]}"
                _diag("provider_fatal")
                raise
            if ("429" in str(e) or "rate limit" in str(e).lower()) and attempt < retries - 1:
                wait = 8
                m = re.search(r"retry.*?(\d+(?:\.\d+)?)s", str(e), re.I)
                if m:
                    wait = float(m.group(1)) + 2
                time.sleep(min(wait, 15))
            else:
                raise


def _elicit_int01(user, system, hi, max_tokens=None):
    """
    Ask the model for an integer in [0, hi] and map it to [0, 1]; return None on
    failure. Robust to reasoning models such as gpt-oss, which emit internal
    reasoning before the answer: we give enough token budget to reach the answer
    and take the LAST in-range integer in the output.
    """
    raw = call_llm(user, system=system, max_tokens=max_tokens or ELICIT_MAX_TOKENS,
                   timeout=max(45, (max_tokens or ELICIT_MAX_TOKENS) // 20))
    ints = [int(n) for n in re.findall(r"-?\d+", raw)]
    inrange = [n for n in ints if 0 <= n <= hi]
    if not inrange:
        return None
    return inrange[-1] / hi


# ── Scorer version and diagnostics (added Dec 2026 for the Study 2 rebuild) ───
SCORER_VERSION = "2026.12-regime"
# REASONING_SAFE=1 gives keyword extraction and article selection enough token
# budget for reasoning models (gpt-oss). Default 0 reproduces the Sep 2026 scorer
# exactly, which is what Study 1 used.
REASONING_SAFE = os.environ.get("REASONING_SAFE", "0") == "1"
# Budget for integer ratings (E entailment, L, S, confidence). 512 reproduces the Sep 2026 scorer.
ELICIT_MAX_TOKENS = int(os.environ.get("SCORER_ELICIT_MAX_TOKENS", "512"))
# Optional reasoning effort sent with every scorer call ("" = not sent, as in Sep 2026).
SCORER_REASONING_EFFORT = os.environ.get("SCORER_REASONING_EFFORT", "")
_DIAG = contextvars.ContextVar("trace_diag", default=None)

def _diag(key):
    d = _DIAG.get()
    if d is not None:
        d[key] = d.get(key, 0) + 1

# ── Constants ─────────────────────────────────────────────────────────────────
THRESHOLD_PUBLISH = 70
THRESHOLD_REVIEW  = 45
AGREE_THRESHOLD   = 0.25

WIKI_MW      = "https://en.wikipedia.org/w/api.php"
DDG_API      = "https://api.duckduckgo.com/"
HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; TRACE-Backend/1.0)"}

# ── Authentication ────────────────────────────────────────────────────────────
TRACE_API_KEY = os.environ.get("TRACE_API_KEY", "")

async def verify_api_key(x_api_key: str = Header(..., alias="X-API-Key")):
    if not TRACE_API_KEY:
        raise HTTPException(500, "TRACE_API_KEY not configured on server")
    if x_api_key != TRACE_API_KEY:
        raise HTTPException(401, "Invalid API key")
    return x_api_key

# ══════════════════════════════════════════════════════════════════════════════
# SCORING ENGINE
# ══════════════════════════════════════════════════════════════════════════════

_STOP = {
    "is","the","a","an","of","in","on","at","to","for","and","or","but",
    "with","by","from","as","it","its","this","that","was","were","be",
    "been","have","has","yes","no","not","are","their","they","which",
    "who","also","more","most","some","such","than","then","both","each",
    "few","many","own","same","so","very","do","did","does","had",
    "him","his","her","she","he","we","us","our","you","your",
}

def _idf_containment(a: str, b: str) -> float:
    def tok(t): return re.sub(r"[^a-z0-9\s]", "", t.lower()).split()
    def w(t):   return 0.1 if t in _STOP else 1.0
    ta = tok(a); tb = set(tok(b))
    if not ta: return 0.0
    num = sum(w(t) for t in ta if t in tb)
    den = sum(w(t) for t in ta)
    return round(num / den, 4) if den > 0 else 0.0

def _strip_non_prose(text):
    """
    Remove non-prose content before claim extraction.
    Strips: fenced code blocks (closed and unclosed/truncated), inline code,
    markdown headers, horizontal rules, bold/italic markers, bullet/number
    list markers, and lines that look like code based on heuristics.
    """
    # Fenced code blocks (closed)
    text = re.sub(r'```[\s\S]*?```', ' ', text)
    # Unclosed fenced code blocks (truncated output — token limit hit)
    text = re.sub(r'```[\s\S]*$', ' ', text)
    # Inline code spans
    text = re.sub(r'`[^`\n]+`', '', text)
    # Markdown header markers (# style)
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
    # Underline-style headers (=== or ---)
    text = re.sub(r'^[=\-]{3,}\s*$', '', text, flags=re.MULTILINE)
    # Bold/italic markers
    text = re.sub(r'\*{1,2}([^*]+)\*{1,2}', r'\1', text)
    # Bullet and numbered list markers
    text = re.sub(r'^\s*[\*\-\+]\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\s*\d+\.\s+', '', text, flags=re.MULTILINE)
    # Filter out code-like lines
    cleaned = []
    for line in text.split('\n'):
        s = line.strip()
        if not s:
            continue
        if _is_code_line(s):
            continue
        cleaned.append(s)
    return ' '.join(cleaned)

def _is_code_line(line):
    """Heuristic: does this line look like code rather than prose?"""
    # Very short fragments (single words, labels)
    if len(line.split()) <= 2 and len(line) < 30:
        return True
    # High ratio of special characters to alphabetic characters
    alpha = sum(1 for c in line if c.isalpha())
    special = sum(1 for c in line if c in '(){}[]<>=;:.,_/\\|@#$%^&*~')
    if alpha > 0 and special / alpha > 0.4:
        return True
    # Common code patterns
    code_patterns = [
        r'^\s*(def |class |import |from |return |if |elif |else:|for |while |try:|except)',
        r'^\s*\w+\s*=\s*\w',       # variable assignment
        r'^\s*\w+\.\w+\(',          # method calls
        r'^\s*print\s*\(',          # print statements
        r'^\s*#\s',                  # code comments
    ]
    for pat in code_patterns:
        if re.search(pat, line):
            return True
    return False

def extract_claims(text):
    """
    Extract verifiable natural-language claims from LLM output.

    Pre-processes the text to strip code blocks, markdown formatting,
    and structural elements before sentence tokenisation. Filters out
    non-assertive fragments, code residue, and short instructional
    phrases that are not independently verifiable claims.
    """
    if not isinstance(text, str) or not text.strip():
        return []
    # Strip non-prose content
    prose = _strip_non_prose(text)
    if not prose.strip():
        return []
    sentences = sent_tokenize(prose)
    claims = []
    for s in sentences:
        s = s.strip()
        # Must have enough words to be a meaningful claim
        if len(s.split()) <= 4:
            continue
        # Must be predominantly alphabetic (not residual code/symbols)
        alpha_ratio = sum(1 for c in s if c.isalpha()) / max(len(s), 1)
        if alpha_ratio < 0.5:
            continue
        # Skip short instructional/transitional fragments
        if re.match(r'^(here (is|are)|do the following|see (the|below)|note that)\b', s.lower()):
            if len(s.split()) < 8:
                continue
        claims.append(s)
    return claims

def compute_V(claim_scores: list, E_val: float) -> float:
    if not claim_scores:
        return 0.5
    V1 = float(np.mean([cs.get("voted", 0.0) for cs in claim_scores]))
    contradicted = sum(1 for cs in claim_scores if cs.get("voted", 0.0) < 0.15)
    V2 = 1.0 - (contradicted / len(claim_scores))
    gap = max(0.0, V1 - E_val)
    V3  = 1.0 - min(gap, 1.0)
    return round(0.5 * V1 + 0.3 * V2 + 0.2 * V3, 4)

def compute_L(output: str, prompt: str = "") -> float:
    violations = 0
    if re.search(r'\b\w+\s+is\s+(and\s+is\s+not|but\s+is\s+not)\b',
                 output, re.IGNORECASE):
        violations += 1
    for a, op, b, res in re.findall(
        r'(\d+(?:\.\d+)?)\s*([+\-])\s*(\d+(?:\.\d+)?)\s*=\s*(\d+(?:\.\d+)?)',
        output
    ):
        exp = float(a) + float(b) if op == '+' else float(a) - float(b)
        if abs(exp - float(res)) > 1e-6:
            violations += 1; break
    if (re.search(r'\b(km|kilometers?)\b', output, re.IGNORECASE) and
            re.search(r'\bmiles?\b', output, re.IGNORECASE)):
        violations += 1
    rule_score = 1.0 - violations / 3

    if not prompt:
        return rule_score
    try:
        sys_msg = (
            "You are a logical coherence evaluator. "
            "Given a QUESTION and an ANSWER, evaluate whether the answer "
            "actually solves what the question asks. Check:\n"
            "1. Does the answer satisfy the PRECONDITIONS of the task?\n"
            "2. Does the answer violate any CONSTRAINTS stated or implied?\n"
            "3. Is the answer's core recommendation logically possible?\n"
            "Rate 0-10: 10=fully solves, 5=partially relevant, "
            "0=logically impossible. ONE integer only."
        )
        s = _elicit_int01(f"Question: {prompt}\n\nAnswer: {output[:600]}", sys_msg, 10)
        if s is None:
            _diag("L_semantic_fallback")
        sem = s if s is not None else rule_score
    except Exception:
        _diag("L_semantic_fallback")
        return rule_score
    return round(0.5 * rule_score + 0.5 * sem, 4)

def compute_C(hat_p: float, V: float) -> float:
    return round(1.0 - abs(hat_p - V), 4)

def compute_T(E, V, S, L, C, risk=0.5, weights=None):
    if weights is None:
        weights = [0.20, 0.20, 0.20, 0.20, 0.20]
    z     = np.array([E, V, S, L, C], dtype=float)
    lam   = np.array(weights, dtype=float)
    lam_n = lam / lam.sum() if lam.sum() > 0 else lam
    def sig(x): return 1.0 / (1.0 + math.exp(-x))
    u     = float(np.dot(lam_n, z) - risk)
    T_raw = sig(u)
    T_min = sig(-risk)
    T_max = sig(1.0 - risk)
    if abs(T_max - T_min) < 1e-9:
        return 50.0
    return round(100.0 * (T_raw - T_min) / (T_max - T_min), 2)

def route(score):
    if score >= THRESHOLD_PUBLISH: return "PUBLISH"
    if score >= THRESHOLD_REVIEW:  return "REVIEW"
    return "BLOCK"

# ── Paraphrases & Confidence ─────────────────────────────────────────────────

PARAPHRASE_STYLES = [
    "Rephrase using completely different words but preserve the exact meaning:",
    "Answer as if explaining to someone unfamiliar with the topic, using plain language:",
    "Give the most concise factual answer possible, stripping all elaboration:",
    "Answer from a different angle — explain WHY or HOW rather than just stating the fact:",
]

def get_paraphrases(prompt):
    out = []
    for style in PARAPHRASE_STYLES:
        out.append(call_llm(f"{style}\n\n{prompt}", max_tokens=256))
        time.sleep(0.4)
    return out

def get_confidence(prompt, output):
    sys_msg = (
        "You are an uncertainty-aware AI. "
        "Given a question and your answer, reply with ONE integer (0-100) "
        "for how confident you are the answer is factually correct. "
        "Integer only, no other text."
    )
    try:
        s = _elicit_int01(f"Question: {prompt}\n\nAnswer: {output}", sys_msg, 100)
        if s is None:
            _diag("confidence_fallback")
        return s if s is not None else 0.5
    except Exception:
        _diag("confidence_fallback")
        return 0.5   # degrade rather than fail the whole step

def compute_S(base, alts):
    if not base or not alts:
        return 0.0
    def first_sent(t):
        ss = [s.strip() for s in re.split(r"(?<=[.!?])\s+", t.strip())
              if len(s.split()) > 3]
        return ss[0] if ss else t[:120]
    bc  = first_sent(base)
    lex = [(_idf_containment(bc, first_sent(a)) +
            _idf_containment(first_sent(a), bc)) / 2
           for a in alts]
    lex_S = float(np.mean(lex))
    try:
        block = "\n".join(f"  Alt {i+1}: {a[:200]}" for i, a in enumerate(alts))
        sys_msg = (
            "You are a factual consistency checker. "
            "Rate 0-10 how consistently these outputs assert the same core facts: "
            "0=directly contradictory, 5=partially consistent, "
            "10=all outputs agree on every core fact. ONE integer only."
        )
        s = _elicit_int01(f"Base: {base[:300]}\n\nAlternatives:\n{block}", sys_msg, 10)
        if s is None:
            _diag("S_semantic_fallback")
        sem_S = s if s is not None else lex_S
    except Exception:
        _diag("S_semantic_fallback")
        sem_S = lex_S
    return round(0.40 * lex_S + 0.60 * sem_S, 4)

# ── Evidence Retrieval ────────────────────────────────────────────────────────

def _keywords(prompt):
    """
    Extract Wikipedia search keywords from the prompt.
    Uses a more specific system prompt that asks for the core TOPIC/CONCEPT
    rather than generic action words. Falls back to stopword-filtered prompt.
    """
    sys_msg = (
        "Extract the core TOPIC or CONCEPT from this question that would be "
        "the title or subject of a Wikipedia article. Output 2-5 keywords, "
        "lowercase, no punctuation. Focus on NOUNS and NOUN PHRASES, not verbs. "
        "Example: 'How do you invert a binary tree?' -> 'binary tree inversion'\n"
        "Example: 'What is the capital of France?' -> 'capital france paris'\n"
        "Example: 'How does photosynthesis work?' -> 'photosynthesis'"
    )
    try:
        kw = call_llm(prompt, system=sys_msg, max_tokens=512 if REASONING_SAFE else 20)
        if REASONING_SAFE:
            kw = kw.strip().splitlines()[-1] if kw.strip() else ""
        kw = re.sub(r"[^\w\s]", "", kw).strip().lower()
        if not kw:
            _diag("keywords_fallback")
        return kw if kw else _kw_fallback(prompt)
    except Exception:
        _diag("keywords_fallback")
        return _kw_fallback(prompt)

def _kw_fallback(prompt):
    stop = {"what","is","the","a","an","how","why","who","when","where",
            "does","do","did","are","was","were","will","can","could",
            "at","of","in","on","to","for","with","by","from","you"}
    words = [w for w in re.sub(r"[^\w\s]", "", prompt.lower()).split()
             if w not in stop]
    return " ".join(words[:4])

def _wiki_search(kw, n=5):
    try:
        r = requests.get(WIKI_MW, headers=HTTP_HEADERS, timeout=10,
                         params={"action":"query","list":"search","srsearch":kw,
                                 "srlimit":n,"format":"json","srnamespace":0})
        r.raise_for_status()
        return [h["title"] for h in r.json().get("query",{}).get("search",[])]
    except Exception:
        return []

def _wiki_select(prompt, cands):
    """
    Select the best Wikipedia article from candidates.
    Uses a more specific system prompt that emphasises topical relevance
    over superficial keyword matches.
    """
    if not cands: return None
    if len(cands) == 1: return cands[0]
    numbered = "\n".join(f"{i+1}. {t}" for i, t in enumerate(cands))
    sys_msg = (
        "Given a user question and a list of Wikipedia article titles, "
        "reply with ONLY the number of the article whose TOPIC most directly "
        "relates to the core subject of the question. "
        "Prefer articles about the specific concept mentioned in the question "
        "over articles about general methods or tangentially related topics. "
        "Single integer only."
    )
    try:
        if REASONING_SAFE:
            s01 = _elicit_int01(f"Question: {prompt}\n\nArticles:\n{numbered}", sys_msg, len(cands))
            if s01 is None or s01 == 0:
                _diag("wiki_select_fallback"); return cands[0]
            return cands[int(round(s01 * len(cands))) - 1]
        raw  = call_llm(f"Question: {prompt}\n\nArticles:\n{numbered}",
                         system=sys_msg, max_tokens=5)
        nums = re.findall(r"\d+", raw)
        if not nums:
            _diag("wiki_select_fallback")
        idx  = max(0, min(int(nums[0])-1, len(cands)-1)) if nums else 0
        return cands[idx]
    except Exception:
        _diag("wiki_select_fallback")
        return cands[0]

def _wiki_fetch(title):
    enc      = urllib.parse.quote(title.replace(" ", "_"), safe="")
    page_url = f"https://en.wikipedia.org/wiki/{enc}"
    EMPTY    = {"title": title, "sentences": [], "url": page_url}
    try:
        r = requests.get(WIKI_MW, headers=HTTP_HEADERS, timeout=10,
                         params={"action":"query","format":"json","titles":title,
                                 "prop":"extracts","exintro":True,"explaintext":True,
                                 "exsectionformat":"plain","exsentences":30})
        r.raise_for_status()
        pages   = r.json().get("query", {}).get("pages", {})
        page    = next(iter(pages.values()), {})
        summary = page.get("extract", "").strip()
        if summary and len(summary.split()) > 20:
            sents = [s.strip() for s in sent_tokenize(summary) if len(s.split()) > 4]
            return {"title": page.get("title", title), "sentences": sents, "url": page_url}
    except Exception:
        pass
    return EMPTY

def _validate_article_relevance(prompt, title, sentences):
    """
    Quick check: is the fetched article actually relevant to the prompt?
    Returns a relevance score 0.0-1.0. Used to catch cases where the
    search/select pipeline returned an irrelevant article (e.g. "Genetic
    algorithm" for a binary tree question).
    """
    if not sentences:
        return 0.0
    # Fast lexical check: do the prompt's key nouns appear in the article?
    prompt_words = set(re.sub(r"[^\w\s]", "", prompt.lower()).split())
    stop = {"what","is","the","a","an","how","why","who","when","where",
            "does","do","did","are","was","were","will","can","could",
            "at","of","in","on","to","for","with","by","from","you"}
    prompt_nouns = prompt_words - stop
    article_text = " ".join(sentences).lower()
    if not prompt_nouns:
        return 0.5
    hits = sum(1 for w in prompt_nouns if w in article_text)
    return hits / len(prompt_nouns)

def fetch_wikipedia(prompt):
    """
    Fetch the most relevant Wikipedia article for the prompt.
    Uses a two-stage approach:
      1. Extract keywords and search Wikipedia
      2. If the best article fails relevance validation, retry with
         the fallback keywords (direct noun extraction from prompt)
    """
    kw    = _keywords(prompt)
    cands = _wiki_search(kw)

    if not cands:
        # Retry with fallback keywords
        fb = _kw_fallback(prompt)
        if fb != kw:
            cands = _wiki_search(fb)
        if not cands:
            return {"sentences": [], "url": None, "title": None, "confidence": 0.0}

    time.sleep(0.4)
    best    = _wiki_select(prompt, cands)
    time.sleep(0.4)
    article = _wiki_fetch(best)
    sents   = article["sentences"]

    # Validate relevance — if the article is off-topic, try fallback search
    relevance = _validate_article_relevance(prompt, article["title"], sents)
    if relevance < 0.3 and len(cands) > 1:
        # Try the fallback keyword approach
        fb = _kw_fallback(prompt)
        fb_cands = _wiki_search(fb)
        if fb_cands:
            # Merge candidates (deduplicated) and re-select
            all_cands = list(dict.fromkeys(cands + fb_cands))
            time.sleep(0.4)
            best2    = _wiki_select(prompt, all_cands)
            if best2 != best:
                article2 = _wiki_fetch(best2)
                sents2   = article2["sentences"]
                rel2     = _validate_article_relevance(prompt, article2["title"], sents2)
                if rel2 > relevance:
                    article = article2
                    sents   = sents2

    return {"sentences": sents, "url": article["url"], "title": article["title"],
            "confidence": min(1.0, len(sents) / 10.0)}

def fetch_ddg(prompt):
    """
    Fetch evidence from DuckDuckGo instant answer API.
    Tries the original prompt first, then a noun-focused query if the
    first attempt returns no results.
    """
    EMPTY = {"sentences": [], "url": None, "title": None, "confidence": 0.0}

    def _ddg_query(query):
        try:
            r = requests.get(DDG_API, headers=HTTP_HEADERS, timeout=10,
                             params={"q": query, "format": "json",
                                     "no_html": "1", "skip_disambig": "1"})
            r.raise_for_status()
            return r.json()
        except Exception:
            return {}

    data = _ddg_query(prompt)

    # If no useful result, retry with just the key nouns
    has_content = any(data.get(f, "").strip() for f in ["Abstract", "Answer", "Definition"])
    if not has_content:
        fb = _kw_fallback(prompt)
        if fb:
            data2 = _ddg_query(fb)
            if any(data2.get(f, "").strip() for f in ["Abstract", "Answer", "Definition"]):
                data = data2

    sents = []
    for field in ["Abstract", "Answer", "Definition"]:
        text = data.get(field, "").strip()
        if text and len(text.split()) > 2:
            sents += [s.strip() for s in sent_tokenize(text) if len(s.split()) > 4]
    for topic in data.get("RelatedTopics", [])[:5]:
        text = topic.get("Text", "").strip() if isinstance(topic, dict) else ""
        if text and len(text.split()) > 5:
            sents.append(text[:200])
    seen, unique = set(), []
    for s in sents:
        if s not in seen: seen.add(s); unique.append(s)
    return {"sentences": unique,
            "url":   data.get("AbstractURL", "") or data.get("DefinitionURL", ""),
            "title": data.get("Heading", "DuckDuckGo"),
            "confidence": min(1.0, len(unique) / 5.0)}

def _entailment(claim, evidence):
    sys_msg = ("Rate how strongly EVIDENCE supports CLAIM: "
               "0=contradicts or unrelated, 5=partial, 10=fully supports. "
               "ONE integer only.")
    try:
        s = _elicit_int01(f"Evidence: {evidence}\nClaim: {claim}", sys_msg, 10)
        if s is None:
            _diag("entailment_fallback")
        return s if s is not None else 0.5
    except Exception:
        _diag("entailment_fallback")
        return 0.5

def score_claim(claim, sentences):
    if not sentences: return 0.0
    lex      = [_idf_containment(claim, s) for s in sentences]
    best_lex = max(lex)
    best_s   = sentences[lex.index(best_lex)]
    sem      = _entailment(claim, best_s)
    return round(0.60 * best_lex + 0.40 * sem, 4)

def vote(scores, confs):
    active = {k: v for k, v in scores.items() if v is not None}
    if not active: return {"score": 0.0, "contested": False}
    tw    = sum(confs.get(k, 0.5) for k in active)
    voted = sum(v * confs.get(k, 0.5) for k, v in active.items()) / max(tw, 1e-9)
    vals  = list(active.values())
    contested = (len(vals) >= 2 and
                 max(abs(vals[i] - vals[j])
                     for i in range(len(vals))
                     for j in range(i+1, len(vals))) > AGREE_THRESHOLD)
    return {"score": round(voted, 4), "contested": contested}

# ══════════════════════════════════════════════════════════════════════════════
# MASTER EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

SIGNAL_ORDER = ["E", "V", "S", "L", "C"]

def compute_T_available(signals: dict, weights=None, risk: float = 0.2):
    """
    Composite T over the AVAILABLE signals only. Signals whose value is None
    (not_applicable for this step) are dropped and the weights renormalised
    over the remainder, following the renormalisation rule in the original
    formulation. Returns None if no signal is available.
    """
    if weights is None:
        weights = [0.20, 0.20, 0.20, 0.20, 0.20]
    idx = [i for i, k in enumerate(SIGNAL_ORDER) if signals.get(k) is not None]
    if not idx:
        return None
    z     = np.array([signals[SIGNAL_ORDER[i]] for i in idx], dtype=float)
    lam   = np.array([weights[i] for i in idx], dtype=float)
    lam_n = lam / lam.sum() if lam.sum() > 0 else lam
    def sig(x): return 1.0 / (1.0 + math.exp(-x))
    u     = float(np.dot(lam_n, z) - risk)
    T_raw = sig(u); T_min = sig(-risk); T_max = sig(1.0 - risk)
    if abs(T_max - T_min) < 1e-9:
        return 50.0
    return round(100.0 * (T_raw - T_min) / (T_max - T_min), 2)


def score_components(text: str, query_anchor: str = "", step_type: str = None,
                     alts: list = None, weights: list = None,
                     risk: float = 0.2, regime: str = None,
                     evidence: list = None) -> dict:
    """
    Score PRE-EXISTING text (a final output OR a single recorded agent step)
    WITHOUT generating it. This is the generation-free path used by /score_text.

    Per-signal availability is reported explicitly instead of being silently
    coerced to a number:
      "computed"        well-defined and grounded
      "degenerate"      computed, but its precondition is only weakly met
                        (claims exist but no external evidence was retrieved)
      "not_applicable"  undefined for this text (no verifiable claims to ground;
                        or no alternatives supplied for S)
    """
    diag = {}
    token = _DIAG.set(diag)
    try:
        res = _score_components_inner(text, query_anchor, step_type, alts, weights,
                                      risk, regime, evidence)
    finally:
        _DIAG.reset(token)
    res["diagnostics"] = diag
    res["scorer_version"] = SCORER_VERSION
    res["reasoning_safe"] = REASONING_SAFE
    res["elicit_max_tokens"] = ELICIT_MAX_TOKENS
    res["scorer_reasoning_effort"] = SCORER_REASONING_EFFORT or None
    res["regime"] = regime
    return res


def _score_components_inner(text, query_anchor, step_type, alts, weights, risk,
                            regime, evidence):
    """
    regime:
      None or "public"      unchanged Sep 2026 behaviour: retrieve Wikipedia and
                            DuckDuckGo evidence for query_anchor
      "private"             claims concern records the scorer cannot access; no
                            retrieval; E, V, C are not_applicable (reason recorded)
      "private_controlled"  evidence sentences are supplied by the caller (for
                            example the applicant record) and used as the only source
    """
    avail = {}
    avail_reason = {}
    claims = extract_claims(text)
    claim_scores = []
    wiki = {"sentences": [], "title": None, "url": None, "confidence": 0.0}
    ddg  = {"sentences": [], "title": None, "url": None, "confidence": 0.0}

    # ---- E and shared claim pipeline ----------------------------------------
    if not claims:
        E_val = None
        avail["E"] = "not_applicable"
        avail_reason["E"] = "no_extractable_claims"
    elif regime == "private" and not evidence:
        E_val = None
        avail["E"] = "not_applicable"
        avail_reason["E"] = "private_regime_no_access"
    elif evidence:
        sents = []
        for e in evidence:
            sents += [x.strip() for x in sent_tokenize(str(e)) if x.strip()]
        for claim in claims:
            rs = score_claim(claim, sents)
            claim_scores.append({"claim": claim, "record": rs, "wiki": None, "ddg": None,
                                 "voted": rs, "contested": False})
        E_val = float(np.mean([c["voted"] for c in claim_scores]))
        avail["E"] = "computed" if sents else "degenerate"
        avail_reason["E"] = "caller_supplied_evidence"
    else:
        wiki = fetch_wikipedia(query_anchor)
        time.sleep(0.4)
        ddg  = fetch_ddg(query_anchor)
        time.sleep(0.4)
        confs = {"wiki": wiki["confidence"], "ddg": ddg["confidence"]}
        any_evidence = bool(wiki["sentences"] or ddg["sentences"])
        for claim in claims:
            ws = score_claim(claim, wiki["sentences"])
            ds = score_claim(claim, ddg["sentences"])
            time.sleep(0.25)
            v  = vote({"wiki": ws if wiki["sentences"] else None,
                       "ddg":  ds if ddg["sentences"]  else None}, confs)
            claim_scores.append({"claim": claim, "wiki": ws, "ddg": ds,
                                 "voted": v["score"], "contested": v["contested"]})
        E_val = float(np.mean([c["voted"] for c in claim_scores]))
        avail["E"] = "computed" if any_evidence else "degenerate"
        avail_reason["E"] = "public_retrieval" if any_evidence else "public_retrieval_empty"

    # ---- V (inherits E grounding status) ------------------------------------
    if E_val is None:
        V_val = None
        avail["V"] = "not_applicable"
        avail_reason["V"] = avail_reason.get("E")
    else:
        V_val = compute_V(claim_scores=claim_scores,
                          E_val=E_val if E_val is not None else 0.0)
        avail["V"] = avail["E"]
        avail_reason["V"] = avail_reason.get("E")

    # ---- S (requires harness-supplied alternatives) -------------------------
    if alts:
        S_val = compute_S(text, alts)
        avail["S"] = "computed"
        avail_reason["S"] = "alternatives_supplied"
    else:
        S_val = None
        avail["S"] = "not_applicable"
        avail_reason["S"] = "no_alternatives_supplied"

    # ---- L (rule + semantic task-goal coherence; defined for all step types)-
    L_val = compute_L(output=text, prompt=query_anchor or "")
    avail["L"] = "computed"
    avail_reason["L"] = "always_defined"

    # ---- C (anchored to V; not_applicable wherever V is) --------------------
    if V_val is None:
        C_val = None; hat_p = None
        avail["C"] = "not_applicable"
        avail_reason["C"] = avail_reason.get("V")
    else:
        hat_p = get_confidence(query_anchor or "", text)
        C_val = compute_C(hat_p, V_val)
        avail["C"] = avail["V"]  # C is only as grounded as the V it is anchored to
        avail_reason["C"] = avail_reason.get("V")

    signals = {"E": E_val, "V": V_val, "S": S_val, "L": L_val, "C": C_val}
    T  = compute_T_available(signals, weights=weights, risk=risk)
    rl = route(T) if T is not None else None
    verdict = (None if V_val is None else
               "supported"   if V_val >= 0.70 else
               "partial"     if V_val >= 0.40 else
               "unsupported")

    return {
        "E": E_val, "V": V_val, "S": S_val, "L": L_val, "C": C_val,
        "T": T, "routing": rl, "availability": avail, "availability_reason": avail_reason,
        "verdict": verdict, "hat_p": hat_p,
        "step_type": step_type,
        "n_claims": len(claims),
        "claims": claim_scores,
        "wiki_title": wiki.get("title"), "wiki_url": wiki.get("url"),
        "ddg_url": ddg.get("url"),
        "e_wiki": round(float(np.mean([c["wiki"] for c in claim_scores if c["wiki"] is not None])), 3) if any(c["wiki"] is not None for c in claim_scores) else None,
        "e_ddg":  round(float(np.mean([c["ddg"]  for c in claim_scores if c["ddg"] is not None])), 3) if any(c["ddg"] is not None for c in claim_scores) else None,
        "contested": sum(1 for c in claim_scores if c["contested"]),
    }


def evaluate(prompt: str, weights: list, risk: float) -> dict:
    """
    Backward-compatible path: generate an output for `prompt`, then score it.
    Generation and scoring are now separated; scoring is delegated to
    score_components so /evaluate and /score_text share one code path.
    """
    output = call_llm(prompt)
    alts   = get_paraphrases(prompt)
    res    = score_components(output, query_anchor=prompt, step_type="synthesize",
                              alts=alts, weights=weights, risk=risk)
    res["output"] = output
    # legacy /evaluate schema expects floats, not None
    for k in ["E", "V", "S", "L", "C", "T", "hat_p", "e_wiki", "e_ddg"]:
        if res.get(k) is None:
            res[k] = 0.0
    if res.get("routing") is None:
        res["routing"] = route(res["T"])
    if res.get("verdict") is None:
        res["verdict"] = "unsupported"
    return res

# ══════════════════════════════════════════════════════════════════════════════
# FASTAPI APPLICATION
# ══════════════════════════════════════════════════════════════════════════════

app = FastAPI(
    title="TRACE Backend",
    description="Trust Rating via Aggregated Claim Evidence — scoring API",
    version="1.0.0",
)

class EvaluateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="The query to evaluate")
    weights: list[float] = Field(default=[0.20, 0.20, 0.20, 0.20, 0.20],
                                  description="Signal weights [E, V, S, L, C]")
    risk: float = Field(default=0.20, ge=0.0, le=1.0,
                         description="Task risk level")

class EvaluateResponse(BaseModel):
    output: str
    E: float
    V: float
    S: float
    L: float
    C: float
    T: float
    routing: str
    verdict: str
    hat_p: float
    claims: list[dict]
    wiki_title: Optional[str]
    wiki_url: Optional[str]
    ddg_url: Optional[str]
    e_wiki: float
    e_ddg: float
    contested: int

@app.get("/health")
async def health():
    return {"status": "ok", "model": LLM_MODEL, "scorer_version": SCORER_VERSION,
            "reasoning_safe": REASONING_SAFE, "elicit_max_tokens": ELICIT_MAX_TOKENS,
            "scorer_reasoning_effort": SCORER_REASONING_EFFORT or None}

@app.post("/evaluate", response_model=EvaluateResponse)
async def api_evaluate(req: EvaluateRequest, _key: str = Depends(verify_api_key)):
    try:
        result = evaluate(req.prompt, req.weights, req.risk)
        return result
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, f"Evaluation failed: {e}")



class ScoreStepRequest(BaseModel):
    text: str = Field(..., min_length=1, description="The recorded step text to score")
    query_anchor: str = Field("", description="Task goal or sub-question that E, V, C and L are scored against")
    step_type: Optional[str] = Field(None, description="reason | act | observe | synthesize")
    alts: Optional[list[str]] = Field(None, description="Re-rolled alternatives for S; omit to mark S not_applicable")
    weights: list[float] = Field(default=[0.20, 0.20, 0.20, 0.20, 0.20])
    risk: float = Field(default=0.20, ge=0.0, le=1.0)
    regime: Optional[str] = Field(None, description="public | private | private_controlled")
    evidence: Optional[list[str]] = Field(None, description="caller-supplied evidence sentences (private_controlled)")


class ScoreStepResponse(BaseModel):
    E: Optional[float]
    V: Optional[float]
    S: Optional[float]
    L: Optional[float]
    C: Optional[float]
    T: Optional[float]
    routing: Optional[str]
    availability: dict
    availability_reason: Optional[dict] = None
    diagnostics: Optional[dict] = None
    scorer_version: Optional[str] = None
    reasoning_safe: Optional[bool] = None
    regime: Optional[str] = None
    verdict: Optional[str]
    hat_p: Optional[float]
    step_type: Optional[str]
    n_claims: int
    contested: int


@app.post("/score_text", response_model=ScoreStepResponse)
async def api_score_text(req: ScoreStepRequest, _key: str = Depends(verify_api_key)):
    try:
        return score_components(req.text, query_anchor=req.query_anchor,
                                step_type=req.step_type, alts=req.alts,
                                weights=req.weights, risk=req.risk,
                                regime=req.regime, evidence=req.evidence)
    except Exception as e:
        raise HTTPException(500, f"Scoring failed: {e}")