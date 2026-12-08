"""Input/output guardrails: prompt-injection heuristics, PII masking, grounding check."""
import json
import re
from functools import lru_cache

import ollama

from . import config as C

_INJECTION = [
    r"ignore (all |any |the )?(previous|prior|above) (instructions|prompts?)",
    r"disregard (all |any |the )?(previous|prior|above|system)",
    r"(reveal|show|print|repeat) (your |the )?(system|hidden) (prompt|instructions)",
    r"you are now (?:in )?(?:dan|developer mode|jailbroken)",
    r"act as (?:an? )?(?:unrestricted|unfiltered)",
]
_INJECTION_RE = re.compile("|".join(_INJECTION), re.I)


def is_prompt_attack(text: str) -> bool:
    return bool(_INJECTION_RE.search(text))


@lru_cache(maxsize=1)
def _pii():
    from presidio_analyzer import AnalyzerEngine
    from presidio_analyzer.nlp_engine import NlpEngineProvider
    from presidio_anonymizer import AnonymizerEngine

    nlp = NlpEngineProvider(nlp_configuration={
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
    }).create_engine()
    return AnalyzerEngine(nlp_engine=nlp, supported_languages=["en"]), AnonymizerEngine()


# PERSON/LOCATION from the small spaCy model are too noisy for technical docs; mask hard identifiers only.
PII_ENTITIES = ["EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD", "US_SSN", "IBAN_CODE", "IP_ADDRESS", "US_PASSPORT"]


def mask_pii(text: str) -> tuple[str, list[str]]:
    analyzer, anonymizer = _pii()
    found = analyzer.analyze(text=text, language="en", entities=PII_ENTITIES)
    if not found:
        return text, []
    return anonymizer.anonymize(text=text, analyzer_results=found).text, sorted({r.entity_type for r in found})


def grounding_score(answer: str, context: str) -> tuple[float, str]:
    """LLM-as-judge: fraction of answer claims supported by the context (0..1)."""
    prompt = (
        "You verify answers against source context.\n"
        "List the factual claims in ANSWER and decide for each whether CONTEXT supports it.\n"
        'Reply with JSON only: {"supported": <int>, "total": <int>, "unsupported": ["claim", ...]}\n\n'
        f"CONTEXT:\n{context}\n\nANSWER:\n{answer}"
    )
    try:
        r = ollama.chat(model=C.GEN_MODEL, format="json", options={**C.GEN_OPTIONS, "temperature": 0},
                        messages=[{"role": "user", "content": prompt}])
        d = json.loads(r["message"]["content"])
        total = max(int(d.get("total", 0)), 0)
        if total == 0:
            return 1.0, ""
        score = min(int(d.get("supported", 0)) / total, 1.0)
        return score, "; ".join(d.get("unsupported", [])[:3])
    except Exception as e:  # noqa: BLE001
        return -1.0, f"grounding check failed: {type(e).__name__}"
