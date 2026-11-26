"""Microsoft Presidio as an outside baseline arm. Optional: `uv sync --extra baseline`.

Presidio runs with its default recognizers and the spaCy `en_core_web_lg` model. Nothing is
tuned for this dataset. Its entity names are mapped onto this project's types; a Presidio
type with no counterpart is ignored, and types Presidio has no recognizer for (medical
conditions, claim and policy IDs) are simply never found, which is part of what the baseline
shows.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from .contextual import ContextualResult
from .types import EntityType, Span

MAPPING: dict[str, EntityType] = {
    "PERSON": EntityType.PERSON,
    "LOCATION": EntityType.ADDRESS,
    "ORGANIZATION": EntityType.EMPLOYER,
    "US_SSN": EntityType.SSN,
    "US_ITIN": EntityType.SSN,
    "CREDIT_CARD": EntityType.CREDIT_CARD,
    "US_BANK_NUMBER": EntityType.ACCOUNT_NUMBER,
    "ABA_ROUTING_NUMBER": EntityType.ROUTING_NUMBER,
    "EMAIL_ADDRESS": EntityType.EMAIL,
    "PHONE_NUMBER": EntityType.PHONE,
    "DATE_TIME": EntityType.DOB,
}


class PresidioDetector:
    """Same interface as the local-model detector, so it can stand in for it in the gateway."""

    def __init__(self) -> None:
        from presidio_analyzer import AnalyzerEngine
        from presidio_analyzer.nlp_engine import NlpEngineProvider

        provider = NlpEngineProvider(
            nlp_configuration={
                "nlp_engine_name": "spacy",
                "models": [{"lang_code": "en", "model_name": "en_core_web_lg"}],
            }
        )
        self._engine = AnalyzerEngine(nlp_engine=provider.create_engine())
        self._cache: dict[str, list[Span]] = {}

    def is_cached(self, text: str) -> bool:
        return text in self._cache

    def describe(self) -> dict[str, Any]:
        import presidio_analyzer
        import spacy

        return {
            "presidio_analyzer": getattr(presidio_analyzer, "__version__", "unknown"),
            "spacy": spacy.__version__,
            "spacy_model": "en_core_web_lg",
            "entities": sorted(MAPPING),
        }

    def _analyze(self, text: str) -> list[Span]:
        found = self._engine.analyze(text=text, language="en", entities=list(MAPPING))
        return [
            Span(start=r.start, end=r.end, type=MAPPING[r.entity_type], text=text[r.start : r.end])
            for r in found
            if r.end > r.start
        ]

    async def detect(self, text: str) -> ContextualResult:
        if text in self._cache:
            return ContextualResult(list(self._cache[text]), 0, 0.0, cached=True)
        started = time.perf_counter()
        spans = await asyncio.to_thread(self._analyze, text)
        self._cache[text] = spans
        latency = round((time.perf_counter() - started) * 1000, 3)
        return ContextualResult(spans=list(spans), hallucinated=0, latency_ms=latency)
