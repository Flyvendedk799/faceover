"""Fact extraction from conversation text using GPT-4o-mini.

Prompts the model to identify structured subject-predicate-object facts
from conversation transcripts, returning :class:`FactRecord` objects.

Usage::

    from config import OPENAI_API_KEY
    from core.memory.extractor import FactExtractor

    extractor = FactExtractor(api_key=OPENAI_API_KEY)
    facts = extractor.extract("Alice said she prefers dark roast coffee.")
"""

from __future__ import annotations

import json
import logging
from typing import List, Optional

import openai

from core.types import FactRecord

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You are a fact extraction engine. Given a conversation transcript, extract \
structured facts about people, their preferences, relationships, and \
important details.

Return a JSON array of objects, each with these keys:
- "subject": the person or entity the fact is about (string)
- "predicate": the relationship or attribute (string)
- "object": the value or related entity (string)
- "confidence": how confident you are in this fact, 0.0 to 1.0 (number)

Rules:
- Only extract concrete, factual information — not opinions or speculation.
- Normalise person names to their most complete form mentioned.
- Use short, clear predicates like "prefers", "works_at", "lives_in", \
  "is_friend_of", "has_pet", "likes", "dislikes", etc.
- If no facts can be extracted, return an empty array: []
- Return ONLY the JSON array, no other text.

Example output:
[
  {"subject": "Alice", "predicate": "prefers", "object": "dark roast coffee", "confidence": 0.9},
  {"subject": "Alice", "predicate": "works_at", "object": "Anthropic", "confidence": 0.85}
]
"""


class FactExtractor:
    """Extracts structured facts from conversation text using GPT-4o-mini.

    Parameters
    ----------
    api_key : str
        OpenAI API key.
    model : str
        Chat model to use for extraction.
    """

    def __init__(self, api_key: str, model: str = "gpt-4o-mini") -> None:
        from config import EXTRACTION_TIMEOUT_S
        self._client = openai.OpenAI(api_key=api_key, timeout=EXTRACTION_TIMEOUT_S)
        self._model = model

    def extract(
        self,
        conversation_text: str,
        person_context: str = "",
    ) -> List[FactRecord]:
        """Extract facts from a conversation transcript.

        Parameters
        ----------
        conversation_text : str
            The conversation to analyse.
        person_context : str, optional
            Additional context about people visible or mentioned
            (e.g. names from face recognition).

        Returns
        -------
        list[FactRecord]
            Extracted facts.  Returns an empty list on failure.
        """
        conversation_text = conversation_text.strip()
        if not conversation_text:
            return []

        user_content = conversation_text
        if person_context:
            user_content = (
                f"Context about people present: {person_context}\n\n"
                f"Conversation:\n{conversation_text}"
            )

        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
                temperature=0.1,
                max_tokens=1024,
            )

            raw = response.choices[0].message.content or "[]"
            return self._parse_facts(raw)

        except openai.OpenAIError:
            logger.exception("OpenAI fact extraction request failed")
            return []
        except Exception:
            logger.exception("Unexpected error during fact extraction")
            return []

    # ── internal helpers ──────────────────────────────────────────

    @staticmethod
    def _parse_facts(raw_json: str) -> List[FactRecord]:
        """Parse the model's JSON output into FactRecord objects.

        Tolerant of minor formatting issues.  Returns an empty list if
        parsing fails entirely.
        """
        # Strip markdown code fences if present.
        raw_json = raw_json.strip()
        if raw_json.startswith("```"):
            lines = raw_json.split("\n")
            # Remove first and last fence lines.
            lines = [l for l in lines if not l.strip().startswith("```")]
            raw_json = "\n".join(lines).strip()

        try:
            data = json.loads(raw_json)
        except json.JSONDecodeError:
            logger.warning("Failed to parse fact extraction JSON: %r", raw_json[:200])
            return []

        if not isinstance(data, list):
            logger.warning("Fact extraction returned non-list: %s", type(data).__name__)
            return []

        facts: List[FactRecord] = []
        for item in data:
            if not isinstance(item, dict):
                continue

            subject = str(item.get("subject", "")).strip()
            predicate = str(item.get("predicate", "")).strip()
            object_val = str(item.get("object", "")).strip()

            if not subject or not predicate or not object_val:
                continue

            confidence = 0.8
            try:
                confidence = float(item.get("confidence", 0.8))
                confidence = max(0.0, min(1.0, confidence))
            except (TypeError, ValueError):
                pass

            facts.append(
                FactRecord(
                    subject=subject,
                    predicate=predicate,
                    object_val=object_val,
                    confidence=confidence,
                )
            )

        logger.debug("Extracted %d facts from conversation", len(facts))
        return facts
