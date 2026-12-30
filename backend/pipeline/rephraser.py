import json
import os
import re
import time
from dataclasses import dataclass
from typing import List, Optional
from google import genai


_SYSTEM_INSTRUCTION = (
    "You are a technical editor rewriting AI-sounding text so it passes strict AI detectors "
    "(like RoBERTa-based classifiers) while keeping 100% of the factual meaning. "
    "Rules:\n"
    "1. Preserve EVERY citation ([N], (Author, Year), Author (Year)), percentage, decimal, year, "
    "multi-digit number, app name, and Arabic term.\n"
    "2. Do NOT just swap synonyms while keeping the same sentence skeleton. Completely restructure "
    "sentence openings, clause order, and rhythm.\n"
    "3. Cut generic AI framing ('Today, most people...', 'The proposed app aims to...', "
    "'Having all these features...', 'It is important to note', 'Furthermore', 'Moreover', 'Overall').\n"
    "4. Avoid em-dashes and balanced 3-item parallel lists.\n"
    "5. Write plain, direct, slightly terse engineering/research prose—mix short 8–12 word statements "
    "with specific factual sentences."
)


@dataclass
class RephraseUsage:
    api_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


def _parse_candidates(raw_text: str) -> List[str]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    data = json.loads(cleaned)
    cands = data.get("candidates", [])
    if not isinstance(cands, list):
        return []
    return [str(c).strip() for c in cands if isinstance(c, str) and c.strip()]


class GeminiRephraser:
    """Best-of-N rephraser using the official google-genai Interactions API."""

    def __init__(self, model: str = "gemini-3.5-flash-lite", api_key: Optional[str] = None):
        key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise ValueError("GEMINI_API_KEY (or GOOGLE_API_KEY) is required for rephrasing.")
        self.model = model
        self.client = genai.Client(api_key=key)
        self.usage = RephraseUsage()

    def generate_candidates(
        self,
        text: str,
        n: int = 3,
        feedback: Optional[str] = None,
        model_override: Optional[str] = None,
    ) -> List[str]:
        target_words = len(text.split())
        extra = f"\nRetry guidance: {feedback}\n" if feedback else ""
        style_guide = (
            "Make the variants genuinely different in structure:\n"
            "- Variant 1: Terse, matter-of-fact engineering notes (short direct sentences, no intro fluff).\n"
            "- Variant 2: Active-voice ('We...') research prose starting sentences with the method, author, or metric.\n"
        )
        if n >= 3:
            style_guide += "- Variant 3: Inverted clause order—lead with the concrete limitation, result, or number.\n"

        prompt = (
            f"Rewrite the paragraph below into {n} structurally distinct human-authored variants. "
            f"Keep each variant around {target_words} words (+/-20%).\n"
            f"{style_guide}"
            f"Return ONLY valid JSON matching: {{\"candidates\": [...]}}."
            f"{extra}\n\nParagraph:\n{text}"
        )

        primary = model_override or self.model
        fallback_chain = []
        for m in (primary, "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"):
            if m not in fallback_chain:
                fallback_chain.append(m)

        interaction = None
        last_exc = None
        for idx, m in enumerate(fallback_chain):
            try:
                interaction = self.client.interactions.create(
                    model=m,
                    input=prompt,
                    system_instruction=_SYSTEM_INSTRUCTION,
                    store=False,
                )
                break
            except Exception as exc:
                msg = str(exc).lower()
                is_transient = any(
                    k in msg for k in ("503", "429", "service_unavailable", "high demand", "overloaded", "unavailable", "rate")
                )
                last_exc = exc
                if is_transient and idx < len(fallback_chain) - 1:
                    time.sleep(1.5)
                    continue
                raise

        if interaction is None and last_exc is not None:
            raise last_exc
        self.usage.api_calls += 1

        usage_obj = getattr(interaction, "usage", None)
        if usage_obj is not None:
            self.usage.input_tokens += int(
                getattr(usage_obj, "total_input_tokens", 0)
                or getattr(usage_obj, "input_tokens", 0)
                or 0
            )
            self.usage.output_tokens += int(
                getattr(usage_obj, "total_output_tokens", 0)
                or getattr(usage_obj, "output_tokens", 0)
                or 0
            )

        out_text = getattr(interaction, "output_text", None) or ""
        if not out_text:
            return []
        try:
            return _parse_candidates(out_text)
        except Exception:
            return []
