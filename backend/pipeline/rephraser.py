import json
import os
import re
from dataclasses import dataclass
from typing import List, Optional
from google import genai


_SYSTEM_INSTRUCTION = (
    "You are an academic editor rewriting AI-sounding paragraphs into plain, direct, "
    "human-written technical prose. Preserve 100% of facts, numbers, percentages, dates, "
    "app names, Arabic text, technical terms, and every citation exactly as written "
    "([N], (Author, Year), Author (Year)). "
    "Avoid em-dashes, generic transitions (Furthermore, Moreover, Additionally, Overall, "
    "In conclusion, It is worth noting), and buzzwords (delve, leverage, utilize, "
    "comprehensive, robust, seamless, pivotal, foster, enhance, streamline). "
    "Break overly symmetrical multi-clause sentences into direct statements and vary sentence length naturally."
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
    """Best-of-3 rephraser using the official google-genai Interactions API."""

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
    ) -> List[str]:
        target_words = len(text.split())
        extra = f"\nPrevious attempt note: {feedback}\n" if feedback else ""
        prompt = (
            f"Rewrite the paragraph below into {n} distinct natural human-authored variants. "
            f"Keep each variant around {target_words} words (+/-15%). "
            f"Return ONLY valid JSON matching: {{\"candidates\": [\"...\", \"...\", \"...\"]}}."
            f"{extra}\n\nParagraph:\n{text}"
        )

        interaction = self.client.interactions.create(
            model=self.model,
            input=prompt,
            system_instruction=_SYSTEM_INSTRUCTION,
            store=False,
        )
        self.usage.api_calls += 1

        usage_obj = getattr(interaction, "usage", None)
        if usage_obj is not None:
            self.usage.input_tokens += int(getattr(usage_obj, "total_input_tokens", 0) or getattr(usage_obj, "input_tokens", 0) or 0)
            self.usage.output_tokens += int(getattr(usage_obj, "total_output_tokens", 0) or getattr(usage_obj, "output_tokens", 0) or 0)

        out_text = getattr(interaction, "output_text", None) or ""
        if not out_text:
            return []
        try:
            return _parse_candidates(out_text)
        except Exception:
            return []
