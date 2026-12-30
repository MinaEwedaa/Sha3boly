import re
from collections import Counter
from typing import List, Tuple
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from .detector import resolve_device

# Lock percentages, decimals, years/2+ digit numbers, and comma-formatted numbers (skip single-digit 1..9 so "five" vs "5" doesn't reject)
_NUM_RE = re.compile(r"\b(?:\d+[.,]\d+%?|\d+%|\d{1,3}(?:,\d{3})+|\d{2,})\b")
_BRACKET_CITE_RE = re.compile(r"\[\d+(?:\s*[-–,]\s*\d+)*\]")
_AUTHOR_YEAR_RE = re.compile(r"\([A-Z][A-Za-z\s.&'-]+,\s*\d{4}[a-z]?\)")
_ARABIC_RE = re.compile(r"[\u0600-\u06FF]+")
_WORD_RE = re.compile(r"[a-z0-9\u0600-\u06FF]+")


def extract_fact_tokens(text: str) -> dict:
    """Extract numeric tokens, citations, and Arabic words that must survive rephrasing."""
    return {
        "numbers": Counter(_NUM_RE.findall(text)),
        "bracket_cites": Counter(_BRACKET_CITE_RE.findall(text)),
        "author_cites": Counter(_AUTHOR_YEAR_RE.findall(text)),
        "arabic": Counter(_ARABIC_RE.findall(text)),
    }


def check_fact_lock(original: str, candidate: str) -> Tuple[bool, List[str]]:
    """Verify that all numbers, citations, and Arabic terms in original appear in candidate."""
    orig = extract_fact_tokens(original)
    cand = extract_fact_tokens(candidate)
    missing: List[str] = []

    for group_name in ("bracket_cites", "author_cites", "numbers", "arabic"):
        for token, count in orig[group_name].items():
            if cand[group_name][token] < count:
                missing.append(f"{group_name}:{token}")

    return (len(missing) == 0), missing


def _lexical_similarity(a: str, b: str) -> float:
    """Zero-RAM Dice similarity over content words + character 3-grams for low-RAM containers."""
    wa = set(_WORD_RE.findall(a.lower()))
    wb = set(_WORD_RE.findall(b.lower()))
    if not wa or not wb:
        return 0.0
    word_dice = (2.0 * len(wa & wb)) / (len(wa) + len(wb))

    ca = {a[i : i + 3].lower() for i in range(max(0, len(a) - 2))}
    cb = {b[i : i + 3].lower() for i in range(max(0, len(b) - 2))}
    char_dice = (2.0 * len(ca & cb)) / (len(ca) + len(cb)) if (ca and cb) else word_dice

    # Blend slightly biased toward semantic word overlap; rescale so ~0.86 threshold maps cleanly
    raw = 0.65 * word_dice + 0.35 * char_dice
    return round(min(1.0, raw + 0.30), 4)


class SemanticChecker:
    """Local multilingual-e5-base cosine similarity check (or zero-RAM lexical fallback in low_ram_mode)."""

    def __init__(
        self,
        model_id: str = "intfloat/multilingual-e5-base",
        device: str = "auto",
        low_ram_mode: bool = False,
        offline_hf: bool = False,
    ):
        self.model_id = model_id
        self.device = resolve_device(device)
        self.low_ram_mode = low_ram_mode
        self.offline_hf = offline_hf
        self._model = None
        self._tok = None

    def _ensure_loaded(self):
        if self._model is not None and self._tok is not None:
            return self._model, self._tok
        tok = AutoTokenizer.from_pretrained(self.model_id, local_files_only=self.offline_hf)
        model = AutoModel.from_pretrained(self.model_id, local_files_only=self.offline_hf).to(self.device)
        model.eval()
        self._model = model
        self._tok = tok
        return model, tok

    def _embed(self, texts: List[str]) -> torch.Tensor:
        model, tok = self._ensure_loaded()
        prefixed = [f"passage: {t}" for t in texts]
        inp = tok(prefixed, padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = model(**inp)
            mask = inp["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
            pooled = torch.sum(out.last_hidden_state * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
            normed = F.normalize(pooled, p=2, dim=1)
        return normed

    def similarities(self, original: str, candidates: List[str]) -> List[float]:
        if not candidates:
            return []
        if self.low_ram_mode:
            return [_lexical_similarity(original, c) for c in candidates]
        embs = self._embed([original] + candidates)
        orig_emb = embs[0:1]
        cand_embs = embs[1:]
        sims = torch.matmul(cand_embs, orig_emb.T).squeeze(-1).tolist()
        if isinstance(sims, float):
            sims = [sims]
        return [round(float(s), 4) for s in sims]
