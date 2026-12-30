import gc
import os
import time
from typing import Callable, Dict, List, Optional, Tuple
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def resolve_device(device_pref: str) -> str:
    if device_pref == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_pref


def _configure_cpu_threads() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    try:
        torch.set_num_threads(1)
    except Exception:
        pass


def _find_ai_idx(model) -> int:
    for k, v in model.config.id2label.items():
        if any(x in str(v).lower() for x in ("ai", "chatgpt", "fake", "generated", "machine")):
            return int(k)
    for k, v in model.config.id2label.items():
        if any(x in str(v).lower() for x in ("human", "real")):
            other = [int(idx) for idx in model.config.id2label.keys() if int(idx) != int(k)]
            if other:
                return other[0]
    raise ValueError(f"Cannot resolve AI label index from {model.config.id2label}")


def _score_single(text: str, model, tok, ai_idx: int, device: str) -> float:
    words = text.split()
    if not words:
        return 0.0
    chunks = [" ".join(words[i : i + 320]) for i in range(0, len(words), 320)]
    ws = 0.0
    tot = 0
    for ch in chunks:
        inp = tok(ch, return_tensors="pt", truncation=True, max_length=512).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(**inp).logits, dim=-1).squeeze(0)
        w = max(1, len(ch.split()))
        ws += float(probs[ai_idx].item()) * w
        tot += w
    return round((ws / tot) * 100.0, 2) if tot else 0.0


class AIDetectorSuite:
    """Runs local RoBERTa AI detectors with optional low-RAM sequential loading."""

    def __init__(
        self,
        fakespot_model: str,
        chatgpt_model: str,
        device: str = "auto",
        low_ram_mode: bool = False,
        offline_hf: bool = False,
    ):
        self.fakespot_model_id = fakespot_model
        self.chatgpt_model_id = chatgpt_model
        self.device = resolve_device(device)
        if self.device == "cpu":
            _configure_cpu_threads()
        self.low_ram_mode = low_ram_mode
        self.offline_hf = offline_hf
        self._loaded: Dict[str, Tuple[object, object, int]] = {}

    def _load(self, key: str, model_id: str):
        if key in self._loaded:
            return self._loaded[key]
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=self.offline_hf)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_id, local_files_only=self.offline_hf
        ).to(self.device)
        model.eval()
        ai_idx = _find_ai_idx(model)
        if not self.low_ram_mode:
            self._loaded[key] = (model, tok, ai_idx)
        return model, tok, ai_idx

    def _unload_temp(self, key: str, model) -> None:
        if self.low_ram_mode and key not in self._loaded:
            del model
            gc.collect()
            if self.device == "cuda":
                torch.cuda.empty_cache()

    def _score_batch(
        self,
        key: str,
        model_id: str,
        texts: List[str],
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> List[float]:
        if progress_cb:
            progress_cb(f"Loading {key} model on {self.device}...")
        model, tok, ai_idx = self._load(key, model_id)
        total = len(texts)
        scores: List[float] = []
        for idx, txt in enumerate(texts, start=1):
            scores.append(_score_single(txt, model, tok, ai_idx, self.device))
            if self.device == "cpu":
                time.sleep(0)
            if progress_cb and (idx % 15 == 0 or idx == total):
                progress_cb(f"Scoring {key}: {idx}/{total} paragraphs...")
        self._unload_temp(key, model)
        return scores

    def score_many(
        self,
        texts: List[str],
        fakespot_only: bool = False,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> List[Tuple[float, float]]:
        """Score a list of texts -> list of (fakespot_pct, chatgpt_pct)."""
        if not texts:
            return []

        f_scores = self._score_batch("fakespot", self.fakespot_model_id, texts, progress_cb)
        if fakespot_only:
            c_scores = [0.0] * len(texts)
        else:
            c_scores = self._score_batch("chatgpt", self.chatgpt_model_id, texts, progress_cb)

        return list(zip(f_scores, c_scores))

    def score_one(self, text: str, fakespot_only: bool = False) -> Tuple[float, float]:
        return self.score_many([text], fakespot_only=fakespot_only)[0]
