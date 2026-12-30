import os
import shutil
from dataclasses import asdict
from typing import Callable, Dict, List, Optional, Tuple

from .cache import ScoreCache, sha256_text
from .config import PipelineConfig
from .detector import AIDetectorSuite
from .docx_io import DocParagraph, apply_replacements, extract_paragraphs
from .guardrails import SemanticChecker, check_fact_lock
from .rephraser import GeminiRephraser


def _weighted_avg(items: List[dict], key: str) -> float:
    tw = sum(x["words"] for x in items)
    if tw == 0:
        return 0.0
    return round(sum(x[key] * x["words"] for x in items) / tw, 2)


class HumanizerPipeline:
    """Cache-first, guardrail-verified document humanization pipeline."""

    def __init__(self, config: Optional[PipelineConfig] = None, api_key: Optional[str] = None):
        self.config = config or PipelineConfig()
        self.api_key = api_key
        self.cache = ScoreCache(self.config.cache_path)
        self.detector = AIDetectorSuite(
            fakespot_model=self.config.fakespot_model,
            chatgpt_model=self.config.chatgpt_model,
            device=self.config.device,
            low_ram_mode=self.config.low_ram_mode,
            offline_hf=self.config.offline_hf,
        )
        self.semantic = SemanticChecker(
            model_id=self.config.e5_model,
            device=self.config.device,
            low_ram_mode=self.config.low_ram_mode,
            offline_hf=self.config.offline_hf,
        )
        self._rephraser: Optional[GeminiRephraser] = None

    def _get_rephraser(self) -> GeminiRephraser:
        if self._rephraser is None:
            self._rephraser = GeminiRephraser(
                model=self.config.gemini_model,
                api_key=self.api_key,
            )
        return self._rephraser

    def analyze(self, docx_path: str) -> dict:
        paras: List[DocParagraph] = extract_paragraphs(docx_path, min_words=self.config.min_words)
        uncached_indices: List[int] = []
        uncached_texts: List[str] = []
        scores: Dict[int, Tuple[float, float]] = {}

        for i, p in enumerate(paras):
            cached = self.cache.get(p.sha256)
            if cached is not None:
                scores[i] = cached
            else:
                uncached_indices.append(i)
                uncached_texts.append(p.text)

        if uncached_texts:
            new_scores = self.detector.score_many(uncached_texts)
            for idx, (f_s, c_s) in zip(uncached_indices, new_scores):
                scores[idx] = (f_s, c_s)
                self.cache.set(paras[idx].sha256, f_s, c_s)

        items = []
        for i, p in enumerate(paras):
            f_s, c_s = scores[i]
            items.append(
                {
                    "p_idx": p.p_idx,
                    "section": p.section,
                    "is_ref": p.is_ref,
                    "words": p.words,
                    "text": p.text,
                    "sha256": p.sha256,
                    "fakespot_pct": f_s,
                    "chatgpt_pct": c_s,
                }
            )

        body = [x for x in items if not x["is_ref"]]
        refs = [x for x in items if x["is_ref"]]
        flagged = [
            x
            for x in body
            if x["fakespot_pct"] >= self.config.para_threshold
            or x["chatgpt_pct"] >= self.config.para_threshold
        ]

        return {
            "docx_path": docx_path,
            "body_words": sum(x["words"] for x in body),
            "ref_words": sum(x["words"] for x in refs),
            "body_fakespot": _weighted_avg(body, "fakespot_pct"),
            "body_chatgpt": _weighted_avg(body, "chatgpt_pct"),
            "full_fakespot": _weighted_avg(items, "fakespot_pct"),
            "full_chatgpt": _weighted_avg(items, "chatgpt_pct"),
            "cache_hits": len(paras) - len(uncached_indices),
            "cache_misses": len(uncached_indices),
            "flagged_count": len(flagged),
            "flagged_words": sum(x["words"] for x in flagged),
            "paragraphs": items,
        }

    def humanize(
        self,
        docx_path: str,
        out_path: str,
        check_only: bool = False,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> dict:
        report = self.analyze(docx_path)
        items = report["paragraphs"]
        body = [x for x in items if not x["is_ref"]]

        before = {
            "body_fakespot": report["body_fakespot"],
            "body_chatgpt": report["body_chatgpt"],
            "full_fakespot": report["full_fakespot"],
            "full_chatgpt": report["full_chatgpt"],
        }

        if check_only or (
            report["body_fakespot"] <= self.config.target_score
            and report["body_chatgpt"] <= self.config.target_score
        ):
            if not check_only and os.path.abspath(docx_path) != os.path.abspath(out_path):
                shutil.copy2(docx_path, out_path)
            return {
                "status": "checked_only" if check_only else "already_below_target",
                "before": before,
                "after": before,
                "cache_hits": report["cache_hits"],
                "cache_misses": report["cache_misses"],
                "rewritten_count": 0,
                "api_usage": {"api_calls": 0, "input_tokens": 0, "output_tokens": 0},
                "out_path": None if check_only else out_path,
            }

        # Sort failing body paragraphs by worst impact: max(AI%) * words
        candidates_queue = [
            x
            for x in body
            if x["fakespot_pct"] >= self.config.para_threshold
            or x["chatgpt_pct"] >= self.config.para_threshold
        ]
        candidates_queue.sort(
            key=lambda x: max(x["fakespot_pct"], x["chatgpt_pct"]) * x["words"],
            reverse=True,
        )

        rephraser = self._get_rephraser()
        replacements: Dict[int, str] = {}
        rewritten_details = []

        for item in candidates_queue:
            cur_f = _weighted_avg(body, "fakespot_pct")
            cur_c = _weighted_avg(body, "chatgpt_pct")
            if cur_f <= self.config.target_score and cur_c <= self.config.target_score:
                break

            orig_text = item["text"]
            orig_max = max(item["fakespot_pct"], item["chatgpt_pct"])
            best_choice = None
            feedback = None

            for attempt in range(self.config.max_retries + 1):
                cands = rephraser.generate_candidates(orig_text, n=3, feedback=feedback)
                if not cands:
                    feedback = "Return valid JSON with 3 non-empty candidates."
                    continue

                fact_valid = []
                for c in cands:
                    ok, missing = check_fact_lock(orig_text, c)
                    if ok:
                        fact_valid.append(c)

                if not fact_valid:
                    feedback = "Preserve every number, percentage, year, and citation exactly."
                    continue

                sims = self.semantic.similarities(orig_text, fact_valid)
                sem_valid = [
                    (c, s) for c, s in zip(fact_valid, sims) if s >= self.config.min_cosine_sim
                ]
                if not sem_valid:
                    feedback = "Stay closer to the original meaning without adding or dropping ideas."
                    continue

                det_scores = self.detector.score_many([c for c, _ in sem_valid])
                scored = [
                    (c, s, f_s, c_s, max(f_s, c_s))
                    for (c, s), (f_s, c_s) in zip(sem_valid, det_scores)
                ]
                scored.sort(key=lambda t: t[4])
                top = scored[0]

                if best_choice is None or top[4] < best_choice[4]:
                    best_choice = top

                if top[2] < self.config.para_threshold and top[3] < self.config.para_threshold:
                    break
                feedback = "Use shorter, plainer, less symmetrical sentences."

            if best_choice is not None and best_choice[4] < orig_max:
                new_text, sim, new_f, new_c, _ = best_choice
                new_words = len(new_text.split())
                item["text"] = new_text
                item["words"] = new_words
                item["fakespot_pct"] = new_f
                item["chatgpt_pct"] = new_c
                item["sha256"] = sha256_text(new_text)
                self.cache.set(item["sha256"], new_f, new_c)
                replacements[item["p_idx"]] = new_text
                rewritten_details.append(
                    {
                        "p_idx": item["p_idx"],
                        "section": item["section"],
                        "cosine_sim": sim,
                        "new_fakespot": new_f,
                        "new_chatgpt": new_c,
                    }
                )
                if progress_cb:
                    progress_cb(
                        f"p_idx={item['p_idx']} ({item['section'][:24]}): "
                        f"fakespot={new_f:.1f}%, chatgpt={new_c:.1f}%, sim={sim:.3f}"
                    )

        apply_replacements(docx_path, out_path, replacements)

        after = {
            "body_fakespot": _weighted_avg(body, "fakespot_pct"),
            "body_chatgpt": _weighted_avg(body, "chatgpt_pct"),
            "full_fakespot": _weighted_avg(items, "fakespot_pct"),
            "full_chatgpt": _weighted_avg(items, "chatgpt_pct"),
        }

        return {
            "status": "completed",
            "before": before,
            "after": after,
            "cache_hits": report["cache_hits"],
            "cache_misses": report["cache_misses"],
            "rewritten_count": len(replacements),
            "rewritten_details": rewritten_details,
            "api_usage": asdict(rephraser.usage),
            "out_path": out_path,
        }

    def close(self) -> None:
        self.cache.close()
