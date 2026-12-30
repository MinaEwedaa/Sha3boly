import argparse
import json
import os
from dotenv import load_dotenv

from pipeline import HumanizerPipeline, PipelineConfig


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="Cache-first DOCX AI-detection & humanizer CLI")
    parser.add_argument("--docx", required=True, help="Input .docx path")
    parser.add_argument("--out", default=None, help="Output .docx path (required unless --check-only)")
    parser.add_argument("--target", type=float, default=18.0, help="Target body AI%% to stop early (default: 18.0)")
    parser.add_argument("--para-threshold", type=float, default=20.0, help="Paragraph threshold %% (default: 20.0)")
    parser.add_argument("--model", default="gemini-3.5-flash-lite", help="Gemini model ID")
    parser.add_argument("--min-sim", type=float, default=0.86, help="Minimum e5-base cosine similarity")
    parser.add_argument("--max-retries", type=int, default=2, help="Max retries per paragraph")
    parser.add_argument("--cache", default="pipeline_cache.sqlite", help="SQLite cache file path")
    parser.add_argument("--low-ram", action="store_true", help="Sequential model loading for low-RAM CPUs")
    parser.add_argument("--fakespot-only", action="store_true", help="Run Fakespot detector only (2x faster)")
    parser.add_argument("--offline-hf", action="store_true", help="Use locally cached Hugging Face models only")
    parser.add_argument("--check-only", action="store_true", help="Only score the document without calling Gemini")
    parser.add_argument("--report-json", default=None, help="Optional path to save JSON report")
    args = parser.parse_args()

    if not args.check_only and not args.out:
        base, ext = os.path.splitext(args.docx)
        args.out = f"{base}_humanized{ext}"

    cfg = PipelineConfig(
        target_score=args.target,
        para_threshold=args.para_threshold,
        gemini_model=args.model,
        min_cosine_sim=args.min_sim,
        max_retries=args.max_retries,
        low_ram_mode=args.low_ram,
        fakespot_only=args.fakespot_only,
        cache_path=args.cache,
        offline_hf=args.offline_hf,
    )

    pipe = HumanizerPipeline(cfg)
    try:
        res = pipe.humanize(
            docx_path=args.docx,
            out_path=args.out or args.docx,
            check_only=args.check_only,
            progress_cb=lambda msg: print(f"  [rephrased] {msg}"),
        )
    finally:
        pipe.close()

    print("\n=== PIPELINE SUMMARY ===")
    print(f"Status:       {res['status']}")
    print(f"Cache:        {res['cache_hits']} hits / {res['cache_misses']} misses")
    print(f"Before Body:  fakespot={res['before']['body_fakespot']:.2f}% | chatgpt={res['before']['body_chatgpt']:.2f}%")
    print(f"After  Body:  fakespot={res['after']['body_fakespot']:.2f}% | chatgpt={res['after']['body_chatgpt']:.2f}%")
    print(f"Rewritten:    {res['rewritten_count']} paragraphs")
    u = res["api_usage"]
    print(f"Gemini Usage: {u['api_calls']} calls | in={u['input_tokens']} tok | out={u['output_tokens']} tok")
    if res.get("out_path"):
        print(f"Output DOCX:  {res['out_path']}")

    if args.report_json:
        with open(args.report_json, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
