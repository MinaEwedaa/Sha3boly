from dataclasses import dataclass


@dataclass
class PipelineConfig:
    """Configuration for the document humanization and AI-detection pipeline."""

    target_score: float = 18.0
    para_threshold: float = 20.0
    gemini_model: str = "gemini-3.5-flash-lite"
    min_cosine_sim: float = 0.86
    max_retries: int = 2
    device: str = "auto"
    low_ram_mode: bool = False
    fakespot_only: bool = False
    cache_path: str = "pipeline_cache.sqlite"
    offline_hf: bool = False
    min_words: int = 12
    fakespot_model: str = "fakespot-ai/roberta-base-ai-text-detection-v1"
    chatgpt_model: str = "Hello-SimpleAI/chatgpt-detector-roberta"
    e5_model: str = "intfloat/multilingual-e5-base"
