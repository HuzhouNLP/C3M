"""Frozen protocol constants for the official195 main experiment v3.0."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MainExperimentConfig:
    question_count: int = 195
    horizons: tuple[str, ...] = ("32k", "64k", "128k")
    max_entries: int = 36
    leaf_capacity: int = 6
    max_active_text_tokens: int = 6144
    max_active_index_bytes: int = 393_216
    relation_link_budget_bytes: int = 12_288
    page_beam: int = 3
    max_raw_nodes: int = 12
    max_summaries: int = 6
    max_images: int = 8
    max_text_tokens: int = 12_000
    embedding_dimension: int = 256
    writer_max_completion_tokens: int = 2048
    answer_max_completion_tokens: int = 1024
    judge_max_completion_tokens: int = 1024
    repetitions: int = 1

    methods: tuple[str, ...] = (
        "full-history-direct-vlm",
        "resum-mm",
        "c3m-prospective-index",
        "memrefine-index",
        "moviechat-inspired-index",
        "versioned-c3m",
    )


CONFIG = MainExperimentConfig()

HORIZON_FILES = {h: f"dataset_{h}.json" for h in CONFIG.horizons}


def validate_config() -> None:
    assert CONFIG.question_count == 195
    assert CONFIG.horizons == ("32k", "64k", "128k")
    assert CONFIG.max_entries == 36 and CONFIG.leaf_capacity == 6
    assert CONFIG.relation_link_budget_bytes * 32 == CONFIG.max_active_index_bytes
    assert CONFIG.repetitions == 1
