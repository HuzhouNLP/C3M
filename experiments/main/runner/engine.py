"""Official195 Qwen main-table rerun with a fixed GPT-5.6-Sol judge."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RUNTIME = HERE / "runtime"
# Never silently mix editable legacy modules into the copied runtime.
for name in ("c3m", "data", "llm_judge", "parse_utils", "judge_prompts"):
    loaded = sys.modules.get(name)
    if loaded and getattr(loaded, "__file__", None) and not Path(loaded.__file__).resolve().is_relative_to(RUNTIME):
        raise RuntimeError(f"{name} already imported outside the frozen runtime")
sys.path.insert(0, str(RUNTIME))
if not __package__:
    sys.path.insert(0, str(HERE.parent))
    __package__ = "runner"

from .protocol.config import CONFIG
from .model_routing import (ModelPlan, QWEN_MAIN_TABLE_BASE_URL,
    QWEN_MAIN_TABLE_DISPLAY_NAME, QWEN_MAIN_TABLE_MODEL, build_plan)
from . import renderers
from . import cdrs
from c3m.api import (BailianEmbeddingClient, BailianEmbeddingConfig,
    CachedPoixeChat, ChatInput, EmbeddingInput, ConcurrencyConfig)
from c3m.baselines import (BaselineConfig, DecisionEngine, PolicyContext,
    build_resum_indexes, build_moviechat_index, build_memrefine_index, build_c3m_index)
from c3m.baselines.common import DEFAULT_WRITER_MAX_COMPLETION_TOKENS
from c3m.cache import SQLiteCache, canonical_digest
from c3m.data import EpisodeBundle, build_raw_episode
from c3m.data.adapter import adapt_item, assert_query_free
from c3m.data.manifest import load_official_subset, load_official_question_ids, write_json_atomic
from c3m.data.raw_nodes import RAW_NODE_SCHEMA_VERSION
from c3m.events import JsonlEventLogger
from c3m.index import IndexConfig, IndexSnapshot, FetchConfig, RetrievalResult, route_and_fetch
from c3m.versioned_c3m import (VersionedC3MConfig, build_versioned_c3m_index,
    route_and_fetch_versioned_c3m, validate_versioned_c3m_snapshot)
from c3m.secrets import load_platform_keys
from parse_utils import normalize_for_judge
from judge_prompts import build_judge_prompt, get_task_key
from llm_judge import _parse_judge_response, JudgeResponseParseError

PROTOCOL = "c3m-main"
METHODS = ("resum-mm", "moviechat-inspired-index", "memrefine-index",
           "cdrs-adapted", "c3m-prospective-index")
METHOD_LABELS = {
    "resum-mm": "ReSum",
    "moviechat-inspired-index": "MovieChat",
    "memrefine-index": "MemRefine",
    "cdrs-adapted": "CDRs",
    "c3m-prospective-index": "C3M (Ours)",
}
EXECUTION_BUILD_METHODS = frozenset({"resum-mm", "memrefine-index", "c3m-prospective-index"})
EXECUTION_RETRIEVE_METHODS = frozenset({"cdrs-adapted"})
TYPES = {"IE": "information_extraction", "MSR": "multi_session_reasoning",
         "TR": "temporal_reasoning", "KU": "knowledge_update", "AR": "answer_refusal"}
TYPE_COUNTS = dict(zip(TYPES.values(), (61, 35, 48, 29, 22)))
BASELINE = BaselineConfig(
    index=IndexConfig(max_entries=36, leaf_capacity=6, max_active_text_tokens=6144,
                      max_active_index_bytes=393216, embedding_dimension=256),
    moviechat_short_buffer=8, resum_summary_entries=8, c3m_top_k=3,
    memrefine_max_decisions=32, decision_max_images=4, route_text_max_characters=360,
    decision_context_max_characters=2800, decision_parse_attempts=3)
FETCH = FetchConfig(page_beam=3, max_raw_nodes=12, max_summaries=6,
                   max_images=8, max_text_tokens=12000)
VERSIONED = VersionedC3MConfig(max_relation_edges_per_entry=2, relation_link_budget_bytes=12288)
PHASES = ("prepare", "embed", "build", "retrieve", "answer", "judge")
DEFAULT_DATASET_ROOT = Path("/path/to/dataset")
DEFAULT_EMBEDDING_SOURCE_ROOT = None

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def source_hashes():
    return {str(p.relative_to(HERE)): file_hash(p) for p in sorted(HERE.rglob("*.py"))
            if "__pycache__" not in p.parts and "artifacts" not in p.parts}

def select(raw, allowed):
    values = tuple(allowed) if raw == "all" else tuple(x.strip().lower() for x in raw.split(","))
    if not values or len(set(values)) != len(values) or any(v not in allowed for v in values):
        raise ValueError("unknown or duplicate selection")
    return values

def load_bundles(root, horizon):
    ids = load_official_question_ids(root / "agent_subset_195.json")
    if len(ids) != 195:
        raise RuntimeError("expected exactly 195 official IDs")
    out = []
    for item in load_official_subset(root, horizon):
        clean, private = adapt_item(item, dataset_root=root, horizon=horizon,
                                   namespace=RAW_NODE_SCHEMA_VERSION)
        out.append(EpisodeBundle(build_raw_episode(clean), private, item))
    if tuple(b.private_manifest.question_id for b in out) != ids:
        raise RuntimeError("official195 order mismatch")
    if Counter(str(b.private_manifest.question_type) for b in out) != Counter(TYPE_COUNTS):
        raise RuntimeError("official195 type distribution changed")
    for b in out:
        assert_query_free(b.raw_episode.to_dict())
    return tuple(out)

def input_audit(bundles):
    return {
        "question_ids": [b.private_manifest.question_id for b in bundles],
        "raw_sha256": canonical_digest([b.raw_episode.to_dict() for b in bundles]),
        "private_sha256": canonical_digest([b.private_manifest.to_private_dict() for b in bundles]),
        "question_count": len(bundles),
        "node_count": sum(len(b.raw_episode.nodes) for b in bundles),
        "image_occurrences": sum(len(n.media_occurrence_refs) for b in bundles for n in b.raw_episode.nodes),
    }

def immutable(path, value):
    if Path(path).exists():
        if read(path) != json.loads(json.dumps(value)):
            raise RuntimeError(f"frozen content changed: {path}")
    else:
        write_json_atomic(path, value, private=True)

def freeze(root, dataset, audit, horizon, models, embedding_source_root):
    value = {
        "protocol": PROTOCOL, "horizon": horizon, "question_ids": audit["question_ids"],
        "input": audit, "selector_sha256": file_hash(dataset / "agent_subset_195.json"),
        "dataset_sha256": file_hash(dataset / f"dataset_{horizon}.json"),
        "config": asdict(CONFIG), "baseline": BASELINE.to_dict(), "fetch": FETCH.to_dict(),
        "versioned": VERSIONED.to_dict(), "method_order": METHODS, "trials": 1,
        "models": {**models.to_dict(), "encoder": "qwen3-vl-embedding"},
        "transport": {"temperature": None, "writer_tokens": 2048,
                      "answer_tokens": 1024, "judge_tokens": 1024,
                      "execution_streaming": models.execution.key_label == "bailian",
                      "stream_protocol": ("sse-reassembled"
                                          if models.execution.key_label == "bailian"
                                          else "ordinary")},
        "sources": source_hashes(),
        "cdrs": asdict(cdrs.CONFIG),
        "input_reuse": {
            "embedding_source_root": str(embedding_source_root) if embedding_source_root else None,
            "allowed_artifacts": ["embeddings"],
            "model_dependent_artifact_reuse": False,
        },
    }
    digest = canonical_digest(value)
    immutable(root / "run_config.private.json", {**value, "sha256": digest})
    return digest

class Artifacts:
    """Per-question atomic checkpoints with configuration and dependency digests."""
    def __init__(self, root, config_hash):
        self.root, self.config_hash = Path(root), config_hash

    def save(self, relative, data, dependency):
        path = self.root / relative
        value = {"protocol": PROTOCOL, "config_sha256": self.config_hash,
                 "dependency_sha256": dependency, "data_sha256": canonical_digest(data), "data": data}
        immutable(path, value)
        return value

    def load(self, relative, dependency):
        path = self.root / relative
        if not path.exists():
            return None
        v = read(path)
        if (v.get("protocol") != PROTOCOL or v.get("config_sha256") != self.config_hash
            or v.get("dependency_sha256") != dependency
            or v.get("data_sha256") != canonical_digest(v.get("data"))):
            raise RuntimeError(f"checkpoint mismatch: {path}")
        return v["data"]


class ReadOnlyEmbeddingSource:
    """Read and re-envelope only model-independent, previously verified vectors."""

    def __init__(self, root):
        self.root = Path(root)

    def load(self, relative, dependency):
        rel = Path(relative)
        if rel.is_absolute() or ".." in rel.parts or rel.parts[:1] != ("embeddings",):
            raise ValueError("embedding reuse may read only an embeddings checkpoint")
        source = self.root / rel
        if not source.exists():
            return None
        value = read(source)
        if (not isinstance(value, dict) or value.get("dependency_sha256") != dependency
                or canonical_digest(value.get("data")) != value.get("data_sha256")):
            raise RuntimeError(f"invalid reusable embedding checkpoint: {source}")
        return value["data"]

def run_jobs(jobs, workers, fn, logger, stage):
    failures = []
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(jobs) or 1))) as pool:
        futures = {pool.submit(fn, job): job[0] for job in jobs}
        for future in as_completed(futures):
            ref = futures[future]
            try:
                future.result()
                logger.emit({"event": "episode_completed", "stage": stage, "request_id": ref})
            except Exception as error:
                failures.append((ref, type(error).__name__))
                logger.emit({"event": "episode_failed", "stage": stage, "request_id": ref,
                             "error_type": type(error).__name__,
                             "resumable": True})
    if failures:
        raise RuntimeError(f"{stage}: {len(failures)} missing checkpoint(s); first={failures[0]}")

def concurrency(n):
    return ConcurrencyConfig(concurrency=n, min_concurrency=min(2, n), hard_cap=256,
        max_attempts=4, max_backoff_seconds=60, recovery_successes=32)

def chat_client(keys, cache, conc, logger, stage, models):
    route = models.for_phase(stage)
    return CachedPoixeChat(
        model=route.model,
        fallback_model=route.fallback_model,
        base_url=route.base_url,
        alternate_base_url=route.alternate_base_url,
        fallback_on_retryable_errors=route.fallback_on_retryable_errors,
        api_key=(keys.poixe if stage == "judge" else os.environ.get("C3M_EXECUTION_API_KEY", "")),
        cache=cache,
        event_sink=logger.emit,
        timeout_seconds=120 if stage == "build" else 300,
        single_request_concurrency=conc,
        # The execution route is Qwen/Bailian; GPT judge remains on its own
        # fixed route and only streams when its judge request asks for it.
        force_stream=(route.key_label == "bailian"),
        retry_route_policy=route.retry_route_policy,
    )

def prepare(store, bundles, audit):
    store.save("raw_nodes.json", [b.raw_episode.to_dict() for b in bundles], audit["raw_sha256"])
    store.save("manifest.private.json", [b.private_manifest.to_private_dict() for b in bundles],
               audit["private_sha256"])

def validate_vector(vector):
    if len(vector) != CONFIG.embedding_dimension or not all(math.isfinite(float(v)) for v in vector):
        raise RuntimeError("invalid embedding dimension/numeric values")
    if sum(float(v) ** 2 for v in vector) <= 0:
        raise RuntimeError("zero embedding")

def embedding_records(bundles):
    for b in bundles:
        for n in b.raw_episode.nodes:
            yield n.node_id, {
                "node": n.to_dict(),
                "media_sha256": [b.private_manifest.media_by_occurrence[r].raw_sha256
                                 for r in n.media_occurrence_refs],
            }, b, n
    for b in bundles:
        yield b.raw_episode.episode_ref, {"question": b.private_manifest.question}, b, None

def vectors(store, bundles, client=None, conc=None, batch_size=128, logger=None, embedding_source=None):
    records = list(embedding_records(bundles))
    results, missing = {}, []
    embed_config = asdict(BailianEmbeddingConfig(dimension=256))
    for ref, source, b, n in records:
        dep = canonical_digest({"input": source, "encoder": embed_config})
        value = store.load(f"embeddings/{ref}.json", dep)
        if value is None and embedding_source is not None:
            value = embedding_source.load(f"embeddings/{ref}.json", dep)
            if value is not None:
                # Re-envelope the checked vector under this Qwen run's own
                # frozen configuration; never point later stages at v4 files.
                store.save(f"embeddings/{ref}.json", value, dep)
        if value is None:
            missing.append((ref, dep, b, n))
        else:
            validate_vector(value["vector"])
            results[ref] = tuple(value["vector"])
    if missing and client is None:
        raise RuntimeError(f"missing {len(missing)} embeddings; run embed first")
    for start in range(0, len(missing), batch_size):
        batch = missing[start:start+batch_size]
        jobs = []
        for ref, dep, b, n in batch:
            jobs.append(EmbeddingInput(request_id=ref, text=n.text if n else b.private_manifest.question,
                image_payloads=tuple(b.private_manifest.resolve_media_bytes(r) for r in n.media_occurrence_refs) if n else (),
                input_type="document" if n else "query"))
        returned = {r.request_id: r for r in client.embed_many(jobs, concurrency=conc)}
        if set(returned) != {j.request_id for j in jobs}:
            raise RuntimeError("embedding response coverage mismatch")
        for ref, dep, b, n in batch:
            result = returned[ref]
            validate_vector(result.vector)
            store.save(f"embeddings/{ref}.json", {"vector": list(result.vector)}, dep)
            results[ref] = tuple(result.vector)
        if logger:
            logger.emit({"event": "embeddings_completed", "completed": len(results), "total": len(records)})
    return results

def context(b, v):
    # No private manifest or final question is passed to any writer.
    return PolicyContext(b.raw_episode, {n.node_id: v[n.node_id] for n in b.raw_episode.nodes},
                         b.private_manifest.resolve_media_bytes)

def index_dep(b, v, method, models):
    value = {"raw": b.raw_episode.to_dict(),
             "vectors": {n.node_id: v[n.node_id] for n in b.raw_episode.nodes}}
    if method in EXECUTION_BUILD_METHODS:
        value["execution_model"] = models.execution.identity()
    return canonical_digest(value)

def valid_snapshot(value, b, method):
    snap = IndexSnapshot.from_dict(value)
    snap.validate()
    if snap.method != method or snap.episode_ref != b.raw_episode.episode_ref or snap.config != BASELINE.index:
        raise RuntimeError("snapshot method/input/budget mismatch")
    allowed = {n.node_id for n in b.raw_episode.nodes}
    if any(not set(e.member_node_ids) <= allowed for e in snap.entries):
        raise RuntimeError("snapshot refers outside its history")
    if method == "versioned-c3m":
        validate_versioned_c3m_snapshot(snap, versioned_config=VERSIONED)
    if method == cdrs.METHOD:
        cdrs.validate(snap)
    return snap

def build(store, bundles, method, v, chat, conc, workers, logger, models):
    def one(job):
        ref, b = job
        dep = index_dep(b, v, method, models)
        path = f"indexes/{method}/{ref}.json"
        prior = store.load(path, dep)
        if prior is not None:
            valid_snapshot(prior, b, method)
            return
        ctx = context(b, v)
        decisions = None
        if method in EXECUTION_BUILD_METHODS:
            if chat is None:
                raise RuntimeError(f"{method} build requires the execution-model client")
            decisions = DecisionEngine(chat, parse_attempts=3, temperature=None)
        if method == cdrs.METHOD:
            snap = cdrs.build(ctx, BASELINE.index)
        elif method == "moviechat-inspired-index":
            snap = build_moviechat_index(ctx, config=BASELINE)
        elif method == "resum-mm":
            # Avoid nested independent 128-request gates across episodes.
            snap = build_resum_indexes((ctx,), config=BASELINE, decisions=decisions,
                                      concurrency=concurrency(1))[0]
        elif method == "c3m-prospective-index":
            snap = build_c3m_index(ctx, config=BASELINE, decisions=decisions)
        elif method == "memrefine-index":
            snap = build_memrefine_index(ctx, config=BASELINE, decisions=decisions)
        elif method == "versioned-c3m":
            snap = build_versioned_c3m_index(ctx, config=BASELINE, decisions=decisions, versioned_config=VERSIONED)
        else:
            raise ValueError(method)
        value = snap.to_dict()
        valid_snapshot(value, b, method)
        store.save(path, value, dep)
    run_jobs([(b.raw_episode.episode_ref, b) for b in bundles], workers, one, logger, f"build/{method}")

def shared_postprocess(b, method, payload, ctx, v):
    """Apply the same public evidence ordering/prompt selection after method retrieval."""
    state = method != "versioned-c3m" and renderers.is_state_update_query(str(b.private_manifest.question))
    if state:
        payload["evidence"] = renderers.shared_rank_evidence(b, payload["evidence"],
            query_vector=v[b.raw_episode.episode_ref], node_vectors=ctx.node_vectors)
    return state


def retrieve_one(store, b, method, v, chat=None, models=None):
    if models is None:
        raise ValueError("retrieve requires the frozen model plan")
    dep_index = index_dep(b, v, method, models)
    snapshot_data = store.load(f"indexes/{method}/{b.raw_episode.episode_ref}.json", dep_index)
    if snapshot_data is None:
        raise RuntimeError("missing index; run build first")
    dep_value = {"index": snapshot_data, "query": b.private_manifest.question,
                 "query_vector": v[b.raw_episode.episode_ref], "fetch": FETCH.to_dict()}
    if method in EXECUTION_RETRIEVE_METHODS:
        dep_value["execution_model"] = models.execution.identity()
    dep = canonical_digest(dep_value)
    path = f"retrieval/{method}/{b.private_manifest.question_id}.json"
    prior = store.load(path, dep)
    if prior is not None:
        return prior
    snap = valid_snapshot(snapshot_data, b, method)
    ctx = context(b, v)
    opts = dict(query_vector=v[b.raw_episode.episode_ref], nodes_by_id=ctx.nodes_by_id,
                node_vectors=ctx.node_vectors, config=FETCH)
    audit = None
    cdrs_audit = None
    if method == cdrs.METHOD:
        if chat is None:
            raise RuntimeError("CDRs retrieval requires the execution-model client")
        payload, cdrs_audit = cdrs.retrieve(snap, ctx, b.private_manifest.question,
                                         v[b.raw_episode.episode_ref], FETCH, chat)
        state = shared_postprocess(b, method, payload, ctx, v)
        found = {b.private_manifest.session_id_by_ref.get(s) for e in payload['evidence'] for s in e['session_refs']}
        gold = set(b.private_manifest.answer_session_ids)
        recall = len(found & gold)/len(gold) if gold else 0.0
        value = {'payload': payload, 'state_prompt': state,
                 'diagnostics': {**payload['usage'], 'route_hit': recall > 0,
                                  'supporting_session_recall': recall,
                                  'kept_raw_nodes': len(payload['evidence'])},
                 'cdrs_audit': cdrs_audit}
        store.save(path, value, dep)
        return value
    elif method == "versioned-c3m":
        result, audit = route_and_fetch_versioned_c3m(snap, versioned_config=VERSIONED,
            question=b.private_manifest.question, **opts)
        if not set(audit.candidate_node_ids) <= set(audit.standard_candidate_node_ids):
            raise RuntimeError("VERSIONED expanded standard candidates")
        if not set(audit.selected_node_ids) <= set(audit.candidate_node_ids):
            raise RuntimeError("VERSIONED selected outside candidate set")
    else:
        result = route_and_fetch(snap, **opts)
    payload = result.to_dict()
    state = shared_postprocess(b, method, payload, ctx, v)
    found = {b.private_manifest.session_id_by_ref.get(s) for e in result.evidence for s in e.session_refs}
    gold = set(b.private_manifest.answer_session_ids)
    recall = len(found & gold)/len(gold) if gold else 0.0
    value = {"payload": payload, "state_prompt": state,
             "diagnostics": {**dict(result.usage), "route_hit": recall > 0,
                             "supporting_session_recall": recall},
             "versioned_audit": audit.to_dict() if audit else None}
    store.save(path, value, dep)
    return value

def result_record(b, method):
    p = b.private_manifest
    return {"method": method, "question_id": p.question_id, "question": p.question,
            "reference_answer": p.answer, "question_type": p.question_type,
            "question_subtype": p.question_subtype, "old_answer": b.raw_item.get("old_answer", "")}

def answer_job(store, b, method, v, dataset, chat, models):
    if chat is None:
        raise RuntimeError("answer requires the execution-model client")
    record = result_record(b, method)
    if method == "full-history-direct-vlm":
        # Input digest avoids materializing images again for completed answers.
        dep = canonical_digest({"history": b.raw_item, "input": b.private_manifest.to_private_dict()})
        value = None
    else:
        value = retrieve_one(store, b, method, v, models=models)
        dep = canonical_digest({"retrieval": value, "question": b.private_manifest.question,
                                "execution_model": models.execution.identity()})
    path = f"answers/{method}/{b.private_manifest.question_id}.json"
    existing = store.load(path, dep)
    if existing is not None:
        return existing
    if method == "full-history-direct-vlm":
        messages = renderers.full_history_messages(b.raw_item, dataset_root=dataset)
        record["unbounded_reference"] = True
        record["full_history_usage"] = renderers.history_statistics(b.raw_item)
    else:
        if value["state_prompt"]:
            content = renderers.shared_state_answer_content(b, value["payload"]["evidence"])
        else:
            # Preserve the frozen VERSIONED/non-state answer renderer exactly.
            from types import SimpleNamespace
            evidence = [SimpleNamespace(**e) for e in value["payload"]["evidence"]]
            content = renderers.answer_content(b, SimpleNamespace(evidence=evidence))
        messages = ({"role": "system", "content": "You are a precise multimodal long-term-memory answerer."},
                    {"role": "user", "content": content})
        record["retrieval"] = value["diagnostics"]
    r = chat.complete_one(ChatInput(request_id=f"answer_{method}_{b.private_manifest.question_id}",
        messages=tuple(messages), max_tokens=1024, temperature=None, streamed=True), stage=f"answer/{method}")
    record.update(prediction=r.text, parsed_output=r.text, output_len=len(r.text.split()),
                  answer_usage=dict(r.usage), answer_model=r.actual_model,
                  answer_base_url=r.actual_base_url, answer_cache_hit=r.cache_hit)
    store.save(path, record, dep)
    return record

def answer(store, bundles, method, v, dataset, chat, workers, logger, models):
    run_jobs([(b.private_manifest.question_id, b) for b in bundles], workers,
        lambda job: answer_job(store, job[1], method, v, dataset, chat, models), logger, f"answer/{method}")
    records = [answer_job(store, b, method, v, dataset, chat, models) for b in bundles]
    store.save(f"predictions/{method}.json", records, canonical_digest([r["question_id"] for r in records]))

def predictions(store, bundles, method):
    rows = store.load(f"predictions/{method}.json",
                      canonical_digest([b.private_manifest.question_id for b in bundles]))
    if rows is None or [r["question_id"] for r in rows] != [b.private_manifest.question_id for b in bundles]:
        raise RuntimeError("incomplete prediction set; run answer first")
    return rows

def judge_one(store, record, chat, models):
    if chat is None:
        raise RuntimeError("judge requires the fixed GPT-5.6-Sol client")
    qid, method = record["question_id"], record["method"]
    dep = canonical_digest({"prediction": record, "judge_model": models.judge.identity()})
    path = f"judge/{method}/{qid}.json"
    prior = store.load(path, dep)
    if prior is not None:
        return prior
    info = normalize_for_judge(record["prediction"])
    task = get_task_key(record["question_type"], record["question_subtype"], record["reference_answer"])
    if len(info["text"].split()) > 500:
        score, raw, source = 0, None, "deterministic_auto_zero"
    else:
        prompt = build_judge_prompt(task, record["question"], record["reference_answer"],
                                   info["text"], record.get("old_answer", ""))
        for attempt in range(3):
            r = chat.complete_one(ChatInput(request_id=f"judge_{method}_{qid}_{attempt}",
                messages=({"role": "user", "content": prompt + "\n" * attempt},), max_tokens=1024,
                temperature=None, streamed=True), stage=f"judge/{method}")
            try:
                score = _parse_judge_response(r.text)
                break
            except JudgeResponseParseError:
                # Retry the same official prompt with whitespace-only cache separation.
                continue
        else:
            raise RuntimeError("judge could not parse a verdict; no score recorded")
        raw, source = r.text, "llm"
    value = {"question_id": qid, "method": method, "judge_score": score,
             "task_key": task, "judge_source": source, "raw_response_text": raw}
    if source == "llm":
        value.update(judge_model=r.actual_model, judge_base_url=r.actual_base_url,
                     judge_cache_hit=r.cache_hit)
    store.save(path, value, dep)
    return value

def judge(store, bundles, method, chat, workers, logger, models):
    rows = predictions(store, bundles, method)
    run_jobs([(r["question_id"], r) for r in rows], workers,
             lambda job: judge_one(store, job[1], chat, models), logger, f"judge/{method}")
    details = [judge_one(store, r, chat, models) for r in rows]
    result = {"method": method, "trial": 1, "by_question_type": {}}
    for group in ("overall", *TYPES.values()):
        scored = [d["judge_score"] for r, d in zip(rows, details, strict=True)
                  if group == "overall" or r["question_type"] == group]
        score = {"correct": sum(scored), "total": len(scored),
                 "accuracy": sum(scored)/len(scored) if scored else None}
        if group == "overall":
            result["overall"] = score
        else:
            result["by_question_type"][group] = score
    store.save(f"summaries/{method}.json", result, canonical_digest(details))

def _checked_summary(root, method, config_hash):
    path = Path(root) / "summaries" / f"{method}.json"
    if not path.exists():
        return None
    value = read(path)
    if (value.get("protocol") != PROTOCOL or value.get("config_sha256") != config_hash
            or canonical_digest(value.get("data")) != value.get("data_sha256")):
        raise RuntimeError(f"invalid summary checkpoint: {path}")
    data = value["data"]
    if data.get("method") != method or data.get("overall", {}).get("total") != 195:
        raise RuntimeError(f"incomplete summary checkpoint: {path}")
    return data


def summarize(output):
    """Render only this Qwen run; no GPT outputs are read or joined here."""

    output = Path(output).resolve()
    values, execution_models = {}, set()
    for horizon in CONFIG.horizons:
        root = output / horizon
        config_path = root / "run_config.private.json"
        values[horizon] = {}
        if not config_path.exists():
            continue
        config = read(config_path)
        digest = config.pop("sha256", None)
        if digest is None or canonical_digest(config) != digest or config.get("protocol") != PROTOCOL:
            raise RuntimeError(f"invalid run configuration: {config_path}")
        execution = config.get("models", {}).get("execution", {}).get("model")
        if not isinstance(execution, str) or not execution:
            raise RuntimeError(f"missing execution model in {config_path}")
        execution_models.add(execution)
        for method in METHODS:
            values[horizon][method] = _checked_summary(root, method, digest)
    if len(execution_models) > 1:
        raise RuntimeError("cannot merge horizons configured with different execution models")
    execution_model = next(iter(execution_models), QWEN_MAIN_TABLE_MODEL)
    model_label = (QWEN_MAIN_TABLE_DISPLAY_NAME
                   if execution_model == QWEN_MAIN_TABLE_MODEL else execution_model)
    rows = [
        f"# official195 main results: {model_label}",
        "",
        "仅复用 Raw Nodes 与 qwen3-vl-embedding 向量；索引、检索、答案和判分均来自本运行区。",
        "",
        "| Model | Method | " + " | ".join(
            f"{group} {horizon.upper()}" for group in (*TYPES, "Overall") for horizon in CONFIG.horizons
        ) + " |",
        "| --- | --- | " + " | ".join(["---:"] * 18) + " |",
    ]
    for method in METHODS:
        cells = []
        for group in (*TYPES, "Overall"):
            for horizon in CONFIG.horizons:
                summary = values[horizon].get(method)
                metric = None if summary is None else (
                    summary["overall"] if group == "Overall" else summary["by_question_type"].get(TYPES[group])
                )
                cells.append(f"{100 * metric['accuracy']:.2f}" if metric else "待运行")
        rows.append(f"| {model_label} | {METHOD_LABELS[method]} | " + " | ".join(cells) + " |")
    (output / "main_table.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    complete = all(values[horizon].get(method) is not None
                   for horizon in CONFIG.horizons for method in METHODS)
    write_json_atomic(output / "main_table.json", {
        "complete": complete,
        "execution_model": execution_model,
        "execution_model_display_name": model_label,
        "judge_model": os.environ.get("C3M_JUDGE_MODEL", "azure/gpt-5.6-sol"),
        "horizons": values,
        "embedding_reuse_only": True,
    }, private=True)
    return {"complete": complete, "execution_model": execution_model}

@contextmanager
def run_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".run.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("another process owns this experiment root")
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)

def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT,
                   help="read-only official195 input directory")
    p.add_argument("--embedding-source-root", type=Path, default=DEFAULT_EMBEDDING_SOURCE_ROOT,
                   help="read-only v4 artifact root; only embeddings may be imported")
    p.add_argument("--output-root", type=Path, default=HERE.parent / "c3m_run")
    p.add_argument("--key-file", type=Path)
    p.add_argument("--phase", choices=("preflight", *PHASES, "summarize", "all"), default="preflight")
    p.add_argument("--horizons", default="all")
    p.add_argument("--methods", default="all")
    p.add_argument("--execution-model", default=QWEN_MAIN_TABLE_MODEL,
                   help="model for all non-judge semantic calls")
    p.add_argument("--execution-base-url", default=QWEN_MAIN_TABLE_BASE_URL,
                   help="OpenAI-compatible endpoint for the execution model")
    p.add_argument("--execution-key-label", choices=("bailian", "poixe"), default="bailian",
                   help="key-file label used for the execution-model endpoint")
    p.add_argument("--execution-fallback-model")
    p.add_argument("--execution-alternate-base-url")
    p.add_argument("--execution-retry-route-policy", choices=("legacy", "four-route"), default="legacy")
    p.add_argument("--execution-fallback-on-retryable-errors", action="store_true")
    p.add_argument("--api-concurrency", type=int, default=128)
    p.add_argument("--episode-workers", type=int, default=64)
    p.add_argument("--embedding-batch-size", type=int, default=128)
    p.add_argument("--answer-batch-size", type=int, default=128)
    p.add_argument("--judge-workers", type=int, default=128)
    p.add_argument("--full-history-workers", type=int, default=8)
    p.add_argument("--allow-api", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--max-entries", type=int, default=None)
    return p


def phase_uses_execution_model(phase, methods):
    if phase == "build":
        return bool(set(methods) & EXECUTION_BUILD_METHODS)
    if phase == "retrieve":
        return bool(set(methods) & EXECUTION_RETRIEVE_METHODS)
    return phase in {"answer", "all"}


def phase_uses_chat_api(phase, methods):
    return phase_uses_execution_model(phase, methods) or phase in {"judge", "all"}


def method_uses_chat(phase, method):
    if phase == "build":
        return method in EXECUTION_BUILD_METHODS
    if phase == "retrieve":
        return method in EXECUTION_RETRIEVE_METHODS
    return phase in {"answer", "judge"}


def main(argv=None):
    args = parser().parse_args(argv)
    if args.dry_run:
        args.phase = "preflight"
    horizons, methods = select(args.horizons, CONFIG.horizons), select(args.methods, METHODS)
    for name in ("api_concurrency", "episode_workers", "embedding_batch_size", "answer_batch_size", "judge_workers", "full_history_workers"):
        if not 1 <= getattr(args, name) <= 256:
            raise ValueError(f"{name} must be in 1..256")
    if DEFAULT_WRITER_MAX_COMPLETION_TOKENS != CONFIG.writer_max_completion_tokens:
        raise RuntimeError("writer generation budget mismatch")
    api = args.phase in {"embed", "all"} or phase_uses_chat_api(args.phase, methods)
    if api and not args.allow_api:
        raise RuntimeError("API stages require --allow-api")
    dataset, output = args.dataset_root.expanduser().resolve(), args.output_root.expanduser().resolve()
    if output == dataset or dataset in output.parents:
        raise RuntimeError("output must be outside the dataset directory")
    global BASELINE
    if args.max_entries is not None:
        if not 1 <= args.max_entries <= 256:
            raise ValueError("max-entries must be in 1..256")
        BASELINE = replace(BASELINE, index=replace(BASELINE.index, max_entries=args.max_entries))
    if args.phase == "summarize":
        with run_lock(output):
            summarize(output)
        return
    models = build_plan(args)
    embedding_source_root = args.embedding_source_root.expanduser().resolve() if args.embedding_source_root else None
    with run_lock(output):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        logger = JsonlEventLogger(output / "logs" / f"{stamp}.jsonl", run_id=stamp, mirror_to_stderr=True)
        keys = load_platform_keys() if api else None
        conc = concurrency(args.api_concurrency)
        failures = []
        try:
            for h in horizons:
                b = load_bundles(dataset, h)
                audit = input_audit(b)
                root = output / h
                digest = freeze(root, dataset, audit, h, models, embedding_source_root)
                store = Artifacts(root, digest)
                embedding_source = (ReadOnlyEmbeddingSource(embedding_source_root / h)
                                    if embedding_source_root is not None else None)
                logger.emit({"event": "horizon_preflight_passed", "horizon": h,
                             "question_count": len(b), "node_count": audit["node_count"]})
                if args.phase == "preflight":
                    continue
                phases = PHASES if args.phase == "all" else (args.phase,)
                for phase in phases:
                    logger.emit({"event": "phase_started", "stage": phase, "horizon": h})
                    if phase == "prepare":
                        prepare(store, b, audit)
                        continue
                    if phase == "embed":
                        cache = SQLiteCache(root / "cache" / "embedding.sqlite3")
                        try:
                            client = BailianEmbeddingClient(BailianEmbeddingConfig(dimension=256),
                                api_key=keys.bailian, cache=cache, event_sink=logger.emit)
                            vectors(store, b, client, conc, args.embedding_batch_size, logger, embedding_source)
                        finally:
                            cache.close()
                        continue
                    v = (vectors(store, b, embedding_source=embedding_source)
                         if phase in ("build", "retrieve", "answer") else {})
                    for m in methods:
                        cache = None
                        try:
                            client = None
                            if method_uses_chat(phase, m):
                                cache = SQLiteCache(root / "cache" / m / f"{phase}.sqlite3")
                                client = chat_client(keys, cache, conc, logger, phase, models)
                            if phase == "build":
                                # C3M build shares one SQLite response cache across episodes.
                                build_workers = 1 if m == "c3m-prospective-index" else min(args.episode_workers, args.api_concurrency)
                                build(store, b, m, v, client, conc, build_workers, logger, models)
                            elif phase == "retrieve":
                                run_jobs([(b.private_manifest.question_id, b) for b in b],
                                    min(args.episode_workers, args.api_concurrency),
                                    lambda job: retrieve_one(store, job[1], m, v, client, models), logger, f"retrieve/{m}")
                            elif phase == "answer":
                                answer(store, b, m, v, dataset, client,
                                       min(args.answer_batch_size, args.api_concurrency), logger, models)
                            elif phase == "judge":
                                judge(store, b, m, client, min(args.judge_workers, args.api_concurrency), logger, models)
                            logger.emit({"event": "method_stage_completed", "stage": phase, "method": m, "horizon": h})
                        except Exception as error:
                            failures.append((h, phase, m, type(error).__name__))
                            logger.emit({"event": "method_stage_failed", "stage": phase, "method": m,
                                         "horizon": h, "error_type": type(error).__name__})
                        finally:
                            if cache:
                                cache.close()
            summarize(output)
            if failures:
                write_json_atomic(output / "failures.private.json", failures, private=True)
                raise RuntimeError(f"{len(failures)} stages remain incomplete; checkpoints saved")
            logger.emit({"event": "run_completed", "stage": args.phase})
        finally:
            logger.close()

if __name__ == "__main__":
    main()
