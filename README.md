<h1 align="center">C3M: Cross-Session Multimodal Memory Maintenance for Long-Horizon Tasks</h1>

<p align="center">
  <img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white">
  <img alt="FAISS CPU" src="https://img.shields.io/badge/FAISS-CPU-0467DF">
  <img alt="Conda" src="https://img.shields.io/badge/Environment-Conda-44A833?logo=anaconda&logoColor=white">
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#configuration">Configuration</a> ·
  <a href="#data-preparation">Data</a> ·
  <a href="#main-experiments">Main Experiments</a> ·
  <a href="#ablation-experiments">Ablations</a> ·
  <a href="#evaluation-and-outputs">Evaluation</a>
</p>

---

<a id="overview"></a>

## Overview

This repository contains the code for the paper **C3M: Cross-Session Multimodal Memory Maintenance for Long-Horizon Tasks**.

Long-horizon tasks require preserving and later recovering cross-session evidence under a bounded, query-blind memory budget. Existing compression can discard fine-grained visual cues or conflate semantically similar but incompatible observations. **C3M** maintains a bounded active index over persistent source text-image evidence, keeping compact memory representations linked to their original sources.

Relation-aware updates consolidate safe redundancy while preserving complementary and incompatible records. At query time, budgeted routing selects useful index pages and expands their associated source evidence under a fixed reader budget. Together, these mechanisms preserve temporal distinctions and source links for reliable downstream reasoning.

<a id="highlights"></a>

### Highlights

- **Multimodal memory organization for cross-session long-horizon tasks:** a bounded active index coupled with persistently addressable text-image evidence.
- **C3M for multimodal memory maintenance:** compact routing representations maintained over persistent source evidence accumulated across sessions.
- **More effective memory organization under a fixed memory budget:** preservation of evidence distinctions and provenance-linked access to original images from earlier sessions, compared with existing compression methods.

<a id="whats-included"></a>

## What's Included

| Paper component | Purpose | Main entry point |
|---|---|---|
| C3M memory writer | Query-blind cross-session memory maintenance | [`c3m.py`](experiments/main/runner/runtime/c3m/baselines/c3m.py) |
| Shared reader | Budgeted routing and evidence retrieval | [`index/`](experiments/main/runner/runtime/c3m/index/) |
| Main experiments | Five-method comparison with GPT and Qwen | [`run.py`](run.py), [`main/runner/`](experiments/main/runner/) |
| History and capacity ablations | Evaluate sensitivity to history length and memory capacity | [`c3m_ablation_engine.py`](experiments/ablation/c3m_ablation_engine.py) |
| Evaluation | Per-question judging and aggregate metrics | [`engine.py`](experiments/main/runner/engine.py) |
| Offline tests | Configuration, data validation, pipeline and resume checks | [`tests/`](tests/) |

<a id="supported-experiments"></a>

### Supported Experiments

| Experiment | Split | History lengths | Execution models |
|---|---|---|---|
| Main comparison | official195 | 32K / 64K / 128K | GPT-5.6-Sol, Qwen3.8-Flash |
| Fixed-capacity ablation | dev34 | 32K / 64K / 128K | GPT-5.6-Sol |
| Fixed-history ablation | dev34 | 128K | GPT-5.6-Sol |

<a id="quick-start"></a>

## Quick Start

Run the following commands from the `C3M` directory:

```bash
conda env create -f environment.yml
conda activate c3m
python run.py --config configs/main_qwen.json --check-config
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -v
```

After setting the dataset paths, provider endpoints, and API-key environment variables described below, validate the inputs and run the experiment:

```bash
python run.py --config configs/main_qwen.json --phase preflight
python run.py --config configs/main_qwen.json --phase all --allow-api
```

<a id="environment"></a>

## Environment

Python 3.11 on Linux or macOS is supported. Chat inference and multimodal embedding use remote APIs; FAISS runs locally on CPU. Dependencies are specified in [`environment.yml`](environment.yml) and [`requirements.txt`](requirements.txt).

| Dependency | Version or constraint |
|---|---|
| Python | 3.11 |
| FAISS CPU | 1.14.3 |
| NumPy | >=2, <3 |
| Pillow | >=10, <13 |
| OpenAI SDK | >=1, <3 |
| HTTPX | As resolved by the environment |

For an existing Python 3.11 environment:

```bash
python -m pip install -r requirements.txt
```

<a id="configuration"></a>

## Configuration

| Experiment | Configuration |
|---|---|
| GPT main experiment | [`configs/main_gpt.json`](configs/main_gpt.json) |
| Qwen main experiment | [`configs/main_qwen.json`](configs/main_qwen.json) |
| History and capacity ablations | [`configs/ablation.json`](configs/ablation.json) |

Edit the relevant JSON file before running. Relative paths resolve against the configuration file's directory.

| Configuration field | Purpose |
|---|---|
| `dataset_root` | Dataset directory |
| `output_root` | Writable directory for checkpoints and reports |
| `manifest_root` | Development split manifests for ablations |
| `embedding_source_root` | Optional compatible embedding checkpoints; `null` generates fresh embeddings |
| `models.execution` | Execution model, base URL, key environment variable, and optional fallback / streaming settings |
| `models.judge` | Judge model, base URL, fallback model, alternate URL, and key environment variable |
| `models.embedding` | Encoder, provider base URL, and key environment variable |
| `workers` | Request, episode, answer, and judge concurrency |
| `horizons`, `methods` | Main experiment subsets |
| `axis`, `cells` | Ablation conditions |

The encoder is `qwen3-vl-embedding` with 256 dimensions. Its adapter derives `/api/v1/services/embeddings/multimodal-embedding/multimodal-embedding` from the configured compatible-mode host.

All example URLs intentionally use `example.invalid`. Replace them with your own provider endpoints; model route IDs must be supported by that provider. The GPT judge defaults to the paper's GPT model. Model/endpoint changes create a different experimental configuration; use a new output directory.

Set credentials outside the configuration file (for example through your shell's secret manager): `EXECUTION_API_KEY`, `JUDGE_API_KEY`, and `EMBEDDING_API_KEY`. The development ablation uses the judge's GPT route and `JUDGE_API_KEY` for both execution and judging.

```bash
python run.py --config configs/main_qwen.json --check-config
```

This performs a local configuration validation.

<a id="data-preparation"></a>

## Data Preparation

Set `dataset_root` and `manifest_root` to directories with the following layout:

```text
dataset_root/
├── agent_subset_195.json
├── dataset_32k.json
├── dataset_64k.json
├── dataset_128k.json
└── release_images/

manifest_root/                     # Ablations only
├── dev34_32k_horizon_v0.1.json
├── dev34_64k_horizon_v0.1.json
└── dev34_128k_horizon_v0.1.json
```

`agent_subset_195.json` is an object with `question_ids` (195 ordered unique strings) and optionally `n_questions: 195`. Each dataset file is a JSON array of records with these fields:

- `question_id`, `question`, `answer`, `question_type`;
- optional `question_date`, `question_subtype`;
- `haystack_sessions`: chronological lists of turns (or session objects with `session`, `date`, `session_id`);
- turns have `role`, string `content`, and optional `images`;
- `haystack_dates`, `haystack_session_ids`, and `answer_session_ids` identify dates and gold supporting sessions. Image paths resolve under the dataset root / `release_images`; the adapter validates them when loading.

The five `question_type` values are `information_extraction`, `multi_session_reasoning`, `temporal_reasoning`, `knowledge_update`, and `answer_refusal`. Their main-split counts must be 61/35/48/29/22. Development manifests contain `question_ids`, `question_count: 34`, and `horizon`; their category counts must be 11/6/8/5/4. Development IDs must be disjoint from the main 195 IDs and ordered consistently across lengths. Use the paper's split manifests for reproduction.

<a id="main-experiments"></a>

## Main Experiments

Methods: ReSum (`resum-mm`), MovieChat (`moviechat-inspired-index`), MemRefine (`memrefine-index`), CDRs (`cdrs-adapted`), C3M (`c3m-prospective-index`). These are shared-budget adaptations of the baselines. Run each execution model in its own output directory.

<details open>
<summary><strong>Qwen execution model</strong></summary>

```bash
python run.py --config configs/main_qwen.json --phase preflight
python run.py --config configs/main_qwen.json --phase all --allow-api
```

</details>

<details>
<summary><strong>GPT execution model</strong></summary>

```bash
python run.py --config configs/main_gpt.json --phase preflight
python run.py --config configs/main_gpt.json --phase all --allow-api
```

</details>

`preflight` validates inputs locally and freezes provenance. `all` runs `prepare -> embed -> build -> retrieve -> answer -> judge`. Each phase can also be run independently with `--phase`. API stages require `--allow-api`; `prepare`, `preflight`, and `summarize` run locally. CDRs retrieval contains a semantic conflict decision and can require the execution API.

The main protocol uses 36 active entries, leaf capacity 6, 6,144 active text tokens and 393,216 active index bytes. The shared reader allows 3 pages, 12 raw nodes, 6 summaries, 8 images, and 12,000 evidence-text tokens. Writer budget is 2,048 output tokens; answer and judge budgets are 1,024 each. C3M writing is query-blind; evaluator references remain separate from the builder-visible memory. Checkpoints validate source/configuration/input hashes and preserve completed work on restart.

<a id="ablation-experiments"></a>

## Ablation Experiments

```bash
python run.py --config configs/ablation.json --phase preflight
python run.py --config configs/ablation.json --phase all --allow-api
```

The configured matrix contains eight distinct valid cells:

- Fixed capacity C1 (24 entries): 32K, 64K, 128K histories.
- Fixed 128K history: C0.5, C0.75, C1, C1.25, C1.5, C1.75, corresponding to 12, 18, 24, 30, 36, 42 entries. The 128K/C1 cell is shared by both axes.

Capacity scales leaf size, active text tokens (`4096 * entries / 24`) and active bytes (`262144 * entries / 24`) together. Reader settings stay fixed. C0.25 (6 entries) is available as an opt-in feasibility probe. Its original index byte budget was infeasible; the standard matrix uses the eight valid cells listed above.

Ablation phases are `preflight`, `embed`, `build`, `retrieve`, `answer`, `judge`, `summarize`, `all`. Fresh embeddings are computed and cached under `output_root/shared_embeddings/<horizon>`; cells share these vectors and maintain independent indexes, retrieval, answers, and scores. The ablation protocol uses the same GPT route for writer, answerer and judge, with API concurrency 128 and up to 64 episode workers. The two axes measure sensitivity to history length and memory capacity.

<a id="evaluation-and-outputs"></a>

## Evaluation and Outputs

Main outputs are grouped by horizon; ablations by matrix cell. They include hashed checkpoint envelopes for indexes, retrieval, answers and judges, SQLite response caches, frozen run configurations, and event logs. Main aggregation writes `main_table.md` and `main_table.json`; ablations write one `result.json` per completed cell, including accuracy and retrieval diagnostics. Generated outputs are saved under the configured `output_root`.

Resume with the same configuration, output root, and phase. Successful checkpoints are reused; changed inputs/configurations fail validation. Request failures are recorded as missing checkpoints for subsequent recovery. The built-in main summary requires complete 195-question coverage. Any later valid-only, common-intersection or missing-as-wrong reporting must explicitly state its denominator and missingness rule.

Aggregate completed main experiment scores with:

```bash
python run.py --config configs/main_qwen.json --phase summarize
```

For completed ablation cells:

```bash
python run.py --config configs/ablation.json --phase summarize
```

<a id="repository-layout"></a>

## Repository Layout

<details>
<summary><strong>Show directory tree</strong></summary>

```text
C3M/
├── run.py                         # Configuration-driven entry point
├── configs/
│   ├── main_gpt.json               # GPT execution + GPT judge
│   ├── main_qwen.json              # Qwen execution + GPT judge
│   └── ablation.json               # History and capacity ablations
├── experiments/
│   ├── main/
│   │   └── runner/
│   │       ├── engine.py           # Main experiment pipeline
│   │       ├── model_routing.py    # Execution and judge routes
│   │       ├── cdrs.py             # CDRs implementation
│   │       ├── renderers.py        # Prompt and evidence rendering
│   │       ├── protocol/           # Experiment settings
│   │       └── runtime/            # Memory algorithms and API clients
│   └── ablation/
│       ├── run_c3m_ablations.py    # Ablation entry point
│       ├── c3m_ablation_engine.py  # History and capacity matrix
│       └── runner/                 # Development experiment runtime
├── tests/
│   ├── test_release.py            # Configuration and data validation
│   └── offline_pipeline.py        # Synthetic pipeline and resume checks
├── third_party/
│   ├── NOTICE.md
│   └── MemLens-LICENSE.txt
├── environment.yml
├── requirements.txt
└── README.md
```

</details>

Two internal runtimes preserve the respective main and development protocols; they are loaded in separate processes. `c3m` and `c3m-prospective-index` are internal implementation identifiers for the memory runtime and C3M method. C3M's writer is `runtime/c3m/baselines/c3m.py`; the shared reader is in `runtime/c3m/index/`. Other baseline implementations are in `runtime/c3m/baselines/`, with CDRs in `runner/cdrs.py`.

<a id="reproducibility-checks"></a>

## Reproducibility Checks

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -v
```

Tests use temporary synthetic inputs to check both model configurations, 195/34-question preflight validation, both ablation axes, a mocked C3M build/retrieve/answer/judge chain, and checkpoint resume. API responses are mocked for local verification. Full experiments use the configured dataset and API endpoints.

<a id="citation"></a>

## Citation

If you find this work useful in your research, please cite our paper:

```bibtex

```
