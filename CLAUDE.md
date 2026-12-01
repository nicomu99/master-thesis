# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Master thesis research code that studies how **persona prompts** (system-prompt personas of different lengths, static vs. per-sample dynamic, teacher personas at several expertise levels, and so on) change LLM performance on five benchmarks: MMLU-Pro, MATH, FLORES (X→English translation), IFBench and AlpacaEval. The pipeline is: generate personas → generate answers per persona → (optionally) LLM-as-a-judge → extract/score answers → significance tests → plots in notebooks.

There is no test suite, linter or build step. Python 3.12, managed with `uv` (`pyproject.toml` / `uv.lock`). Run everything from the repo root, because paths like `config_task.json`, `config_dataset.json`, `data/inference` and `temp/` are resolved relative to the working directory.

## Commands

```bash
uv sync                                   # install main env (CUDA 12.9 torch + prebuilt flash-attn wheel, Linux x86_64)

# Interactive API pipeline (OpenAI / Gemini / Claude batch APIs). --path is a subfolder of data/inference/
uv run python -m inference.app --path gpt-5-nano --model gpt-5-nano

# Local open-weight inference (fills answer columns for a data/inference/<model-path> folder)
uv run python hf_inference.py --model-path qwen3-4b --model Qwen/Qwen3-4B [--datasets MATH flores] [--only-missing] [--force]
uv run vllm_inference.py --model-path qwen3-32b --model Qwen/Qwen3-32B --gpus 2   # NOTE: no `python`

# Evaluation
uv run python -m evaluate.preparation all --dataset-name mmlu-pro      # -> data/evaluation/<dataset>.csv
uv run python -m evaluate.preparation ifbench                          # needs $IFBENCH_EVAL_ROOT
uv run python -m evaluate.testing_pipeline --suite all                 # -> data/evaluation/tests/results_*.csv
uv run python -m evaluate.manual_judgments --dataset-name flores       # human-judge agreement CLI
uv run --with tiktoken python -m evaluate.inference_cost               # dynamic vs static token/cost overhead -> data/evaluation/cost/ (prices: config_prices.json)

# Convert figure PDFs to PDF/A for the thesis (needs ghostscript)
cd plots/results && ./convert_figure.sh . pdfa
```

`vllm_inference.py` carries its own PEP 723 dependency header and lock (`vllm_inference.py.lock`), because vLLM can't share an environment with the project's transformers 5.2 / flash-attn pin. Keep its dependency list in the script header, not in `pyproject.toml`.

API keys (`OPENAI_API_KEY`, `GEMINI_API_KEY`/Google, `ANTHROPIC_API_KEY`, `HF_TOKEN`) are loaded from `.env` via `python-dotenv`.

## Architecture

### Configuration
- `config_dataset.json`: one entry per dataset (HF id + split, `question_type` ∈ `mc|math|translation|open`, which columns hold question/category/answer). Datasets are downloaded on first use and cached as `data/inference/<model>/<dataset>.parquet`.
- `config_task.json`: splits each dataset into **tasks** (for example `mmlu-pro_law`, `flores_deu`). `field` is the expertise string inserted into persona prompts, `category_name` selects the dataset rows, and `need_judgment` routes the task through LLM-as-a-judge (MATH, FLORES, Alpaca).

### `inference/` package (API pipeline)
- `app.py`: interactive REPL (single-letter commands: `p` personas, `t` answers, `j` judgments, `s` batch status, `f` fetch, `r*` resets, ...). It wraps `Evaluator`.
- `evaluator.py` (`Evaluator`): orchestrator. It owns a `DatasetHandler` (parquet I/O, merging response columns back into dataframes), a `CommunicationHandler` (batch submission/polling/downloading), and a `PersonaRegistry`.
- **Task state machine** (`utils/task_info.py`, `utils/enums.py::TaskStatus`): `personas_pending → personas_requested → answers_pending → answers_requested → (judgment_pending → judgment_requested →) finished`. State persists in `data/inference/<model>/task_info.json`; batch state persists in `batches_info_file.json` in the same folder. Batches are async: send, then later `s`/`f` to poll and merge. Derived-persona batches deliberately do **not** advance task status.
- `persona_registry.py`: the single list of `PersonaConfig`s. The persona `name` determines the dataframe columns: `X_persona` → `X_answer` / `X_judgment` (via string replace of `"persona"`). Categories: `EMPTY` (no persona / helpful-assistant baselines; `helpful_persona` is the judgment reference), `STATIC` (one persona per task), `DYNAMIC` (one persona per sample), `DERIVED` (rewrites another persona column given by `source`). Adding a persona here automatically adds columns everywhere downstream (answers, judgments, evaluation).
- `utils/prompt_templates.py`: all persona-generation, question (per `QuestionType`) and judge templates.
- `batch_request_handler.py`: builds JSONL batch request files in `temp/` and parses responses.
- `clients/`: `LLMClient` ABC with `OpenAIClient`, `GenAIClient` and `ClaudeClient` implementations (sync call, batch send/progress/download, response parsing). `CommunicationHandler` picks them by name `"openai" | "genai" | "claude"`.

### Local inference (`hf_inference.py`, `vllm_inference.py`)
These reuse `Evaluator` only to load the dataframes (which must already contain the persona columns) and `BatchRequestHandler.create_question_prompt`. They generate greedy completions for every persona column, checkpoint progress under `temp/` keyed by `(static_id, persona)` (shared between the two scripts), write answer columns back to the parquet, and drop an `hf_inference_done.json` marker. `--force` regenerates, and `--only-missing` keeps existing answers.

### Data layout
- `data/inference/<model-slug>/`: per-model parquet files (one per dataset, with question, persona, answer and judgment columns) plus state JSONs. Parquet is tracked with **Git LFS**. `data/backup/` holds older snapshots.
- `data/evaluation/<dataset>.csv`: long-format scored data across all models, produced by `evaluate.preparation` (iterates every folder in `data/inference/`).
- `data/evaluation/tests/`: significance-test outputs. `data/judgments/`: human-vs-LLM judge agreement.
- `temp/` (gitignored): batch request/response files and checkpoints.

### `evaluate/` package
- `extract_answers.py`: per-dataset answer/judgment extraction (MC letter, MATH boxed answer, judge scores).
- `preparation.py`: builds the evaluation CSVs. IFBench is scored by shelling out to the external IFBench evaluation code at `$IFBENCH_EVAL_ROOT`.
- `sig_testing.py` + `testing_pipeline.py`: statsmodels/scipy tests of baseline vs. persona, length, teacher level and static vs. dynamic. Binary outcomes (accuracy) and ordinal outcomes (judge scores) are tested separately, with `_model` (per-model) and `_lr` (likelihood-ratio) variants.
- `plotting_wrapper.py` / `dataframe_utils.py`: helpers used by the notebooks.

### Notebooks
`discussion_plots.ipynb`, `dataset_overview.ipynb`, `appendix.ipynb` and `token_lengths.ipynb` consume `data/evaluation/` and write thesis figures to `plots/results/` and `plots/discussion/`.
