# Master Thesis

To rebuild CSVs:

```bash
uv run python -m evaluate.preparation all --dataset-name mmlu-pro
uv run python -m evaluate.preparation all --dataset-name MATH
uv run python -m evaluate.preparation all --dataset-name alpaca
uv run python -m evaluate.preparation all --dataset-name flores   # after the llama arb batch is fetched
IFBENCH_EVAL_ROOT=/path/to/IFBench uv run python -m evaluate.preparation ifbench
```