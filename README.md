# Master Thesis

## How to: from inference results to figures and tables

Run every command from the repository root. The steps assume inference is finished, meaning
`data/inference/<model>/` holds the answer columns and, for FLORES, AlpacaEval and MATH, the judgment
columns. Run the steps in order, because each one reads the outputs of the previous steps.

### 1. Score the answers

This writes one long-format CSV per dataset to `data/evaluation/`, covering all models in `data/inference/`.

```bash
uv run python -m evaluate.preparation all --dataset-name mmlu-pro
uv run python -m evaluate.preparation all --dataset-name MATH
uv run python -m evaluate.preparation all --dataset-name flores
uv run python -m evaluate.preparation all --dataset-name alpaca
IFBENCH_EVAL_ROOT=/path/to/IFBench uv run python -m evaluate.preparation ifbench
```

- MMLU-Pro and MATH are scored against the gold answers (accuracy). FLORES and AlpacaEval are scored from the
  pairwise judge verdicts against `helpful_persona` (0 = reference better, 1 = equal, 2 = persona better).
- IFBench calls the external IFBench evaluation code. `IFBENCH_EVAL_ROOT` must point to that checkout.

**Notebook:** run `dataset_overview.ipynb` now. It only needs these CSVs (plus `data/inference/gpt-5-nano` for
the persona length boxplot) and writes the overview figures to `plots/results/`.

### 2. Run the significance tests

```bash
uv run python -m evaluate.testing_pipeline --suite all
```

This writes `data/evaluation/tests/results_*.csv` for each suite: baseline, length, teacher, static vs. dynamic,
each with `_model` and `_lr` variants. Adjusted p-values (Benjamini-Hochberg) are in the `pvalue_adj` column. Run
all suites after rescoring any dataset, because the correction is computed across datasets. If you only change
the correction method, `--adjust-only` recomputes the adjusted p-values without refitting the models.

**Notebooks:** now run
- `discussion_plots.ipynb`, which reads `data/evaluation/` and `data/evaluation/tests/` and writes figures to
  `plots/discussion/`;
- `appendix.ipynb`, which reads the same files plus `data/inference/` and prints the appendix LaTeX tables
  (accuracy per dataset, coefficient tables, combined effect tables) into its cell outputs.

### 3. Build the extra paper tables

```bash
# Dynamic persona vs. its task-description rewrite (AlpacaEval); needs data/evaluation/alpaca.csv
uv run python -m evaluate.task_description_table          # -> data/evaluation/task_description/

# Token and cost overhead of dynamic vs. static personas; prices come from config_prices.json
uv run --with tiktoken python -m evaluate.inference_cost   # -> data/evaluation/cost/
```

`inference_cost` uses only saved outputs and makes no API calls. For the API models it reads exact token usage
from the batch outputs in `temp/`. For the open-weight models it loads their Hugging Face tokenizers (`HF_TOKEN`
in `.env`).

### 4. Optional: agreement between human and LLM judges

You only need this when the manual judgments in `data/judgments/` change.

```bash
uv run python -m evaluate.manual_judgments --dataset-name flores judgments   # interactive labelling CLI
uv run python -m evaluate.manual_judgments agreement                         # -> data/judgments/*_agreement.csv
```

### 5. Optional: prompt length plot

`token_lengths.ipynb` tokenizes the MMLU-Pro, MATH and FLORES prompts and plots their lengths. It reads
`data/inference/gpt-5-nano` and needs a Hugging Face login. It doesn't depend on any of the steps above.
