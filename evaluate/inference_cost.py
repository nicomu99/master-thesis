"""Token and cost overhead of dynamic vs. static personas, counted from saved outputs only (no API calls).

For every model folder in data/inference/ and every dataset, the script takes the questions that have answers
for all six length-matched conditions (static/dynamic x short/medium/long) and counts, per question:

* answer call:       input = persona (system) + question prompt, output = answer
* persona-gen call:  dynamic -> one call per question (prompt contains the question);
                     static  -> one call per task, amortised over the task's questions

Counting sources:
* API models (gpt-5-nano, gpt-4.1-nano): exact `usage` from the OpenAI batch outputs in temp/*/output/, which
  include hidden reasoning tokens. Where no usage record survives, the text is counted with tiktoken (o200k_base)
  and reasoning tokens are imputed with the mean of the same model/dataset/call/condition (pooled if empty).
* Open-weight models: the model's own HF tokenizer, using the same chat template as hf_inference.py
  (thinking disabled), +1 output token for EOS.

Persona-generation scenarios:
* "self":   the answering model writes its own personas. Lengths come from the saved gpt-5-nano persona
            texts, re-tokenised with the model's tokenizer (a proxy, without reasoning for non-reasoning models).
* "as_run": what the experiment actually did. gpt-5-nano wrote every persona (exact usage incl. reasoning),
            priced at gpt-5-nano rates. Reported as cost only, because the tokenizers differ.

Usage:
    uv run --with tiktoken python -m evaluate.inference_cost [--models qwen3-8b gpt-5-nano] [--datasets MATH]
"""
import argparse
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from inference.batch_request_handler import BatchRequestHandler
from inference.persona_registry import PersonaRegistry
from inference.utils import QuestionType, DATA_PATH, TEMP_PATH, STATIC_ID_COLUMN, QUESTION_COLUMN
from inference.utils import logging

log = logging.getLogger(__name__)
log.setLevel(logging.INFO)

OUT_DIR = Path("data/evaluation/cost")
LENGTHS = ["short", "medium", "long"]
DATASETS = ["mmlu-pro", "MATH", "flores", "IFBench", "alpaca"]
FORMAT_GROUPS = {"mmlu-pro": "closed", "MATH": "closed", "flores": "open", "IFBench": "open", "alpaca": "open"}
DATASET_LABELS = {"mmlu-pro": "MMLU-Pro", "MATH": "MATH", "flores": "FLORES", "IFBench": "IFBench",
                  "alpaca": "AlpacaEval"}
# Static personas are generated as a chain: each prompt contains the previous persona (Evaluator._static_persona_helper)
STATIC_CHAIN = ["base_persona", "static_short_persona", "static_medium_persona", "static_long_persona"]
PERSONA_GENERATOR = "gpt-5-nano"

API_MODELS = {"gpt-5-nano": "gpt-5-nano", "gpt-4-1-nano": "gpt-4.1-nano"}
MODEL_ORDER = list(API_MODELS)


class TiktokenCounter:
    """o200k_base, used by both gpt-4.1-nano and gpt-5-nano. ~3 tokens of framing per message (OpenAI cookbook)."""

    def __init__(self):
        import tiktoken
        self.enc = tiktoken.get_encoding("o200k_base")

    def chat(self, systems: list[str | None], users: list[str]) -> np.ndarray:
        n = self._len(users) + 3 + 3
        n += np.array([len(self.enc.encode(s)) + 3 if s is not None else 0 for s in systems], dtype=float)
        return n

    def text(self, texts: list[str]) -> np.ndarray:
        return self._len([t or "" for t in texts])

    def _len(self, texts: list[str]) -> np.ndarray:
        return np.array([len(i) for i in self.enc.encode_batch(texts)], dtype=float)


@lru_cache(maxsize=None)
def get_counter(model_slug: str):
    return TiktokenCounter()


# ----------------------------------------------------------------------------------------------------------------
# Exact API usage from batch outputs
# ----------------------------------------------------------------------------------------------------------------
def load_api_usage() -> pd.DataFrame:
    """Reads every OpenAI batch output in temp/ and returns the latest usage record per (model, custom_id)."""
    cache = TEMP_PATH / "inference_cost_usage.parquet"
    files = sorted(p for p in TEMP_PATH.glob("*/output/batch_*.jsonl") if not p.stem.endswith("_error"))
    if cache.exists() and all(p.stat().st_mtime <= cache.stat().st_mtime for p in files):
        return pd.read_parquet(cache)

    records = []
    for path in files:
        mtime = path.stat().st_mtime
        with path.open(encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                body = (d.get("response") or {}).get("body") or {}
                usage = body.get("usage")
                if not usage or body.get("status") not in ("completed", "incomplete"):
                    continue
                model = body.get("model", "")
                slug = next((s for s, api in API_MODELS.items() if model.startswith(api)), None)
                if slug is None:
                    continue
                parts = d["custom_id"].split("_")
                records.append({
                    "model": slug,
                    STATIC_ID_COLUMN: "_".join(parts[:2]),
                    "column": "_".join(parts[2:]),
                    "in_tok": usage["input_tokens"],
                    "out_tok": usage["output_tokens"],  # includes reasoning tokens
                    "reasoning_tok": (usage.get("output_tokens_details") or {}).get("reasoning_tokens", 0),
                    "mtime": mtime,
                })
    df = (pd.DataFrame(records).sort_values("mtime")
          .drop_duplicates(["model", STATIC_ID_COLUMN, "column"], keep="last").drop(columns="mtime"))
    df.to_parquet(cache)
    return df


# ----------------------------------------------------------------------------------------------------------------
# Prompt reconstruction
# ----------------------------------------------------------------------------------------------------------------
def task_fields(dataset: str) -> tuple[str | None, dict[str, str]]:
    """Returns (category column, {category value: field}) for a dataset, mirroring TaskInfo defaults."""
    dataset_cfg = json.load(open("config_dataset.json"))[dataset]
    tasks = json.load(open("config_task.json"))[dataset]
    mapping = {cfg.get("category_name", cfg["field"]): cfg["field"] for cfg in tasks.values()}
    return dataset_cfg.get("category_column"), mapping


def select_rows(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Rows answered under all six length-matched conditions and belonging to a configured task."""
    cat_col, fields = task_fields(dataset)
    needed = [f"{c}_{l}_{k}" for c in ("static", "dynamic") for l in LENGTHS for k in ("persona", "answer")]
    needed += ["base_persona"]
    df = df.dropna(subset=needed).copy()
    if cat_col is None:
        df["task"] = "all"
        df["field"] = next(iter(fields.values()))
    else:
        df["task"] = df[cat_col]
        df["field"] = df[cat_col].map(fields)
        dropped = df["field"].isna().sum()
        if dropped:
            log.warning("%s: dropping %d rows of unconfigured categories %s", dataset, dropped,
                        sorted(df.loc[df["field"].isna(), cat_col].unique()))
        df = df.dropna(subset=["field"])
    return df.reset_index(drop=True)


def build_prompts(df: pd.DataFrame, dataset: str) -> dict[str, list]:
    registry = PersonaRegistry()
    templates = {p.name: p.template for p in registry.persona_configs}
    qtype = QuestionType(json.load(open("config_dataset.json"))[dataset]["question_type"])
    rows = df.to_dict(orient="records")
    prompts = {"question": [BatchRequestHandler.create_question_prompt(r, qtype) for r in rows]}
    for length in LENGTHS:
        name = f"dynamic_{length}_persona"
        prompts[name] = [templates[name].format(task_type=r["field"], question=r[QUESTION_COLUMN]) for r in rows]
        name = f"static_{length}_persona"
        prev = STATIC_CHAIN[STATIC_CHAIN.index(name) - 1]
        prompts[name] = [templates[name].format(task_type=r["field"], persona_string=r[prev]) for r in rows]
    return prompts


# ----------------------------------------------------------------------------------------------------------------
# Counting
# ----------------------------------------------------------------------------------------------------------------
def apply_usage(counts: pd.DataFrame, usage: pd.DataFrame, model: str, column: str,
                fallback_column: str | None = None) -> pd.DataFrame:
    """Overwrites tokenizer counts with exact usage where available; imputes reasoning elsewhere.

    Missing reasoning is imputed with the mean over this dataset's records of the column, else over all records of
    the column, else over all records of `fallback_column` (static personas were generated synchronously, so they
    have no saved usage; their reasoning is imputed from the dynamic persona of the same length).
    """
    u = usage[(usage["model"] == model) & (usage["column"] == column)].set_index(STATIC_ID_COLUMN)
    hit = counts[STATIC_ID_COLUMN].isin(u.index)
    ids = counts.loc[hit, STATIC_ID_COLUMN]
    counts.loc[hit, "in_tok"] = u.loc[ids, "in_tok"].to_numpy()
    counts.loc[hit, "out_tok"] = u.loc[ids, "out_tok"].to_numpy()
    counts.loc[hit, "reasoning_tok"] = u.loc[ids, "reasoning_tok"].to_numpy()
    counts["source"] = np.where(hit, "api_usage", "tokenizer")
    if (~hit).any() and model == "gpt-5-nano":
        in_ds = u.loc[u.index.isin(counts[STATIC_ID_COLUMN]), "reasoning_tok"]
        pool = in_ds if len(in_ds) else u["reasoning_tok"]
        if not len(pool) and fallback_column is not None:
            pool = usage.loc[(usage["model"] == model) & (usage["column"] == fallback_column), "reasoning_tok"]
        fill = pool.mean() if len(pool) else np.nan
        counts.loc[~hit, "reasoning_tok"] = fill
        counts.loc[~hit, "out_tok"] += fill
        counts.loc[~hit, "source"] = "tokenizer+imputed_reasoning"
    return counts


def count_model_dataset(model: str, dataset: str, usage: pd.DataFrame, gen_model: str) -> pd.DataFrame:
    """Per-question token counts for one model/dataset. `gen_model` is whose tokenizer/usage counts persona calls."""
    df = select_rows(pd.read_parquet(DATA_PATH / model / f"{dataset}.parquet"), dataset)
    if df.empty:
        return pd.DataFrame()
    prompts = build_prompts(df, dataset)
    counter, gen_counter = get_counter(model), get_counter(gen_model)
    task_size = df.groupby("task")["task"].transform("size").to_numpy()
    base = df[[STATIC_ID_COLUMN, "task"]]

    frames = []
    for cond in ("static", "dynamic"):
        for length in LENGTHS:
            persona_col, answer_col = f"{cond}_{length}_persona", f"{cond}_{length}_answer"

            # Answer call
            c = base.assign(in_tok=counter.chat(df[persona_col].tolist(), prompts["question"]),
                            out_tok=counter.text(df[answer_col].tolist()), reasoning_tok=0.0)
            if model in API_MODELS:
                c = apply_usage(c, usage, model, answer_col)
            else:
                c["source"] = "tokenizer"
            frames.append(c.assign(condition=cond, length=length, call="answer"))

            # Persona-generation call (no system prompt; the API calls had no `instructions`)
            g = base.assign(in_tok=gen_counter.chat([None] * len(df), prompts[persona_col]),
                            out_tok=gen_counter.text(df[persona_col].tolist()), reasoning_tok=0.0)
            if gen_model == PERSONA_GENERATOR:  # only gpt-5-nano wrote the experiment's personas
                g = apply_usage(g, usage, gen_model, persona_col, fallback_column=f"dynamic_{length}_persona")
            else:
                g["source"] = "tokenizer"
            if cond == "static":  # one call per task, amortised over its questions
                for col in ("in_tok", "out_tok", "reasoning_tok"):
                    g[col] = g[col] / task_size
            frames.append(g.assign(condition=cond, length=length, call="persona_gen"))

    out = pd.concat(frames, ignore_index=True)
    return out.assign(model=model, dataset=dataset, gen_model=gen_model)


# ----------------------------------------------------------------------------------------------------------------
# Aggregation
# ----------------------------------------------------------------------------------------------------------------
def load_prices(path: Path) -> dict[str, dict]:
    return json.load(open(path))["models"]


def cost(in_tok, out_tok, price: dict) -> float:
    """USD per 1,000 questions."""
    return 1000 * (in_tok * price["input"] + out_tok * price["output"]) / 1e6


def per_question_means(counts: pd.DataFrame) -> pd.DataFrame:
    """Wide table: one row per (model, dataset, length, scenario) with mean tokens per question per component."""
    g = (counts.groupby(["model", "scenario", "dataset", "length", "condition", "call"])
         [["in_tok", "out_tok", "reasoning_tok"]].mean().unstack(["condition", "call"]))
    g.columns = [f"{cond}_{'gen' if call == 'persona_gen' else 'ans'}_{tok.replace('_tok', '')}"
                 for tok, cond, call in g.columns]
    n = counts.groupby(["model", "scenario", "dataset", "length"])[STATIC_ID_COLUMN].nunique().rename("n_questions")
    imp = (counts.assign(imp=counts["source"] != "api_usage").groupby(["model", "scenario", "dataset", "length"])
           ["imp"].mean().rename("share_not_from_api_usage"))
    return g.join(n).join(imp).reset_index()


def add_aggregates(wide: pd.DataFrame) -> pd.DataFrame:
    """Adds length='all' (mean over lengths) and dataset='closed'/'open' (unweighted mean over datasets)."""
    num = [c for c in wide.columns if c not in ("model", "scenario", "dataset", "length")]
    all_len = wide.groupby(["model", "scenario", "dataset"])[num].mean().reset_index().assign(length="all")
    wide = pd.concat([wide, all_len], ignore_index=True)
    wide["format"] = wide["dataset"].map(FORMAT_GROUPS)
    grp = (wide.groupby(["model", "scenario", "format", "length"])[num].mean().reset_index()
           .assign(dataset=lambda d: d["format"]))
    grp["n_questions"] = wide.groupby(["model", "scenario", "format", "length"])["n_questions"].sum().to_numpy()
    return pd.concat([wide, grp], ignore_index=True)


def add_overheads(wide: pd.DataFrame, prices: dict[str, dict]) -> pd.DataFrame:
    w = wide.copy()
    for cond in ("static", "dynamic"):
        w[f"{cond}_in"] = w[f"{cond}_gen_in"] + w[f"{cond}_ans_in"]
        w[f"{cond}_out"] = w[f"{cond}_gen_out"] + w[f"{cond}_ans_out"]
        w[f"{cond}_tokens"] = w[f"{cond}_in"] + w[f"{cond}_out"]

    def price_of(model, key):
        return prices[model][key]

    def row_cost(r, cond, part):
        ans_price = prices[r["model"]]
        gen_price = prices[PERSONA_GENERATOR] if r["scenario"] == "as_run" else ans_price
        if part == "gen":
            return cost(r[f"{cond}_gen_in"], r[f"{cond}_gen_out"], gen_price)
        return cost(r[f"{cond}_ans_in"], r[f"{cond}_ans_out"], ans_price)

    for cond in ("static", "dynamic"):
        for part in ("gen", "ans"):
            w[f"{cond}_{part}_cost_1k"] = w.apply(row_cost, axis=1, cond=cond, part=part)
        w[f"{cond}_cost_1k"] = w[f"{cond}_gen_cost_1k"] + w[f"{cond}_ans_cost_1k"]

    w["overhead_ratio_tokens"] = w["dynamic_tokens"] / w["static_tokens"]
    w["overhead_ratio_input"] = w["dynamic_in"] / w["static_in"]
    w["overhead_ratio_output"] = w["dynamic_out"] / w["static_out"]
    w["overhead_ratio_cost"] = w["dynamic_cost_1k"] / w["static_cost_1k"]
    w["delta_cost_1k"] = w["dynamic_cost_1k"] - w["static_cost_1k"]

    d_tok = w["dynamic_tokens"] - w["static_tokens"]
    d_gen_tok = (w["dynamic_gen_in"] + w["dynamic_gen_out"]) - (w["static_gen_in"] + w["static_gen_out"])
    w["gen_share_tokens"] = (d_gen_tok / d_tok).where(d_tok > 0)
    d_gen_cost = w["dynamic_gen_cost_1k"] - w["static_gen_cost_1k"]
    w["gen_share_cost"] = (d_gen_cost / w["delta_cost_1k"]).where(w["delta_cost_1k"] > 0)

    w["price_input_per_1M"] = w["model"].map(lambda m: price_of(m, "input"))
    w["price_output_per_1M"] = w["model"].map(lambda m: price_of(m, "output"))
    w["price_status"] = w["model"].map(lambda m: prices[m].get("status", ""))
    # Token columns mix tokenizers in the as_run scenario for open models; keep cost columns only there.
    mixed = (w["scenario"] == "as_run") & (w["model"] != PERSONA_GENERATOR)
    tok_cols = [c for c in w.columns if re.search(r"(_in|_out|_reasoning|_tokens|ratio_tokens|ratio_input|"
                                                  r"ratio_output|share_tokens)$", c)]
    w.loc[mixed, tok_cols] = np.nan
    return w


# ----------------------------------------------------------------------------------------------------------------
# LaTeX
# ----------------------------------------------------------------------------------------------------------------
def fmt(x, spec):
    return "--" if pd.isna(x) else format(x, spec)


def latex_table(summary: pd.DataFrame) -> str:
    s = summary[(summary["scenario"] == "self") & (summary["length"] == "all")].set_index(["model", "dataset"])
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{l rrr rrr}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Closed format (MMLU-Pro, MATH)} & \multicolumn{3}{c}{Open format (FLORES, IFBench, AlpacaEval)} \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
        r"Model & Tok.\ ratio & Gen.\ share & $\Delta$\$/1k & Tok.\ ratio & Gen.\ share & $\Delta$\$/1k \\",
        r"\midrule",
    ]
    models = [m for m in MODEL_ORDER if m in s.index.get_level_values(0)]
    for i, m in enumerate(models):
        cells = [m.replace("_", r"\_")]
        for grp in ("closed", "open"):
            if (m, grp) not in s.index:
                cells += ["--"] * 3
                continue
            r = s.loc[(m, grp)]
            cells += [fmt(r["overhead_ratio_tokens"], ".2f") + r"$\times$",
                      fmt(100 * r["gen_share_tokens"], ".0f") + r"\%" if pd.notna(r["gen_share_tokens"]) else "--",
                      fmt(r["delta_cost_1k"], ".3f")]
        lines.append(" & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Inference overhead of dynamic vs.\ static personas, averaged over the short, medium and long "
        r"variants and (unweighted) over datasets. \emph{Tok.\ ratio}: total tokens (input + output, both calls) "
        r"per question, dynamic / static. \emph{Gen.\ share}: fraction of the extra tokens caused by the "
        r"persona-generation call (the rest is from longer system prompts and changed answer lengths). "
        r"$\Delta$\$/1k: extra USD per 1{,}000 questions, assuming each model generates its own personas. "
        r"Tokens counted with each model's tokenizer; GPT models use exact API usage incl.\ reasoning tokens. "
        r"\textbf{Prices are placeholders (TO VERIFY).}}",
        r"\label{tab:persona-cost-overhead}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="*", default=MODEL_ORDER)
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--prices", type=Path, default=Path("config_prices.json"))
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    load_dotenv()  # HF_TOKEN for gated tokenizers (Llama, Gemma)
    prices = load_prices(args.prices)
    usage = load_api_usage()
    log.info("Loaded %d API usage records", len(usage))

    frames = []
    for model in args.models:
        for dataset in args.datasets:
            log.info("Counting %s / %s", model, dataset)
            for scenario, gen_model in (("self", model), ("as_run", PERSONA_GENERATOR)):
                if scenario == "as_run" and model == PERSONA_GENERATOR:
                    c = c.assign(scenario="as_run") if not c.empty else c  # identical to "self"
                else:
                    c = count_model_dataset(model, dataset, usage, gen_model)
                if not c.empty:
                    frames.append(c.assign(scenario=scenario))
    counts = pd.concat(frames, ignore_index=True)

    summary = add_overheads(add_aggregates(per_question_means(counts)), prices)
    summary["model"] = pd.Categorical(summary["model"], MODEL_ORDER, ordered=True)
    summary["dataset"] = pd.Categorical(summary["dataset"], DATASETS + ["closed", "open"], ordered=True)
    summary["length"] = pd.Categorical(summary["length"], LENGTHS + ["all"], ordered=True)
    summary = summary.sort_values(["scenario", "model", "dataset", "length"], ascending=[False, True, True, True])
    lead = ["model", "scenario", "dataset", "format", "length", "n_questions"]
    summary = summary[lead + [c for c in summary.columns if c not in lead]]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out_dir / "persona_cost_overhead.csv", index=False, float_format="%.4f")
    (args.out_dir / "persona_cost_overhead.tex").write_text(latex_table(summary))
    log.info("Wrote %s and %s", args.out_dir / "persona_cost_overhead.csv", args.out_dir / "persona_cost_overhead.tex")


if __name__ == "__main__":
    main()
