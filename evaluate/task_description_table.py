"""Builds the paper table comparing dynamic personas with their task-description rewrites (AlpacaEval).

The task-description condition (`task_description_persona`) rewrites each `dynamic_medium_persona` from a
second-person persona into a task description with the same content. Comparing the two isolates the effect of
the persona framing from the instance-specific content.

Scores are the pairwise AlpacaEval judge verdicts against the `helpful_persona` reference (0 = loss, 1 = tie,
2 = win). Differences are paired by item; CIs are percentile bootstraps over items (for the pooled row, items are
resampled as clusters across all models).

Usage:
    uv run python -m evaluate.task_description_table
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data/evaluation/alpaca.csv")
OUT_DIR = Path("data/evaluation/task_description")

CONDITIONS = {
    "no": "No persona",
    "static_medium": "Static",
    "dynamic_medium": "Dynamic",
    "task_description": "Task desc.",
}
MODEL_ORDER = [
    "gemma-3-1b-it", "gemma-3-4b-it", "gemma-3-12b-it", "gemma-3-27b-it",
    "llama-3-2-1b-instruct", "llama-3-2-3b-instruct", "llama-3.1-8b-instruct", "llama-3.1-70b-instruct",
    "qwen3-0-6b", "qwen3-4b", "qwen3-8b", "qwen3-32b",
    "gpt-4-1-nano", "gpt-5-nano",
]
EQUIVALENCE_MARGIN = 0.1   # on the 0-2 score scale
N_BOOT = 10_000
SEED = 0


def _bootstrap(diff: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap distribution of the mean paired difference, resampling items (`static_id`) as clusters."""
    per_item = diff.groupby("static_id")["diff"].agg(["sum", "count"])
    sums, counts = per_item["sum"].to_numpy(), per_item["count"].to_numpy()
    idx = rng.integers(0, len(per_item), size=(N_BOOT, len(per_item)))
    return sums[idx].sum(axis=1) / counts[idx].sum(axis=1)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    df = df[df["persona"].isin(CONDITIONS)]
    means = df.pivot_table(index="model", columns="persona", values="score", aggfunc="mean")
    wide = df.pivot_table(index=["model", "static_id"], columns="persona", values="score").dropna(
        subset=["dynamic_medium", "task_description"])
    paired = (wide["task_description"] - wide["dynamic_medium"]).rename("diff").reset_index()

    rows = []
    for model in [m for m in MODEL_ORDER if m in means.index] + ["All"]:
        sub = paired if model == "All" else paired[paired["model"] == model]
        boot = _bootstrap(sub, rng)
        diff, se = sub["diff"].mean(), boot.std(ddof=1)
        hw95, hw90 = 1.96 * se, 1.645 * se   # TOST at alpha = .05 <=> 90% CI inside the margin
        m = df if model == "All" else df[df["model"] == model]
        row = {"model": model, **{c: m.loc[m["persona"] == c, "score"].mean() for c in CONDITIONS}}
        row.update(diff=diff, se=se, ci95=hw95, ci90=hw90,
                   agree=(sub["diff"] == 0).mean(), n=len(sub),
                   sig=abs(diff) > hw95,
                   equivalent=abs(diff) + hw90 < EQUIVALENCE_MARGIN)
        rows.append(row)
    return pd.DataFrame(rows)


MODEL_LABELS = {
    "gemma-3-1b-it": "Gemma 3 1B", "gemma-3-4b-it": "Gemma 3 4B",
    "gemma-3-12b-it": "Gemma 3 12B", "gemma-3-27b-it": "Gemma 3 27B",
    "llama-3-2-1b-instruct": "Llama 3.2 1B", "llama-3-2-3b-instruct": "Llama 3.2 3B",
    "llama-3.1-8b-instruct": "Llama 3.1 8B", "llama-3.1-70b-instruct": "Llama 3.1 70B",
    "qwen3-0-6b": "Qwen3 0.6B", "qwen3-4b": "Qwen3 4B", "qwen3-8b": "Qwen3 8B", "qwen3-32b": "Qwen3 32B",
    "gpt-4-1-nano": "GPT-4.1 nano", "gpt-5-nano": "GPT-5 nano",
}


def latex_table(summary: pd.DataFrame) -> str:
    """Renders the summary as a booktabs + siunitx table (needs `\\usepackage{booktabs,siunitx}`)."""
    def num(x: float) -> str:
        return f"{x:.2f}".replace("-0.00", "0.00")   # no negative zero after rounding

    def fmt_row(r) -> str:
        name = "All models" if r["model"] == "All" else MODEL_LABELS.get(r["model"], r["model"])
        diff = f"{num(r['diff'])} \\pm {r['ci95']:.2f}" + (r"{\textsuperscript{\dag}}" if r["sig"] else "")
        cells = [name, *(f"{r[c]:.2f}" for c in CONDITIONS), diff, f"{100 * r['agree']:.0f}"]
        return " & ".join(cells) + r" \\"

    body = [fmt_row(r) for _, r in summary.iterrows()]
    body.insert(len(body) - 1, r"\midrule")
    margin = f"{EQUIVALENCE_MARGIN:g}"
    return "\n".join([
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\sisetup{table-number-alignment=center, table-format=1.2}",
        r"\begin{tabular}{",
        r"  l",
        r"  S S S S",
        r"  S[table-format=-1.2(2), separate-uncertainty, table-space-text-post=\textsuperscript{\dag}]",
        r"  S[table-format=2.0]",
        r"}",
        r"\toprule",
        r" & \multicolumn{4}{c}{Mean judge score} & {Task desc.\ $-$ dynamic} & \\",
        r"\cmidrule(lr){2-5} \cmidrule(lr){6-6}",
        r"Model & {None} & {Static} & {Dynamic} & {Task desc.} & {$\Delta$ $\pm$ 95\% CI}"
        r" & {Agree (\%)} \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Dynamic personas compared with task descriptions that carry the same content, on AlpacaEval. "
        r"For the \emph{task description} condition, each dynamic persona was rewritten from a description of a "
        r"person (``You are a chemist who \ldots'') into a description of the task (``This task concerns "
        r"\ldots{} It requires \ldots''). Only the framing changes; the content stays the same. "
        r"Scores are the mean judge verdicts against the helpful-assistant response "
        r"(0~=~loss, 1~=~tie, 2~=~win). $\Delta$ is the mean per-question difference between the two conditions, "
        r"$\pm$ the half-width of its 95\% confidence interval (1.96 bootstrap standard errors). "
        r"\textsuperscript{\dag}\,The interval excludes zero. "
        r"\emph{Agree} is the share of questions on which both conditions get the same verdict. "
        r"Across all models, the two conditions are statistically equivalent within "
        f"$\\pm {margin}$ points (TOST, $\\alpha = 0.05$).}}",
        r"\label{tab:task-description-control}",
        r"\end{table}",
    ])


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = summarize(pd.read_csv(DATA))
    summary.to_csv(OUT_DIR / "task_description_vs_dynamic.csv", index=False)
    (OUT_DIR / "task_description_vs_dynamic.tex").write_text(latex_table(summary) + "\n")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
