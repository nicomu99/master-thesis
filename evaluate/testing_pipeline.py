"""Pipeline to run statistical tests on evaluation datasets."""
from typing import Callable, Literal

import re
import argparse
from pathlib import Path

import pandas as pd
from scipy.stats import chi2
from statsmodels.stats.multitest import multipletests

from evaluate.sig_testing import (
    test_binary_baseline,
    test_ordinal_baseline,
    test_binary_length,
    test_ordinal_length,
    test_binary_length_by_model,
    test_ordinal_length_by_model,
    test_binary_teacher,
    test_ordinal_teacher,
    test_binary_teacher_by_model,
    test_ordinal_teacher_by_model,
    test_binary_static_vs_dynamic,
    test_ordinal_static_vs_dynamic,
    test_binary_static_vs_dynamic_by_model,
    test_ordinal_static_vs_dynamic_by_model
)

from inference.utils import logging

log = logging.getLogger(__name__)
log.setLevel(logging.DEBUG)


_CATEGORY_COLUMN_BY_DATASET = {
    "mmlu-pro": "category",
    "MATH": "subject",
    "MATH_judgment": "subject",
    "flores": "iso_639_3",
}

# Datasets scored by the pairwise LLM judge (0 = reference better, 1 = equal, 2 = persona better).
_ORDINAL_DATASETS = {"flores", "alpaca", "MATH_judgment"}

# Multiple testing correction: Benjamini-Hochberg (controls the false discovery rate).
MULTITEST_METHOD = "fdr_bh"

# Model terms that are the hypotheses of a suite. All other terms (intercept, model dummies, ordinal
# thresholds) are nuisance parameters and are not corrected. `None` means: the persona terms.
_HYPOTHESIS_TERMS = {
    "baseline": None,
    "length": {"length"},
    "teacher": {"level"},
    "static_vs_dynamic": {"is_dynamic"},
}


def _persona_terms() -> set[str]:
    from inference.persona_registry import PersonaRegistry
    return {name.replace("_persona", "") for name in PersonaRegistry().get_names()}


def adjust_pvalues(df: pd.DataFrame, suite: str, method: str = MULTITEST_METHOD) -> pd.DataFrame:
    """Adds multiple-testing adjusted p-values to a suite's results.

    Families: one family per suite (research question) and test level. For suites with dataset- and
    category-level tests, the two levels are separate families. Per-model suites (`*_model`) and
    likelihood-ratio suites (`*_lr`) form one family each.

    Adds the columns `family` and `pvalue_adj`; both are empty for rows that are not a hypothesis.

    Args:
        df (pd.DataFrame): Results of one suite.
        suite (str): Suite name, e.g. "baseline", "length_model" or "teacher_model_lr".
        method (str): Method passed to `statsmodels.stats.multitest.multipletests`.

    Returns:
        pd.DataFrame: The results with the added columns.
    """
    df = df.copy()
    pvalues = pd.to_numeric(df["pvalue"], errors="coerce")

    if suite.endswith("_lr"):
        is_hypothesis = pvalues.notna()
    else:
        base_suite = suite.removesuffix("_model")
        terms = _HYPOTHESIS_TERMS[base_suite]
        if terms is None:
            terms = _persona_terms()
        is_hypothesis = df["term"].isin(terms) & pvalues.notna()

    if suite.endswith(("_model", "_lr")) or "category" not in df.columns:
        level = pd.Series("all", index=df.index)
    else:
        level = df["category"].isna().map({True: "dataset", False: "category"})
    family = suite + ":" + level

    df["family"] = family.where(is_hypothesis)
    df["pvalue_adj"] = pd.Series(pd.NA, index=df.index, dtype="Float64")
    for family_name, idx in df[is_hypothesis].groupby("family").groups.items():
        _, adjusted, _, _ = multipletests(pvalues.loc[idx].to_numpy(dtype=float), method=method)
        df.loc[idx, "pvalue_adj"] = adjusted
        log.info("%s: %d tests, %d significant before / %d after correction", family_name, len(idx),
                 (pvalues.loc[idx] < 0.05).sum(), (adjusted < 0.05).sum())
    return df


def _baseline_test_for_dataset(dataset: str) -> Callable:
    if dataset in _ORDINAL_DATASETS:
        return test_ordinal_baseline
    return test_binary_baseline


def _length_test_for_dataset(dataset: str, mode: Literal["static", "dynamic"]) -> Callable:
    if dataset in _ORDINAL_DATASETS:
        return lambda df: test_ordinal_length(df, mode)
    return lambda df: test_binary_length(df, mode)


def _length_model_test_for_dataset(dataset: str, mode: Literal["static", "dynamic"]) -> Callable:
    if dataset in _ORDINAL_DATASETS:
        return lambda df: test_ordinal_length_by_model(df, mode)
    return lambda df: test_binary_length_by_model(df, mode)


def _teacher_test_for_dataset(dataset: str) -> Callable:
    if dataset in _ORDINAL_DATASETS:
        return test_ordinal_teacher
    return test_binary_teacher


def _teacher_model_test_for_dataset(dataset: str) -> Callable:
    if dataset in _ORDINAL_DATASETS:
        return test_ordinal_teacher_by_model
    return test_binary_teacher_by_model


def _static_vs_dynamic_test_for_dataset(dataset: str) -> Callable:
    if dataset in _ORDINAL_DATASETS:
        return test_ordinal_static_vs_dynamic
    return test_binary_static_vs_dynamic


def _static_vs_dynamic_model_test_for_dataset(dataset: str) -> Callable:
    if dataset in _ORDINAL_DATASETS:
        return test_ordinal_static_vs_dynamic_by_model
    return test_binary_static_vs_dynamic_by_model


def _collect_results(
    df: pd.DataFrame,
    dataset: str,
    test_fn: Callable,
    category_name: str | None,
) -> pd.DataFrame:
    try:
        results = test_fn(df)
    except Exception as e:
        log.error("Test failed for dataset %s %s: %s", dataset, category_name, e)
        return pd.DataFrame(
            {
                "dataset": [dataset],
                "category": [category_name],
                "term": [None],
                "coef": [pd.NA],
                "stderr": [pd.NA],
                "pvalue": [pd.NA],
            }
        )

    terms = list(results.params.index)
    coef = list(results.params.values)
    stderr = _get_results(results, "bse", len(coef))
    pvalues = _get_results(results, "pvalues", len(coef))

    out = pd.DataFrame(
        {
            "term": [_clean_term(t) for t in terms],
            "coef": coef,
            "stderr": stderr,
            "pvalue": pvalues,
        }
    )
    out = out[out["term"] != "Group Var"]
    out.insert(0, "category", category_name)
    out.insert(0, "dataset", dataset)
    return out


def _collect_model_results(
    df: pd.DataFrame,
    dataset: str,
    full_test_fn: Callable,
    const_test_fn: Callable,
    category_name: str | None,
):
    full = full_test_fn(df)
    constrained = const_test_fn(df)

    lr_stat = 2 * (full.llf - constrained.llf)
    df_diff = full.df_model - constrained.df_model
    p_value = chi2.sf(lr_stat, df_diff)

    return [dataset, category_name, lr_stat, df_diff, p_value]


def _get_results(results, attr: str, count: int) -> list:
    """Safely retrieves some attribute from statsmodels return values."""
    values = getattr(results, attr, None)
    if values is None:
        return [pd.NA] * count
    if hasattr(values, "values"):
        values = values.values
    values = list(values)
    if len(values) < count:
        values.extend([pd.NA] * (count - len(values)))
    return values[:count]


def _clean_term(term: str) -> str:
    """Extract the level name from a statsmodels contrast term.

    E.g. "C(persona, Treatment(reference='no'))[T.dynamic_medium]" becomes "dynamic_medium"
    """
    m = re.search(r'\[T\.(.+)]', term)
    return m.group(1) if m else term


def _iter_csv(data_dir: Path):
    """Yields dataset name and dataframe for valid evaluation CSVs."""
    for csv_path in data_dir.iterdir():
        if csv_path.suffix != ".csv":
            continue
        df = pd.read_csv(csv_path, index_col=0)
        yield csv_path.stem, df


def run_baseline_tests(
    data_dir: str | Path = "data/evaluation",
) -> pd.DataFrame:
    """Test whether any persona has a significant effect against the "no" baseline.

    Runs on the full dataset and, for datasets with a category column also per category.

    Returns:
        pd.DataFrame: DataFrame with coefficients, standard errors, and p-values per term.
    """
    data_dir = Path(data_dir)
    results = []

    for dataset, df in _iter_csv(data_dir):
        log.debug("Running baseline test for %s", dataset)
        test_fn = _baseline_test_for_dataset(dataset)
        results.append(_collect_results(df, dataset, test_fn, None))

        category_col = _CATEGORY_COLUMN_BY_DATASET.get(dataset)
        if not category_col or category_col not in df.columns:
            continue
        for category, cat_df in df.groupby(category_col):
            results.append(_collect_results(cat_df, dataset, test_fn, category))

    if not results:
        return pd.DataFrame(
            columns=["dataset", "category", "term", "coef", "stderr", "pvalue"]
        )
    return pd.concat(results, ignore_index=True)


def run_baseline_model_tests(
    data_dir: str | Path = "data/evaluation",
) -> pd.DataFrame:
    data_dir = Path(data_dir)
    results = []

    for dataset, df in _iter_csv(data_dir):
        log.debug("Running baseline test for %s", dataset)
        for model_name, model_df in df.groupby("model"):
            log.debug("Model: %s", model_name)
            test_fn = _baseline_test_for_dataset(dataset)
            out = _collect_results(model_df, dataset, test_fn, None)
            out.insert(4, "model", model_name)
            results.append(out)

    if not results:
        return pd.DataFrame(
            columns=["dataset", "category", "model", "term", "coef", "stderr", "pvalue"]
        )
    return pd.concat(results, ignore_index=True)


def run_length_tests(
    data_dir: str | Path = "data/evaluation",
) -> pd.DataFrame:
    """Test whether persona length has a statistically significant effect on score.

    Runs separate tests for static and dynamic length variants on each dataset and also
    per category, if the dataset has any.

    Returns:
        pd.DataFrame: DataFrame with coefficients, standard errors, and p-values per term and
            `mode` column ("static" or "dynamic").
    """
    data_dir = Path(data_dir)
    results = []

    for dataset, df in _iter_csv(data_dir):
        log.debug("Running length test for %s", dataset)
        for mode in ("static", "dynamic"):
            mode: Literal["static", "dynamic"] = mode   # to silence warning
            test_fn = _length_test_for_dataset(dataset, mode)
            out = _collect_results(df, dataset, test_fn, None)
            out.insert(3, "mode", mode)
            results.append(out)

            category_col = _CATEGORY_COLUMN_BY_DATASET.get(dataset)
            if not category_col or category_col not in df.columns:
                continue
            for category, cat_df in df.groupby(category_col):
                out = _collect_results(cat_df, dataset, test_fn, category)
                out.insert(3, "mode", mode)
                results.append(out)

    if not results:
        return pd.DataFrame(
            columns=["dataset", "category", "mode", "term", "coef", "stderr", "pvalue"]
        )
    return pd.concat(results, ignore_index=True)


def run_length_model_tests(
    data_dir: str | Path = "data/evaluation",
) -> pd.DataFrame:
    """Test whether persona length has a statistically significant effect on score.

    Runs separate tests for static and dynamic length variants on each dataset and also
    per category, if the dataset has any.

    Returns:
        pd.DataFrame: DataFrame with coefficients, standard errors, and p-values per term and
            `mode` column ("static" or "dynamic").
    """
    data_dir = Path(data_dir)
    results = []

    for dataset, df in _iter_csv(data_dir):
        log.debug("Running length test for %s", dataset)
        for model_name, model_df in df.groupby("model"):
            log.debug("Model: %s", model_name)
            for mode in ("static", "dynamic"):
                mode: Literal["static", "dynamic"] = mode   # to silence warning
                test_fn = _length_test_for_dataset(dataset, mode)
                out = _collect_results(model_df, dataset, test_fn, None)
                out.insert(3, "mode", mode)
                out.insert(4, "model", model_name)
                results.append(out)

                # category_col = _CATEGORY_COLUMN_BY_DATASET.get(dataset)
                # if not category_col or category_col not in df.columns:
                #     continue
                # for category, cat_df in df.groupby(category_col):
                #     out = _collect_results(cat_df, dataset, test_fn, category)
                #     out.insert(3, "mode", mode)
                #     results.append(out)

    if not results:
        return pd.DataFrame(
            columns=["dataset", "category", "mode", "model", "term", "coef", "stderr", "pvalue"]
        )
    return pd.concat(results, ignore_index=True)


def run_length_model_lr_tests(
    data_dir: str | Path = "data/evaluation",
) -> pd.DataFrame:
    """Test whether the persona length effect significantly differs between models.

    Runs separate tests for static and dynamic length variants on each dataset and also
    per category, if the dataset has any.

    Returns:
        pd.DataFrame: DataFrame with coefficients, standard errors, and p-values per term and
            `mode` column ("static" or "dynamic").
    """
    data_dir = Path(data_dir)
    results = []

    for dataset, df in _iter_csv(data_dir):
        log.debug("Running length test for %s", dataset)
        for mode in ("static", "dynamic"):
            mode: Literal["static", "dynamic"] = mode   # to silence warning
            full_test_fn = _length_model_test_for_dataset(dataset, mode)
            const_test_fn = _length_test_for_dataset(dataset, mode)
            out = _collect_model_results(df, dataset, full_test_fn, const_test_fn, None)
            out.append(mode)
            results.append(out)

            # category_col = _CATEGORY_COLUMN_BY_DATASET.get(dataset)
            # if not category_col or category_col not in df.columns:
            #     continue
            # for category, cat_df in df.groupby(category_col):
            #     out = _collect_model_results(cat_df, dataset, full_test_fn, const_test_fn, category)
            #     out.append(mode)
            #     results.append(out)
    return pd.DataFrame(
        results,
        columns=["dataset", "category", "lr_stat", "diff", "pvalue", "mode"]
    )


def run_teacher_tests(
    data_dir: str | Path = "data/evaluation",
) -> pd.DataFrame:
    """Test whether teacher persona audience level has a statistically significant effect.

    The expertise is handled as a numeric value. Runs tests for the whole dataset
    and also per category, if the dataset has any.

    Returns:
        pd.DataFrame: DataFrame with coefficients, standard errors, and p-values per term.
    """
    data_dir = Path(data_dir)
    results = []

    for dataset, df in _iter_csv(data_dir):
        log.debug("Running teacher test for %s", dataset)
        test_fn = _teacher_test_for_dataset(dataset)
        results.append(_collect_results(df, dataset, test_fn, None))

        category_col = _CATEGORY_COLUMN_BY_DATASET.get(dataset)
        if not category_col or category_col not in df.columns:
            continue
        for category, cat_df in df.groupby(category_col):
            results.append(_collect_results(cat_df, dataset, test_fn, category))

    if not results:
        return pd.DataFrame(
            columns=["dataset", "category", "term", "coef", "stderr", "pvalue"]
        )
    return pd.concat(results, ignore_index=True)


def run_teacher_model_tests(
    data_dir: str | Path = "data/evaluation",
) -> pd.DataFrame:
    data_dir = Path(data_dir)
    results = []

    for dataset, df in _iter_csv(data_dir):
        log.debug("Running teacher test for %s", dataset)
        for model_name, model_df in df.groupby("model"):
            log.debug("Model: %s", model_name)
            test_fn = _teacher_test_for_dataset(dataset)
            out = _collect_results(model_df, dataset, test_fn, None)
            out.insert(3, "model", model_name)
            results.append(out)

            # category_col = _CATEGORY_COLUMN_BY_DATASET.get(dataset)
            # if not category_col or category_col not in df.columns:
            #     continue
            # for category, cat_df in df.groupby(category_col):
            #     results.append(_collect_results(cat_df, dataset, test_fn, category))

    if not results:
        return pd.DataFrame(
            columns=["dataset", "category", "model", "term", "coef", "stderr", "pvalue"]
        )
    return pd.concat(results, ignore_index=True)


def run_teacher_model_lr_tests(
        data_dir: str | Path = "data/evaluation",
) -> pd.DataFrame:
    data_dir = Path(data_dir)
    results = []

    for dataset, df in _iter_csv(data_dir):
        log.debug("Running teacher test for %s", dataset)
        full_test_fn = _teacher_model_test_for_dataset(dataset)
        const_test_fn = _teacher_test_for_dataset(dataset)
        out = _collect_model_results(df, dataset, full_test_fn, const_test_fn, None)
        results.append(out)

        # category_col = _CATEGORY_COLUMN_BY_DATASET.get(dataset)
        # if not category_col or category_col not in df.columns:
        #     continue
        # for category, cat_df in df.groupby(category_col):
        #     results.append(_collect_results(cat_df, dataset, test_fn, category))

    return pd.DataFrame(
        results,
        columns=["dataset", "category", "lr_stat", "diff", "pvalue"]
    )


def run_static_vs_dynamic_tests(
    data_dir: str | Path = "data/evaluation",
) -> pd.DataFrame:
    """Test whether dynamic personas perform significantly differently from static personas.

    Uses a binary is_dynamic predictor (0=static, 1=dynamic). Runs tests for the whole dataset
    and also per category, if the dataset has any.

    Returns:
        pd.DataFrame: DataFrame with coefficients, standard errors, and p-values per term.
    """
    data_dir = Path(data_dir)
    results = []

    for dataset, df in _iter_csv(data_dir):
        log.debug("Running static vs. dynamic test for %s", dataset)
        test_fn = _static_vs_dynamic_test_for_dataset(dataset)
        results.append(_collect_results(df, dataset, test_fn, None))

        category_col = _CATEGORY_COLUMN_BY_DATASET.get(dataset)
        if not category_col or category_col not in df.columns:
            continue
        for category, cat_df in df.groupby(category_col):
            results.append(_collect_results(cat_df, dataset, test_fn, category))

    if not results:
        return pd.DataFrame(
            columns=["dataset", "category", "term", "coef", "stderr", "pvalue"]
        )
    return pd.concat(results, ignore_index=True)


def run_static_vs_dynamic_model_tests(
    data_dir: str | Path = "data/evaluation",
) -> pd.DataFrame:
    data_dir = Path(data_dir)
    results = []

    for dataset, df in _iter_csv(data_dir):
        for model_name, model_df in df.groupby("model"):
            log.debug("Running static vs. dynamic test for %s", dataset)
            test_fn = _static_vs_dynamic_test_for_dataset(dataset)
            out = _collect_results(model_df, dataset, test_fn, None)
            out.insert(3, "model", model_name)
            results.append(out)

            # category_col = _CATEGORY_COLUMN_BY_DATASET.get(dataset)
            # if not category_col or category_col not in df.columns:
            #     continue
            # for category, cat_df in df.groupby(category_col):
            #     results.append(_collect_results(cat_df, dataset, test_fn, category))

    if not results:
        return pd.DataFrame(
            columns=["dataset", "category", "model", "term", "coef", "stderr", "pvalue"]
        )
    return pd.concat(results, ignore_index=True)


def run_static_vs_dynamic_model_lr_tests(
    data_dir: str | Path = "data/evaluation",
) -> pd.DataFrame:
    """Test whether dynamic personas perform significantly differently from static personas.

    Uses a binary is_dynamic predictor (0=static, 1=dynamic). Runs tests for the whole dataset
    and also per category, if the dataset has any.

    Returns:
        pd.DataFrame: DataFrame with coefficients, standard errors, and p-values per term.
    """
    data_dir = Path(data_dir)
    results = []

    for dataset, df in _iter_csv(data_dir):
        log.debug("Running static vs. dynamic test for %s", dataset)
        full_test_fn = _static_vs_dynamic_model_test_for_dataset(dataset)
        const_test_fn = _static_vs_dynamic_test_for_dataset(dataset)
        out = _collect_model_results(df, dataset, full_test_fn, const_test_fn, None)
        results.append(out)

        # category_col = _CATEGORY_COLUMN_BY_DATASET.get(dataset)
        # if not category_col or category_col not in df.columns:
        #     continue
        # for category, cat_df in df.groupby(category_col):
        #     results.append(_collect_results(cat_df, dataset, test_fn, category))

    return pd.DataFrame(
        results,
        columns=["dataset", "category", "lr_stat", "diff", "pvalue"]
    )


def run_all_tests(
    data_dir: str | Path = "data/evaluation",
    output_dir: str | Path = "data/evaluation/tests",
    suite: str = "all",
    adjust_only: bool = False,
) -> None:
    """Run test suites.

    By default, all four test suites are executed. Optionally, a single test can be chosen
    to be run. Every result file gets multiple-testing adjusted p-values (see `adjust_pvalues`).

    Args:
        data_dir (str | Path): Directory containing the evaluation CSVs.
        output_dir (str | Path): Directory where result CSVs are written.
        suite (str): Which suite to run.
        adjust_only (bool): Do not rerun the tests; only recompute the adjusted p-values of the
            existing result files.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    suites = {
        "baseline": run_baseline_tests,
        "baseline_model": run_baseline_model_tests,
        "length": run_length_tests,
        "length_model": run_length_model_tests,
        "length_model_lr": run_length_model_lr_tests,
        "teacher": run_teacher_tests,
        "teacher_model": run_teacher_model_tests,
        "teacher_model_lr": run_teacher_model_lr_tests,
        "static_vs_dynamic": run_static_vs_dynamic_tests,
        "static_vs_dynamic_model": run_static_vs_dynamic_model_tests,
        "static_vs_dynamic_model_lr": run_static_vs_dynamic_model_lr_tests
    }

    selected_suites = suites.items() if suite == "all" else [(suite, suites[suite])]

    for name, fn in selected_suites:
        path = output_dir / f"results_{name}.csv"
        if adjust_only:
            log.info("\n=== %s (adjusting existing results) ===", name)
            df = pd.read_csv(path)
            df = df.drop(columns=["family", "pvalue_adj"], errors="ignore")
        else:
            log.info("\n=== %s ===", name)
            df = fn(data_dir)
        df = adjust_pvalues(df, name)
        df.to_csv(path, index=False)
        log.info("Saved %s rows to %s", len(df), path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run evaluation test suites.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default="data/evaluation",
        help="Directory containing the evaluation CSVs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default="data/evaluation/tests",
        help="Directory where result CSVs are written.",
    )
    parser.add_argument(
        "--suite",
        choices=[
            "all", "baseline", "baseline_model",
            "length", "length_model", "length_model_lr",
            "teacher", "teacher_model", "teacher_model_lr",
            "static_vs_dynamic", "static_vs_dynamic_model", "static_vs_dynamic_model_lr"
        ],
        default="all",
        help="Which test suite to run. Defaults to %(default)s.",
    )
    parser.add_argument(
        "--adjust-only",
        action="store_true",
        help="Only recompute the multiple-testing adjusted p-values of existing result files.",
    )
    args = parser.parse_args()

    run_all_tests(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        suite=args.suite,
        adjust_only=args.adjust_only,
    )
