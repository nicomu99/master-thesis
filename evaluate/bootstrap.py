"""Cluster bootstrap confidence intervals for the evaluation plots.

The same items (``static_id``) are answered by every model under every persona, so rows sharing an item
are correlated. The cluster bootstrap resamples whole items with replacement (stratified by dataset, so
every replicate keeps the dataset composition) and recomputes the plotted statistic on each replicate.

Implementation: the long dataframe is aggregated once into per-item sums and counts for every *cell*
(a combination of ``cell_cols``, e.g. dataset x model x persona). A bootstrap replicate is a vector of
multinomial item weights, so the replicate cell sums/counts are a single matrix product. A statistic is a
function of the replicate cell sums and counts, which makes it cheap to compute pooled means, means of
means, differences against a reference persona, and so on.

Typical use::

    stat = gain_vs_reference(["persona"], reference="helpful")
    summary = cluster_bootstrap(df, stat)     # index: persona, columns: estimate, ci_low, ci_high
"""
from typing import Callable, Literal, Sequence

import numpy as np
import pandas as pd

# A statistic maps replicate cell sums and counts (rows = replicates, columns = cells as a
# MultiIndex named after ``cell_cols``) to a dataframe with one row per replicate and one column per
# quantity of interest.
Statistic = Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame]
Weighting = Literal["pooled", "equal"]


def _group_columns(frame: pd.DataFrame, keys: Sequence[str], how: Literal["sum", "mean"]) -> pd.DataFrame:
    """Aggregates the cell columns of `frame` by the column-index levels `keys`."""
    keys = list(keys)
    grouped = frame.T.groupby(level=keys[0] if len(keys) == 1 else keys, sort=False, observed=True)
    return (grouped.sum(min_count=1) if how == "sum" else grouped.mean()).T


def group_means(
    sums: pd.DataFrame,
    counts: pd.DataFrame,
    keys: Sequence[str],
    weighting: Weighting = "pooled",
) -> pd.DataFrame:
    """Means of the score per combination of `keys`.

    Args:
        sums (pd.DataFrame): Replicate cell sums.
        counts (pd.DataFrame): Replicate cell counts.
        keys (Sequence[str]): Cell levels to keep, e.g. ["persona"] or ["dataset", "persona"].
        weighting (Weighting): "pooled" averages over all rows (larger datasets weigh more; this is what
            `df.groupby(keys)["score"].mean()` computes). "equal" first computes every cell mean and then
            averages the cell means, so every remaining cell (e.g. each dataset and model) weighs the same.

    Returns:
        pd.DataFrame: One row per replicate, one column per combination of `keys`.
    """
    if weighting == "pooled":
        return _group_columns(sums, keys, "sum") / _group_columns(counts, keys, "sum")
    if weighting == "equal":
        return _group_columns(sums / counts, keys, "mean")
    raise ValueError(f"Unknown weighting {weighting!r}")


def mean_by(keys: Sequence[str], weighting: Weighting = "pooled") -> Statistic:
    """Statistic: mean score per combination of `keys` (see `group_means`)."""
    def statistic(sums: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
        return group_means(sums, counts, keys, weighting)
    return statistic


def gain_vs_reference(
    keys: Sequence[str],
    reference: str = "helpful",
    persona_level: str = "persona",
    weighting: Weighting = "pooled",
    drop_reference: bool = True,
) -> Statistic:
    """Statistic: mean score of every persona minus the mean score of the reference persona.

    The difference is computed inside every replicate, so the CI accounts for the pairing of persona and
    reference on the same items.

    Args:
        keys (Sequence[str]): Cell levels to keep; must contain `persona_level`.
        reference (str): Reference persona.
        persona_level (str): Name of the persona level.
        weighting (Weighting): See `group_means`.
        drop_reference (bool): Drop the (all-zero) reference column from the output.

    Returns:
        Statistic: The statistic.
    """
    keys = list(keys)
    if persona_level not in keys:
        raise ValueError(f"`keys` must contain {persona_level!r}")

    def statistic(sums: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
        means = group_means(sums, counts, keys, weighting)
        other_keys = [k for k in keys if k != persona_level]
        if other_keys:
            ref = means.xs(reference, axis=1, level=persona_level)
            ref = ref.reindex(means.columns.droplevel(persona_level), axis=1)
            ref.columns = means.columns
        else:
            ref = pd.DataFrame(
                np.repeat(means[[reference]].to_numpy(), means.shape[1], axis=1),
                index=means.index, columns=means.columns)
        gains = means - ref
        if drop_reference:
            persona_values = gains.columns.get_level_values(persona_level)
            gains = gains.loc[:, persona_values != reference]
        return gains
    return statistic


def bootstrap_pvalues(replicates: pd.DataFrame, null_value: float = 0.0) -> pd.Series:
    """Two-sided bootstrap p-values for H0: statistic == `null_value`.

    p = 2 * min(P(rep <= null), P(rep >= null)), with the usual +1 correction so that p > 0.

    Args:
        replicates (pd.DataFrame): Replicate statistics as returned by
            `cluster_bootstrap(..., return_replicates=True)`.
        null_value (float): Value of the statistic under the null hypothesis.

    Returns:
        pd.Series: One p-value per column of `replicates`.
    """
    n = replicates.notna().sum()
    below = (replicates <= null_value).sum()
    above = (replicates >= null_value).sum()
    p = 2 * (pd.concat([below, above], axis=1).min(axis=1) + 1) / (n + 1)
    return p.clip(upper=1.0)


def _aggregate_clusters(
    df: pd.DataFrame,
    value_col: str,
    cell_cols: Sequence[str],
    cluster_col: str,
    strata_col: str,
) -> tuple[np.ndarray, np.ndarray, pd.MultiIndex, np.ndarray]:
    """Builds the per-cluster cell sums/counts matrices (clusters x cells)."""
    data = df.dropna(subset=[value_col])
    clusters = data[[strata_col, cluster_col]].drop_duplicates()
    if clusters[cluster_col].duplicated().any():
        raise ValueError(f"Every {cluster_col!r} must belong to exactly one {strata_col!r}.")
    clusters = clusters.sort_values([strata_col, cluster_col]).reset_index(drop=True)
    cluster_pos = pd.Series(np.arange(len(clusters)), index=clusters[cluster_col])

    cells = data.groupby(list(cell_cols), sort=True, observed=True).size().index
    if not isinstance(cells, pd.MultiIndex):
        cells = pd.MultiIndex.from_arrays([cells], names=list(cell_cols))
    cell_pos = pd.Series(np.arange(len(cells)), index=cells)

    rows = cluster_pos.loc[data[cluster_col]].to_numpy()
    cols = cell_pos.loc[pd.MultiIndex.from_frame(data[list(cell_cols)])].to_numpy()
    sums = np.zeros((len(clusters), len(cells)))
    counts = np.zeros((len(clusters), len(cells)))
    np.add.at(sums, (rows, cols), data[value_col].to_numpy(dtype=float))
    np.add.at(counts, (rows, cols), 1.0)
    return sums, counts, cells, clusters[strata_col].to_numpy()


def cluster_bootstrap(
    df: pd.DataFrame,
    statistic: Statistic,
    value_col: str = "score",
    cell_cols: Sequence[str] = ("dataset", "model", "persona"),
    cluster_col: str = "static_id",
    strata_col: str = "dataset",
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 0,
    batch_size: int = 250,
    return_replicates: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Point estimates and percentile CIs from a cluster bootstrap over items.

    Items (`cluster_col`) are resampled with replacement within each stratum (`strata_col`), keeping all
    rows of a drawn item (all models and personas). The statistic is evaluated on the original data for the
    point estimate and on every replicate for the CI.

    Args:
        df (pd.DataFrame): Long dataframe with one row per item x model x persona (or other cells).
        statistic (Statistic): Function of replicate cell sums and counts, e.g. `mean_by` or
            `gain_vs_reference`.
        value_col (str): Column holding the score.
        cell_cols (Sequence[str]): Columns defining the cells a statistic can group by. Add any
            column you want to group by later (e.g. a model size column).
        cluster_col (str): Item identifier.
        strata_col (str): Column to stratify the resampling by. Every item must belong to one stratum.
        n_boot (int): Number of bootstrap replicates.
        ci (float): Confidence level of the percentile interval.
        seed (int): Seed of the random generator.
        batch_size (int): Replicates per matrix product (bounds memory use).
        return_replicates (bool): Additionally return the replicate statistics.

    Returns:
        pd.DataFrame: Index = the statistic's columns; columns "estimate", "ci_low", "ci_high".
        If `return_replicates`, a tuple (summary, replicates).
    """
    cell_cols = list(cell_cols)
    if strata_col not in df.columns:
        raise ValueError(f"Column {strata_col!r} not found.")
    sums, counts, cells, strata = _aggregate_clusters(df, value_col, cell_cols, cluster_col, strata_col)

    def evaluate(weights: np.ndarray) -> pd.DataFrame:
        rep_sums = pd.DataFrame(weights @ sums, columns=cells)
        rep_counts = pd.DataFrame(weights @ counts, columns=cells)
        with np.errstate(invalid="ignore", divide="ignore"):
            return statistic(rep_sums, rep_counts)

    estimate = evaluate(np.ones((1, len(strata)))).iloc[0]

    rng = np.random.default_rng(seed)
    strata_positions = [np.flatnonzero(strata == s) for s in pd.unique(strata)]
    replicates = []
    for start in range(0, n_boot, batch_size):
        size = min(batch_size, n_boot - start)
        weights = np.zeros((size, len(strata)))
        for positions in strata_positions:
            n = len(positions)
            weights[:, positions] = rng.multinomial(n, np.full(n, 1.0 / n), size=size)
        replicates.append(evaluate(weights))
    replicates = pd.concat(replicates, ignore_index=True)

    alpha = (1.0 - ci) / 2.0
    summary = pd.DataFrame({
        "estimate": estimate,
        "ci_low": replicates.quantile(alpha),
        "ci_high": replicates.quantile(1.0 - alpha),
    })
    if return_replicates:
        return summary, replicates
    return summary
