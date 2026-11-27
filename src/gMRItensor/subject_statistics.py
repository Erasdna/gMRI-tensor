"""Covariate-adjusted tests of the subject coefficients (no plotting).

Per component, a linear model of the coefficient tests each primary
variable (e.g. diagnosis, sex, age) with the other primary variables as
nuisance, and each clinical variable with all primary variables as
nuisance; on request, a clinical variable's slope within each group of a
categorical primary variable and the slopes' differences
(`interaction_effects`). p-values are Freedman-Lane permutation p-values of
the term's partial F (Freedman & Lane 1983; Winkler et al. 2014),
BH-corrected per table (`add_fdr`). `docs/subject-statistics.md` explains
every column.
"""
import itertools
from collections.abc import Collection
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from typing import Any
from typing import NamedTuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import f as f_distribution
from scipy.stats import norm
from scipy.stats import pearsonr
from statsmodels.stats.multitest import multipletests

#: The columns of a `primary_effects` / `clinical_effects` table.
COLUMNS = (
    "component",
    "term",
    "level",
    "n",
    "covariates",
    "estimate",
    "ci_low",
    "ci_high",
    "standardised",
    "std_kind",
    "partial_r2",
    "partial_r",
    "partial_r_ci_low",
    "partial_r_ci_high",
    "vif",
    "r_unadjusted",
    "r_unadjusted_ci_low",
    "r_unadjusted_ci_high",
    "p_unadjusted",
    "p_parametric",
    "p_perm",
    "p_fdr",
    "significant",
    "note",
)
#: The columns of an `interaction_effects` table: `COLUMNS` with `test`.
INTERACTION_COLUMNS = (*COLUMNS[:2], "test", *COLUMNS[2:])
#: Permuted residuals are scored this many permutations at a time.
_CHUNK = 1000


def permutations(n: int, n_permutations: int, seed: int) -> np.ndarray:
    """`(n_permutations, n)` row orders, the same for the same `n` and
    `seed`, so every test on one sample shares them."""
    rng = np.random.default_rng(seed)
    return rng.permuted(np.tile(np.arange(n), (n_permutations, 1)), axis=1)


def _residual_maker(matrix: np.ndarray) -> np.ndarray:
    return np.eye(len(matrix)) - matrix @ np.linalg.pinv(matrix)


def freedman_lane(
    y: np.ndarray,
    nuisance: np.ndarray,
    effect: np.ndarray,
    orders: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Partial F of the `effect` columns given the `nuisance` columns, and
    its Freedman-Lane permutation p-value, per column of `y`.

    The residuals of `y` on `nuisance` alone are permuted by each row of
    `orders` (`permutations`), and F is recomputed for the full model;
    adding the reduced fit back is left out as it changes neither residual
    sum of squares. p = (1 + #{F* >= F}) / (1 + number of permutations).
    `nuisance` should hold the intercept. Returns `(F, p)`, one value per
    column of a 2-D `y` and 0-d for a 1-D `y`.
    """
    y = np.asarray(y, dtype=float)
    ys = y.reshape(len(y), -1)
    full = np.column_stack([nuisance, effect])
    residual_full = _residual_maker(full)
    residual_reduced = _residual_maker(nuisance)
    q = np.linalg.matrix_rank(full) - np.linalg.matrix_rank(nuisance)
    dfe = len(ys) - np.linalg.matrix_rank(full)

    def statistic(values: np.ndarray) -> np.ndarray:
        rss_full = (np.einsum("ij,...jk->...ik", residual_full, values) ** 2).sum(-2)
        rss_reduced = (np.einsum("ij,...jk->...ik", residual_reduced, values) ** 2).sum(
            -2,
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            return ((rss_reduced - rss_full) / q) / (rss_full / dfe)

    observed = statistic(ys)
    residuals = residual_reduced @ ys
    exceed = np.zeros(ys.shape[1])
    for start in range(0, len(orders), _CHUNK):
        permuted = residuals[orders[start:][:_CHUNK]]
        exceed += (statistic(permuted) >= observed * (1 - 1e-10)).sum(0)
    p = (1 + exceed) / (1 + len(orders))
    if y.ndim == 1:
        return observed[0], p[0]
    return observed, p


def _clean(
    info: pd.DataFrame,
    terms: Sequence[str],
    categorical: Collection[str],
) -> pd.DataFrame:
    """`terms` of `info`: numerical ones as floats, categorical ones as
    they are, except integer-valued floats as integers (codes read from a
    column with a blank cell). Raises `ValueError` naming a numerical
    column with a non-numeric value."""
    columns = {}
    for term in terms:
        values = info[term]
        if term in categorical:
            if pd.api.types.is_float_dtype(values) and (values.dropna() % 1 == 0).all():
                values = values.astype("Int64")
            columns[term] = values
            continue
        try:
            columns[term] = pd.to_numeric(values).astype(float)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"numerical column '{term}' has a non-numeric value ({error})",
            ) from error
    return pd.DataFrame(columns, index=info.index)


def _levels(values: pd.Series) -> list[Any]:
    return sorted(values.dropna().unique())


def design_columns(
    data: pd.DataFrame,
    terms: Sequence[str],
    categorical: Collection[str],
) -> tuple[pd.DataFrame, dict[str, dict[str, str]]]:
    """The columns of `terms` (no intercept) and, per term, its columns
    with the level each one contrasts ("" for a numerical term).

    A categorical term is treatment coded: one 0/1 column per level but the
    first sorted one, the reference, labelled "<level> vs <reference>".
    """
    blocks, labels = [], {}
    for term in terms:
        if term not in categorical:
            blocks.append(data[[term]].astype(float))
            labels[term] = {term: ""}
            continue
        levels = _levels(data[term])
        names = {f"{term}: {level} vs {levels[0]}": level for level in levels[1:]}
        blocks.append(
            pd.DataFrame(
                {
                    name: (data[term] == level).astype(float)
                    for name, level in names.items()
                },
                index=data.index,
            ),
        )
        labels[term] = {name: name.split(": ", 1)[1] for name in names}
    design = pd.concat(blocks, axis=1) if blocks else pd.DataFrame(index=data.index)
    return design, labels


def generalised_vif(design: pd.DataFrame, columns: Sequence[str]) -> float:
    """GVIF^(1/df) of `columns` against the other columns of `design`
    (Fox & Monette 1992): the ordinary VIF for one column, and on the same
    scale for a factor's columns, without inflation from its own dummies
    predicting each other. 1 when there are no other columns."""
    others = [c for c in design.columns if c not in columns]
    if not others:
        return 1.0
    corr = np.corrcoef(design.to_numpy(dtype=float), rowvar=False)
    tested = [design.columns.get_loc(c) for c in columns]
    rest = [design.columns.get_loc(c) for c in others]
    gvif = (
        np.linalg.det(corr[np.ix_(tested, tested)])
        * np.linalg.det(corr[np.ix_(rest, rest)])
        / np.linalg.det(corr)
    )
    return float(gvif ** (1 / len(columns)))


def _skip_reason(
    data: pd.DataFrame,
    term: str,
    categorical: Collection[str],
    n_params: int,
) -> str:
    """Why `term` cannot be tested in `data`, or ""."""
    n = len(data)
    if term in categorical:
        counts = data[term].value_counts()
        if len(counts) < 2:
            return f"'{term}' has one level in the {n} subjects with values"
        small = [str(level) for level, count in counts.items() if count < 2]
        if small:
            return f"'{term}' level(s) {', '.join(small)} have fewer than 2 subjects"
    elif data[term].nunique() < 2:
        return f"'{term}' is constant in the {n} subjects with values"
    if n <= n_params + 2:
        return f"{n} subjects for {n_params} model parameters"
    return ""


def _empty_rows(
    k: int,
    term: str,
    levels: Sequence[str],
    n: int,
    covariates: str,
    note: str,
) -> list[dict[str, Any]]:
    return [
        {
            "component": c + 1,
            "term": term,
            "level": level,
            "n": n,
            "covariates": covariates,
            "note": note,
        }
        for c in range(k)
        for level in levels or [""]
    ]


def _block_rows(
    y: np.ndarray,
    design: pd.DataFrame,
    tested: Sequence[str],
    orders: np.ndarray,
) -> list[dict[str, Any]]:
    """The `tested` columns of `design` (no intercept) against all its
    other columns: per component (column of `y`) and tested column, the OLS
    `estimate`, CI and `p_parametric`, and the block's `partial_r2`, `vif`
    and Freedman-Lane `p_perm`. Each row also holds its `column` and the
    residual SD `sigma`, for the caller to pop."""
    n, k = y.shape
    intercept = np.ones((n, 1))
    full = np.column_stack([intercept, design.to_numpy()])
    reduced = np.column_stack(
        [intercept, design.drop(columns=list(tested)).to_numpy()],
    )
    _, p_perm = freedman_lane(y, reduced, design[list(tested)].to_numpy(), orders)
    rss_full = ((_residual_maker(full) @ y) ** 2).sum(0)
    rss_reduced = ((_residual_maker(reduced) @ y) ** 2).sum(0)
    partial_r2 = (rss_reduced - rss_full) / rss_reduced
    vif = generalised_vif(design, tested)
    exog = pd.DataFrame(full, columns=["intercept", *design.columns])

    rows = []
    for c in range(k):
        fit = sm.OLS(y[:, c], exog).fit()
        for column in tested:
            ci_low, ci_high = fit.conf_int().loc[column]
            rows.append(
                {
                    "component": c + 1,
                    "column": column,
                    "sigma": np.sqrt(fit.mse_resid),
                    "estimate": float(fit.params[column]),
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "partial_r2": partial_r2[c],
                    "vif": vif,
                    "p_parametric": float(fit.pvalues[column]),
                    "p_perm": p_perm[c],
                },
            )
    return rows


def _correlations(
    estimate: float,
    partial_r2: float,
    dfe: int,
    x: np.ndarray,
    y: np.ndarray,
) -> dict[str, float]:
    """`partial_r`, signed by `estimate`, and `r_unadjusted` (Pearson r of
    `x` and `y`), each with its 95% Fisher-z interval: `partial_r`'s with
    `dfe - 1` = n - 3 - the number of covariate columns, `dfe` being the
    full model's residual degrees of freedom; `r_unadjusted`'s with
    `len(x) - 3` (SciPy's; -1 to 1 for 3 subjects)."""
    partial_r = float(np.sign(estimate) * np.sqrt(partial_r2))
    half = norm.ppf(0.975) / np.sqrt(dfe - 1)
    with np.errstate(divide="ignore"):
        z = np.arctanh(partial_r)
    unadjusted = pearsonr(x, y)
    interval = unadjusted.confidence_interval(0.95)
    return {
        "partial_r": partial_r,
        "partial_r_ci_low": float(np.tanh(z - half)),
        "partial_r_ci_high": float(np.tanh(z + half)),
        "r_unadjusted": float(unadjusted.statistic),
        "r_unadjusted_ci_low": float(interval.low),
        "r_unadjusted_ci_high": float(interval.high),
    }


def _term_rows(
    y: np.ndarray,
    data: pd.DataFrame,
    term: str,
    nuisance: Sequence[str],
    categorical: Collection[str],
    orders: np.ndarray,
    note: str,
) -> list[dict[str, Any]]:
    """Rows of `term` tested against `nuisance` in the complete cases
    `data`, one per component (column of `y`) and contrast."""
    n, k = y.shape
    covariates = " + ".join(nuisance)
    design, labels = design_columns(data, [*nuisance, term], categorical)
    tested = list(labels[term])
    n_params = design.shape[1] + 1
    reason = _skip_reason(data, term, categorical, n_params)
    full = np.column_stack([np.ones(n), design.to_numpy()])
    if not reason and np.linalg.matrix_rank(full) < full.shape[1]:
        reason = f"'{term}' is collinear with {covariates or 'the intercept'}"
    if reason:
        levels = [labels[term][c] for c in tested]
        return _empty_rows(
            k,
            term,
            levels,
            n,
            covariates,
            "; ".join(filter(None, [note, reason])),
        )

    effect = design[tested].to_numpy()
    _, p_unadjusted = freedman_lane(y, np.ones((n, 1)), effect, orders)
    rows = _block_rows(y, design, tested, orders)
    for row in rows:
        c = row["component"] - 1
        sigma = row.pop("sigma")
        row |= {
            "term": term,
            "level": labels[term][row.pop("column")],
            "n": n,
            "covariates": covariates,
            "p_unadjusted": p_unadjusted[c],
            "note": note,
        }
        if term in categorical:
            row["standardised"] = row["estimate"] / sigma
            row["std_kind"] = "d"
        else:
            x = data[term].to_numpy(dtype=float)
            row["standardised"] = row["estimate"] * x.std(ddof=1) / y[:, c].std(ddof=1)
            row["std_kind"] = "beta"
            row |= _correlations(
                row["estimate"],
                row["partial_r2"],
                n - n_params,
                x,
                y[:, c],
            )
    return rows


class _Sample(NamedTuple):
    """One `(term, nuisance)` test: the subjects with every value it needs
    (`data`, their coefficient rows `y`), the permutation `orders`, and a
    `note` naming nuisance terms left out as constant there."""

    term: str
    nuisance: list[str]
    data: pd.DataFrame
    y: np.ndarray
    orders: np.ndarray
    note: str


def _samples(
    coefficients: np.ndarray,
    info: pd.DataFrame,
    tests: Sequence[tuple[str, Sequence[str]]],
    categorical: Collection[str],
    n_permutations: int,
    seed: int,
) -> Iterator[_Sample]:
    """A `_Sample` per `(term, nuisance)` in `tests`, in the subjects with
    every value it needs; a nuisance term that is constant there is left
    out with a note."""
    coefficients = np.asarray(coefficients, dtype=float)
    if len(coefficients) != len(info):
        raise ValueError(
            f"{len(coefficients)} coefficient rows but {len(info)} subject-info rows",
        )
    terms = list(
        dict.fromkeys(t for term, nuisance in tests for t in [term, *nuisance]),
    )
    data = _clean(info, terms, categorical)
    for term, nuisance in tests:
        complete = data[[term, *nuisance]].notna().all(axis=1).to_numpy()
        sample = data[complete]
        constant = [t for t in nuisance if sample[t].nunique() < 2]
        note = (
            f"not adjusted for {', '.join(constant)} (constant in these subjects)"
            if constant
            else ""
        )
        yield _Sample(
            term,
            [t for t in nuisance if t not in constant],
            sample,
            coefficients[complete],
            permutations(int(complete.sum()), n_permutations, seed),
            note,
        )


def _effects(
    coefficients: np.ndarray,
    info: pd.DataFrame,
    tests: Sequence[tuple[str, Sequence[str]]],
    categorical: Collection[str],
    n_permutations: int,
    seed: int,
) -> pd.DataFrame:
    """One `_term_rows` per `(term, nuisance)` in `tests` (`_samples`)."""
    rows = []
    for sample in _samples(
        coefficients,
        info,
        tests,
        categorical,
        n_permutations,
        seed,
    ):
        rows += _term_rows(
            sample.y,
            sample.data,
            sample.term,
            sample.nuisance,
            categorical,
            sample.orders,
            sample.note,
        )
    table = pd.DataFrame(rows).reindex(columns=COLUMNS)
    table = table.sort_values("component", kind="stable", ignore_index=True)
    table["note"] = table["note"].fillna("")
    table["std_kind"] = table["std_kind"].fillna("")
    return table


def primary_effects(
    coefficients: np.ndarray,
    info: pd.DataFrame,
    primary: Sequence[str],
    categorical: Collection[str],
    n_permutations: int = 10000,
    seed: int = 0,
) -> pd.DataFrame:
    """Each `primary` term per component, adjusted for the other primary
    terms, in the subjects with every primary value.

    `coefficients` is `(n_subjects, n_components)` and `info` holds the
    same subjects in the same order. Terms in `categorical` are treatment
    coded against their first sorted level; the others must be numeric.
    Returns one row per component and term (per contrast for a factor) with
    the `COLUMNS` but `p_fdr` and `significant` (`add_fdr`).
    """
    tests = [(term, [t for t in primary if t != term]) for term in primary]
    return _effects(coefficients, info, tests, categorical, n_permutations, seed)


def clinical_effects(
    coefficients: np.ndarray,
    info: pd.DataFrame,
    clinical: Sequence[str],
    primary: Sequence[str],
    categorical: Collection[str],
    n_permutations: int = 10000,
    seed: int = 0,
) -> pd.DataFrame:
    """Each `clinical` term per component, adjusted for all `primary`
    terms, in the subjects with that clinical value and every primary one.
    Arguments and rows as in `primary_effects`."""
    tests = [(term, list(primary)) for term in clinical]
    return _effects(coefficients, info, tests, categorical, n_permutations, seed)


def _interaction_rows(
    y: np.ndarray,
    data: pd.DataFrame,
    clinical: str,
    group: str,
    primary: Sequence[str],
    categorical: Collection[str],
    n_permutations: int,
    seed: int,
    note: str,
) -> list[dict[str, Any]]:
    """`interaction_effects` rows of one pair in its complete cases `data`:
    the slope rows per level of `group`, then, when every level has a
    slope, the difference rows."""
    n, k = y.shape
    term = f"{clinical} × {group}"
    covariates = " + ".join(primary)
    levels = _levels(data[group])
    x = data[clinical].to_numpy(dtype=float)
    members = {level: (data[group] == level).to_numpy() for level in levels}
    reasons = {}
    for level, inside in members.items():
        count = int(inside.sum())
        if count < 3:
            reasons[level] = f"{level} has fewer than 3 subjects ({count}): no slope"
        elif np.unique(x[inside]).size < 2:
            reasons[level] = f"{clinical} is constant in {level}: no slope"
    sloped = [level for level in levels if level not in reasons]
    base, _ = design_columns(data, primary, categorical)
    design = pd.concat(
        [
            base,
            pd.DataFrame(
                {f"slope in {level}": x * members[level] for level in sloped},
                index=data.index,
            ),
        ],
        axis=1,
    )
    reason = _skip_reason(data, group, categorical, design.shape[1] + 1)
    full = np.column_stack([np.ones(n), design.to_numpy()])
    if not reason and np.linalg.matrix_rank(full) < full.shape[1]:
        reason = f"'{clinical}' slopes are collinear with {covariates}"
    if reason or not sloped:
        reason = reason or "; ".join(reasons.values())
        return [
            {**row, "test": "slope"}
            for row in _empty_rows(
                k,
                term,
                [f"slope in {level}" for level in levels],
                n,
                covariates,
                "; ".join(filter(None, [note, reason])),
            )
        ]

    orders = permutations(n, n_permutations, seed)
    rows = []
    for level in levels:
        inside = members[level]
        if level in reasons:
            rows += [
                {
                    "component": c + 1,
                    "level": f"slope in {level}",
                    "n": int(inside.sum()),
                    "note": "; ".join(filter(None, [note, reasons[level]])),
                }
                for c in range(k)
            ]
            continue
        within = y[inside]
        _, p_unadjusted = freedman_lane(
            within,
            np.ones((len(within), 1)),
            x[inside, None],
            permutations(len(within), n_permutations, seed),
        )
        for row in _block_rows(y, design, [f"slope in {level}"], orders):
            c = row["component"] - 1
            row |= {
                "level": row.pop("column"),
                "n": int(inside.sum()),
                "standardised": row["estimate"]
                * x[inside].std(ddof=1)
                / within[:, c].std(ddof=1),
                "std_kind": "beta",
                **_correlations(
                    row["estimate"],
                    row["partial_r2"],
                    n - design.shape[1] - 1,
                    x[inside],
                    within[:, c],
                ),
                "p_unadjusted": p_unadjusted[c],
                "note": note,
            }
            del row["sigma"]
            rows.append(row)
    rows = [
        {**row, "term": term, "test": "slope", "covariates": covariates} for row in rows
    ]
    if len(sloped) < len(levels):
        return rows

    reference = levels[0]
    differences = pd.DataFrame(
        {f"{level} vs {reference}": x * members[level] for level in levels[1:]},
        index=data.index,
    )
    design = pd.concat(
        [base, pd.DataFrame({clinical: x}, index=data.index), differences],
        axis=1,
    )
    for row in _block_rows(y, design, list(differences.columns), orders):
        del row["sigma"]
        row |= {
            "term": term,
            "test": "difference",
            "level": row.pop("column"),
            "n": n,
            "covariates": " + ".join([clinical, *primary]),
            "note": note,
        }
        rows.append(row)
    return rows


def interaction_effects(
    coefficients: np.ndarray,
    info: pd.DataFrame,
    interactions: Sequence[tuple[str, str]],
    primary: Sequence[str],
    categorical: Collection[str],
    n_permutations: int = 10000,
    seed: int = 0,
) -> pd.DataFrame:
    """Per `(clinical, group)` pair and component: the slope of the
    numerical `clinical` column within each level of the categorical
    primary column `group`, adjusted for all `primary` terms, and the
    slope differences against `group`'s first sorted level.

    The slopes come from one model with a slope column per level
    (`clinical` times the level's indicator), each tested against all
    other columns (`test` = "slope"). A level with fewer than 3 subjects,
    or in which `clinical` is constant (e.g. 0 in every Control), gets no
    slope: an empty row with a note. When every level has a slope, the
    differences (`test` = "difference") are the same model with a common
    `clinical` slope plus a difference column per non-reference level,
    tested together. Subjects as in `clinical_effects`; rows with the
    `INTERACTION_COLUMNS` but `p_fdr` and `significant`
    (`add_interaction_fdr`).
    """
    coefficients = np.asarray(coefficients, dtype=float)
    if len(coefficients) != len(info):
        raise ValueError(
            f"{len(coefficients)} coefficient rows but {len(info)} subject-info rows",
        )
    terms = list(dict.fromkeys([*primary, *(x for x, _ in interactions)]))
    data = _clean(info, terms, categorical)
    rows = []
    for clinical, group in interactions:
        complete = data[[clinical, *primary]].notna().all(axis=1).to_numpy()
        sample = data[complete]
        constant = [t for t in primary if t != group and sample[t].nunique() < 2]
        note = (
            f"not adjusted for {', '.join(constant)} (constant in these subjects)"
            if constant
            else ""
        )
        rows += _interaction_rows(
            coefficients[complete],
            sample,
            clinical,
            group,
            [t for t in primary if t not in constant],
            categorical,
            n_permutations,
            seed,
            note,
        )
    table = pd.DataFrame(rows).reindex(columns=INTERACTION_COLUMNS)
    table = table.sort_values("component", kind="stable", ignore_index=True)
    table["note"] = table["note"].fillna("")
    table["std_kind"] = table["std_kind"].fillna("")
    return table


def add_interaction_fdr(table: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """`add_fdr` per family of an `interaction_effects` table: the slope
    rows, each its own test, and the difference rows, one test per
    component and pair (a factor's rows share it)."""
    slopes = add_fdr(
        table[table["test"] == "slope"],
        alpha,
        keys=("component", "term", "level"),
    )
    differences = add_fdr(
        table[table["test"] == "difference"],
        alpha,
        keys=("component", "term"),
    )
    table = pd.concat([slopes, differences]).loc[table.index]
    table["significant"] = table["significant"].astype(bool)
    return table


def add_fdr(
    table: pd.DataFrame,
    alpha: float = 0.05,
    keys: Sequence[str] = ("component", "term"),
    p_column: str = "p_perm",
) -> pd.DataFrame:
    """`table` with `p_fdr`, Benjamini-Hochberg over its tested rows, and
    `significant` = `p_fdr < alpha`.

    Rows sharing `keys` are one test (a factor's contrast rows share one
    `p_perm`) and count once; rows without `p_column` are left out.
    """
    table = table.copy()
    keys = list(keys)
    tests = table.dropna(subset=[p_column]).drop_duplicates(keys)
    adjusted: dict[tuple[Any, ...], float] = {}
    if len(tests):
        p_fdr = multipletests(tests[p_column], method="fdr_bh")[1]
        adjusted = dict(zip(map(tuple, tests[keys].to_numpy()), p_fdr))
    table["p_fdr"] = [
        adjusted.get(tuple(key), np.nan) for key in table[keys].to_numpy()
    ]
    table["significant"] = table["p_fdr"] < alpha
    return table


# --------------------------------------------------------------------------
# Every combination of components (`gmri stats multivariate`)

#: Most components whose subsets are all tested (2^8 - 1 = 255 subsets).
MAX_COMBINATION_COMPONENTS = 8
#: The columns of a `primary_combinations` / `clinical_combinations` table;
#: `_k` columns repeat per component number (`multivariate_columns`).
MULTIVARIATE_COLUMNS = (
    "term",
    "level",
    "components",
    "size",
    "n",
    "covariates",
    "pillai",
    "f_value",
    "df1",
    "df2",
    "p_parametric",
    "p_perm",
    "family_p_fdr",
    "alpha_within",
    "p_closed",
    "significant",
    "min_true",
    "canonical_r2",
    "canonical_r2_adj",
    "std_weight_k",
    "structure_r_k",
    "note",
)


def multivariate_columns(components: Sequence[int]) -> list[str]:
    """`MULTIVARIATE_COLUMNS` with each `_k` column once per component."""
    columns: list[str] = []
    for column in MULTIVARIATE_COLUMNS:
        if column.endswith("_k"):
            columns += [f"{column[:-1]}{c}" for c in components]
        else:
            columns.append(column)
    return columns


def component_subsets(k: int) -> list[tuple[int, ...]]:
    """Every non-empty subset of `range(k)`, by size, then in order."""
    return [
        subset
        for size in range(1, k + 1)
        for subset in itertools.combinations(range(k), size)
    ]


def pillai_subsets(
    y: np.ndarray,
    nuisance: np.ndarray,
    effect: np.ndarray,
    orders: np.ndarray,
    subsets: Sequence[Sequence[int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Pillai's trace of the `effect` columns given the `nuisance` columns,
    for each of `subsets` of the columns of `y` as one response, and its
    Freedman-Lane permutation p-value.

    As `freedman_lane`, with the rows of the reduced model's residuals
    permuted whole, so the columns of `y` keep their correlation. V = |S| -
    tr(E T^-1), with T and E the residual SSCP matrices of the reduced and
    the full model; the observed and the permuted V are computed alike. For
    one column V is the partial R^2, and p equals `freedman_lane`'s.
    Returns `(V, p)`, one value per subset.
    """
    y = np.asarray(y, dtype=float)
    residual_full = _residual_maker(np.column_stack([nuisance, effect]))
    residual_reduced = _residual_maker(nuisance)
    index = [np.asarray(subset) for subset in subsets]

    def statistic(values: np.ndarray) -> np.ndarray:
        reduced = np.einsum("ij,...jk->...ik", residual_reduced, values)
        full = np.einsum("ij,...jk->...ik", residual_full, values)
        total = np.einsum("...ji,...jk->...ik", reduced, reduced)
        error = np.einsum("...ji,...jk->...ik", full, full)
        out = np.empty(values.shape[:-2] + (len(index),))
        for i, columns in enumerate(index):
            block = (..., columns[:, None], columns)
            ratio = np.linalg.solve(total[block], error[block])
            out[..., i] = len(columns) - np.trace(ratio, axis1=-2, axis2=-1)
        return out

    observed = statistic(y)
    residuals = residual_reduced @ y
    exceed = np.zeros(len(index))
    for start in range(0, len(orders), _CHUNK):
        permuted = residuals[orders[start:][:_CHUNK]]
        exceed += (statistic(permuted) >= observed * (1 - 1e-10)).sum(0)
    return observed, (1 + exceed) / (1 + len(orders))


def pillai_f(
    pillai: float,
    size: int,
    q: int,
    dfe: int,
) -> tuple[float, float, float, float]:
    """Pillai's trace as F, for `size` responses, a `q`-column term and the
    full model's `dfe` residual degrees of freedom: `(F, df1, df2, p)`.
    Exact when `size` or `q` is 1, otherwise Pillai's approximation."""
    s = min(size, q)
    m = (abs(size - q) - 1) / 2
    half = (dfe - size - 1) / 2
    df1 = s * (2 * m + s + 1)
    df2 = s * (2 * half + s + 1)
    f_value = df2 / df1 * pillai / (s - pillai)
    return f_value, df1, df2, float(f_distribution.sf(f_value, df1, df2))


def closed_testing(
    p: Mapping[tuple[int, ...], float],
) -> dict[tuple[int, ...], float]:
    """Closed-testing adjusted p-values (Marcus, Peritz & Gabriel 1976):
    each subset's adjusted p is the largest `p` of the subsets that contain
    it. `p` holds every non-empty subset of the same components, each
    tested for the intersection of its components' nulls."""
    sets = {subset: set(subset) for subset in p}
    return {
        subset: max(p[other] for other in p if sets[subset] <= sets[other])
        for subset in p
    }


def true_discovery_bound(
    p_closed: Mapping[tuple[int, ...], float],
    level: float,
) -> dict[tuple[int, ...], int]:
    """Per subset, a lower bound on how many of its components truly go
    along with the variable, valid for all subsets at once at `level`
    (Goeman & Solari 2011): min |S - I| over the subsets I that closed
    testing does not reject (`p_closed` > `level`), the empty set
    included."""
    kept: list[set[int]] = [set()]
    kept += [set(s) for s, p in p_closed.items() if not p <= level]
    return {subset: min(len(set(subset) - i) for i in kept) for subset in p_closed}


def canonical_direction(
    y: np.ndarray,
    nuisance: np.ndarray,
    x: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """The combination of the columns of `y` that goes along best with the
    numerical column `x`, both adjusted for `nuisance`: `(r2, std_weight,
    structure_r)`.

    `r2` is the squared canonical correlation (= Pillai's trace of `x`).
    `std_weight` weighs each column per adjusted SD, sqrt(T_kk / nu) with
    nu = n - rank(nuisance), scaled so the combination has unit variance;
    `structure_r` is each column's correlation with the combination. Signed
    so that the combination rises with `x`.
    """
    residual = _residual_maker(nuisance)
    y_adjusted = residual @ np.asarray(y, dtype=float)
    x_adjusted = residual @ np.asarray(x, dtype=float)
    total = y_adjusted.T @ y_adjusted
    weights = np.linalg.solve(total, y_adjusted.T @ x_adjusted)
    variate = y_adjusted @ weights
    nu = len(x_adjusted) - np.linalg.matrix_rank(nuisance)
    spread = variate @ variate
    r2 = float((x_adjusted @ variate) ** 2 / ((x_adjusted @ x_adjusted) * spread))
    std_weight = weights * np.sqrt(np.diag(total) / nu) / np.sqrt(spread / nu)
    structure_r = (y_adjusted.T @ variate) / np.sqrt(np.diag(total) * spread)
    return r2, std_weight, structure_r


def _combination_rows(
    sample: _Sample,
    categorical: Collection[str],
    components: Sequence[int],
) -> list[dict[str, Any]]:
    """Rows of `sample.term` against every subset of the columns of
    `sample.y` (numbered `components`), one per subset. A variable whose
    model leaves too few residual df for all the columns, or whose columns
    are collinear once adjusted, is skipped whole, so the closed-testing
    lattice is complete or absent."""
    y, data, term, nuisance = sample.y, sample.data, sample.term, sample.nuisance
    n, k = y.shape
    covariates = " + ".join(nuisance)
    design, labels = design_columns(data, [*nuisance, term], categorical)
    tested = list(labels[term])
    n_params = design.shape[1] + 1
    full = np.column_stack([np.ones(n), design.to_numpy()])
    reduced = np.column_stack([np.ones(n), design.drop(columns=tested).to_numpy()])
    dfe = n - np.linalg.matrix_rank(full)
    reason = _skip_reason(data, term, categorical, n_params)
    if not reason and np.linalg.matrix_rank(full) < full.shape[1]:
        reason = f"'{term}' is collinear with {covariates or 'the intercept'}"
    if not reason and dfe < k + 2:
        reason = f"{n} subjects for {n_params} model parameters and {k} components"
    if not reason and np.linalg.matrix_rank(_residual_maker(reduced) @ y) < k:
        reason = (
            "components collinear after adjusting for "
            f"{covariates or 'the intercept'}"
        )
    one_df = len(tested) == 1
    subsets = component_subsets(k)
    base = {
        "term": term,
        "level": labels[term][tested[0]] if one_df else "",
        "n": n,
        "covariates": covariates,
    }
    names = ["+".join(str(components[i]) for i in subset) for subset in subsets]
    if reason:
        note = "; ".join(filter(None, [sample.note, reason]))
        return [
            base | {"components": name, "size": len(subset), "note": note}
            for subset, name in zip(subsets, names)
        ]

    direction = (
        ""
        if one_df
        else f"no combination direction for the {len(tested)} contrasts of '{term}'"
    )
    note = "; ".join(filter(None, [sample.note, direction]))
    effect = design[tested].to_numpy()
    pillai, p_perm = pillai_subsets(y, reduced, effect, sample.orders, subsets)
    nu = n - np.linalg.matrix_rank(reduced)
    rows = []
    for subset, name, value, p in zip(subsets, names, pillai, p_perm):
        f_value, df1, df2, p_parametric = pillai_f(value, len(subset), len(tested), dfe)
        row = base | {
            "components": name,
            "size": len(subset),
            "pillai": value,
            "f_value": f_value,
            "df1": df1,
            "df2": df2,
            "p_parametric": p_parametric,
            "p_perm": p,
            "note": note,
        }
        if one_df:
            r2, std_weight, structure_r = canonical_direction(
                y[:, list(subset)],
                reduced,
                effect[:, 0],
            )
            row["canonical_r2"] = r2
            row["canonical_r2_adj"] = 1 - (1 - r2) * nu / (nu - len(subset))
            for i, weight, correlation in zip(subset, std_weight, structure_r):
                row[f"std_weight_{components[i]}"] = weight
                row[f"structure_r_{components[i]}"] = correlation
        rows.append(row)
    return rows


def _combinations(
    coefficients: np.ndarray,
    info: pd.DataFrame,
    tests: Sequence[tuple[str, Sequence[str]]],
    categorical: Collection[str],
    n_permutations: int,
    seed: int,
    components: Sequence[int] | None,
) -> pd.DataFrame:
    """`_combination_rows` per `(term, nuisance)` in `tests` (`_samples`)."""
    k = np.asarray(coefficients).shape[1]
    components = tuple(range(1, k + 1)) if components is None else tuple(components)
    if len(components) != k:
        raise ValueError(f"{len(components)} component numbers for {k} columns")
    if k > MAX_COMBINATION_COMPONENTS:
        raise ValueError(
            f"{k} components: at most {MAX_COMBINATION_COMPONENTS} can be combined",
        )
    rows = []
    for sample in _samples(
        coefficients,
        info,
        tests,
        categorical,
        n_permutations,
        seed,
    ):
        rows += _combination_rows(sample, categorical, components)
    table = pd.DataFrame(rows).reindex(columns=multivariate_columns(components))
    table["note"] = table["note"].fillna("")
    table["significant"] = False
    return table


def primary_combinations(
    coefficients: np.ndarray,
    info: pd.DataFrame,
    primary: Sequence[str],
    categorical: Collection[str],
    n_permutations: int = 10000,
    seed: int = 0,
    components: Sequence[int] | None = None,
) -> pd.DataFrame:
    """Each `primary` term, adjusted for the other primary terms, against
    every combination of the columns of `coefficients`: one row per term and
    non-empty subset of columns (`MULTIVARIATE_COLUMNS`), with the
    selection columns left for `add_family_selection`. `components` numbers
    the columns (default 1, 2, ...). Arguments otherwise as in
    `primary_effects`."""
    tests = [(term, [t for t in primary if t != term]) for term in primary]
    return _combinations(
        coefficients,
        info,
        tests,
        categorical,
        n_permutations,
        seed,
        components,
    )


def clinical_combinations(
    coefficients: np.ndarray,
    info: pd.DataFrame,
    clinical: Sequence[str],
    primary: Sequence[str],
    categorical: Collection[str],
    n_permutations: int = 10000,
    seed: int = 0,
    components: Sequence[int] | None = None,
) -> pd.DataFrame:
    """Each `clinical` term, adjusted for all `primary` terms, against every
    combination of components; as `primary_combinations`."""
    tests = [(term, list(primary)) for term in clinical]
    return _combinations(
        coefficients,
        info,
        tests,
        categorical,
        n_permutations,
        seed,
        components,
    )


def add_family_selection(table: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """`table` (`primary_combinations` / `clinical_combinations`) with its
    error control, each variable being one family of subsets.

    Families are selected by Benjamini-Yekutieli on the all-components
    `p_perm` (`family_p_fdr`), which holds under any dependence between
    variables. Within the R selected of m families, closed testing runs at
    `alpha_within` = alpha R / (m H_m), H_m = sum 1/j (Benjamini & Bogomolov
    2014, with the Yekutieli constant): `p_closed` (`closed_testing`),
    `significant` = selected and `p_closed` <= `alpha_within`, and
    `min_true` (`true_discovery_bound`; 0 in an unselected family).
    Skipped variables get none of these.
    """
    table = table.copy()
    full = table[table["size"] == table["size"].max()]
    family = full.dropna(subset=["p_perm"]).set_index("term")["p_perm"]
    m = len(family)
    selected: set[str] = set()
    level = 0.0
    if m:
        reject, corrected = multipletests(family.to_numpy(), alpha, "fdr_by")[:2]
        table["family_p_fdr"] = table["term"].map(dict(zip(family.index, corrected)))
        selected = set(family.index[reject])
        harmonic = np.sum(1.0 / np.arange(1, m + 1))
        # The same arithmetic as statsmodels' threshold, so every selected
        # family's all-components p is at most `level`.
        level = len(selected) / float(m) / harmonic * alpha
    table["alpha_within"] = np.where(table["term"].isin(family.index), level, np.nan)
    for term, rows in table.groupby("term", sort=False):
        if term not in family.index:
            continue
        keys = [tuple(int(c) for c in name.split("+")) for name in rows["components"]]
        closed = closed_testing(dict(zip(keys, rows["p_perm"])))
        table.loc[rows.index, "p_closed"] = [closed[key] for key in keys]
        bound = (
            true_discovery_bound(closed, level)
            if term in selected
            else dict.fromkeys(keys, 0)
        )
        table.loc[rows.index, "min_true"] = [bound[key] for key in keys]
    table["significant"] = table["term"].isin(selected) & (table["p_closed"] <= level)
    return table
