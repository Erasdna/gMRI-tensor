"""Each variable against every combination of components
(`gMRItensor.subject_statistics`, `gmri stats multivariate`)."""
import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from gMRItensor.subject_statistics import add_family_selection
from gMRItensor.subject_statistics import canonical_direction
from gMRItensor.subject_statistics import clinical_combinations
from gMRItensor.subject_statistics import closed_testing
from gMRItensor.subject_statistics import component_subsets
from gMRItensor.subject_statistics import freedman_lane
from gMRItensor.subject_statistics import MULTIVARIATE_COLUMNS
from gMRItensor.subject_statistics import multivariate_columns
from gMRItensor.subject_statistics import permutations
from gMRItensor.subject_statistics import pillai_f
from gMRItensor.subject_statistics import pillai_subsets
from gMRItensor.subject_statistics import primary_combinations
from gMRItensor.subject_statistics import primary_effects
from gMRItensor.subject_statistics import true_discovery_bound
from statsmodels.multivariate.manova import MANOVA
from statsmodels.stats.multitest import multipletests

DOCS = Path(__file__).parents[1] / "docs" / "subject-statistics-multivariate.md"
PRIMARY = ["diagnosis", "sex", "age"]
CATEGORICAL = {"diagnosis", "sex", "apoe"}
SUBSETS_3 = [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)]


def _study(n: int = 40, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """Subject info and 3 components: 1 depends on diagnosis, 2 on age, 3 is
    noise. `apoe` has 3 levels. `x` moves components 1 and 2 in opposite
    directions on top of a large shared fluctuation, so it is weak in each
    component alone and strong in their combination."""
    rng = np.random.default_rng(seed)
    info = pd.DataFrame(
        {
            "diagnosis": np.repeat(["Control", "PD"], n // 2),
            "sex": np.tile(["F", "M"], n // 2),
            "age": rng.normal(65, 8, n),
            "apoe": rng.choice([2, 3, 4], n),
            "x": rng.normal(size=n),
            "noise_a": rng.normal(size=n),
            "noise_b": rng.normal(size=n),
        },
    )
    pd_ = (info["diagnosis"] == "PD").to_numpy(float)
    age = info["age"].to_numpy()
    x = info["x"].to_numpy()
    shared = rng.normal(size=n)
    coefficients = np.column_stack(
        [
            3 + 2 * pd_ + shared + 0.15 * x + rng.normal(0, 0.15, n),
            3 + 0.1 * (age - 65) + shared - 0.15 * x + rng.normal(0, 0.15, n),
            3 + rng.normal(0, 0.5, n),
        ],
    )
    return info, coefficients


def _design(info: pd.DataFrame, nuisance: list[str], effect: list[str]) -> tuple:
    """Intercept + dummy-coded `nuisance` columns, and the `effect` columns."""
    columns = {
        "diagnosis": (info["diagnosis"] == "PD").to_numpy(float),
        "sex": (info["sex"] == "M").to_numpy(float),
        "age": info["age"].to_numpy(float),
        "x": info["x"].to_numpy(float),
        "apoe": np.column_stack([info["apoe"] == 3, info["apoe"] == 4]).astype(float),
    }
    base = np.column_stack([np.ones(len(info)), *[columns[c] for c in nuisance]])
    return base, np.column_stack([columns[c] for c in effect])


def test_component_subsets_by_size() -> None:
    assert component_subsets(3) == SUBSETS_3
    assert len(component_subsets(8)) == 255


@pytest.mark.parametrize(
    "nuisance, effect",
    [(["diagnosis", "sex"], ["age"]), (["diagnosis", "sex", "age"], ["apoe"])],
)
def test_pillai_and_f_match_statsmodels_manova(
    nuisance: list[str],
    effect: list[str],
) -> None:
    info, coefficients = _study()
    base, tested = _design(info, nuisance, effect)
    n, q = len(info), tested.shape[1]
    pillai, _ = pillai_subsets(
        coefficients,
        base,
        tested,
        permutations(n, 100, 0),
        SUBSETS_3,
    )
    exog = np.column_stack([base, tested])
    contrast = np.zeros((q, exog.shape[1]))
    contrast[:, base.shape[1] :] = np.eye(q)
    for subset, value in zip(SUBSETS_3, pillai):
        if len(subset) < 2:  # MANOVA needs two responses.
            continue
        stat = (
            MANOVA(coefficients[:, list(subset)], exog)
            .mv_test([("term", contrast)])
            .results["term"]["stat"]
            .loc["Pillai's trace"]
        )
        assert value == pytest.approx(stat["Value"], rel=1e-10)
        f_value, df1, df2, p = pillai_f(value, len(subset), q, n - exog.shape[1])
        assert f_value == pytest.approx(stat["F Value"])
        assert (df1, df2) == pytest.approx((stat["Num DF"], stat["Den DF"]))
        assert p == pytest.approx(stat["Pr > F"])


def test_singletons_equal_the_per_component_tests() -> None:
    info, coefficients = _study()
    base, tested = _design(info, ["diagnosis", "sex"], ["age"])
    orders = permutations(len(info), 2000, 3)
    pillai, p = pillai_subsets(coefficients, base, tested, orders, SUBSETS_3[:3])
    _, p_univariate = freedman_lane(coefficients, base, tested, orders)
    np.testing.assert_array_equal(p, p_univariate)
    table = primary_effects(coefficients, info, PRIMARY, CATEGORICAL, 100)
    partial_r2 = table[table["term"] == "age"].sort_values("component")["partial_r2"]
    np.testing.assert_allclose(pillai, partial_r2)


def test_invariant_to_scale_sign_and_order_of_components() -> None:
    info, coefficients = _study()
    base, tested = _design(info, ["diagnosis", "sex"], ["x"])
    orders = permutations(len(info), 1000, 1)
    pillai, p = pillai_subsets(coefficients, base, tested, orders, SUBSETS_3)
    order = [2, 0, 1]
    moved = coefficients[:, order] * np.array([-3.0, 0.5, 20.0])
    position = {old: new for new, old in enumerate(order)}
    subsets = [tuple(sorted(position[i] for i in s)) for s in SUBSETS_3]
    pillai_moved, p_moved = pillai_subsets(moved, base, tested, orders, subsets)
    np.testing.assert_allclose(pillai_moved, pillai, rtol=1e-9)
    assert np.abs(p_moved - p).max() <= 1 / 1001


def test_closed_testing_and_true_discovery_bound_on_a_lattice() -> None:
    # Order as SUBSETS_3: (0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2).
    p = dict(zip(SUBSETS_3, [0.30, 0.001, 0.20, 0.004, 0.03, 0.002, 0.04]))
    closed = closed_testing(p)
    # Each p becomes the largest p of the subsets that contain it.
    expected = [0.30, 0.04, 0.20, 0.04, 0.04, 0.04, 0.04]
    assert closed == pytest.approx(dict(zip(SUBSETS_3, expected)))

    bound = true_discovery_bound(closed, 0.05)
    assert bound == dict(zip(SUBSETS_3, [0, 1, 0, 1, 1, 1, 2]))
    # {0, 2} is significant, but neither 0 nor 2 alone: at least one of them.
    assert closed[(0, 2)] <= 0.05 and bound[(0, 2)] == 1
    # Every subset rejected: each one holds |S| true discoveries.
    assert true_discovery_bound(closed, 0.5) == {s: len(s) for s in SUBSETS_3}
    # Nothing rejected: no true discovery anywhere.
    assert set(true_discovery_bound(closed, 0.035).values()) == {0}


def test_canonical_direction() -> None:
    info, coefficients = _study()
    base, tested = _design(info, ["diagnosis", "sex", "age"], ["x"])
    x = tested[:, 0]
    r2, std_weight, structure_r = canonical_direction(coefficients, base, x)

    pillai, _ = pillai_subsets(
        coefficients,
        base,
        tested,
        permutations(len(x), 100, 0),
        [(0, 1, 2)],
    )
    assert r2 == pytest.approx(pillai[0])
    residual = np.eye(len(x)) - base @ np.linalg.pinv(base)
    y_adjusted, x_adjusted = residual @ coefficients, residual @ x
    nu = len(x) - np.linalg.matrix_rank(base)
    sd = np.sqrt((y_adjusted**2).sum(0) / nu)
    variate = y_adjusted @ (std_weight / sd)
    assert (variate**2).sum() / nu == pytest.approx(1.0)
    # Signed so that the combination rises with x.
    assert np.corrcoef(variate, x_adjusted)[0, 1] == pytest.approx(np.sqrt(r2))
    partial_r = [np.corrcoef(y_adjusted[:, k], x_adjusted)[0, 1] for k in range(3)]
    np.testing.assert_allclose(structure_r, np.array(partial_r) / np.sqrt(r2))
    # x raises component 1 and lowers component 2.
    assert std_weight[0] > 0 > std_weight[1]


def test_a_combination_is_found_where_single_components_are_not() -> None:
    info, coefficients = _study()
    table = add_family_selection(
        clinical_combinations(coefficients, info, ["x"], PRIMARY, CATEGORICAL, 2000),
    )
    rows = table.set_index("components")
    assert rows.loc["1+2", "significant"]
    assert not rows.loc["1", "significant"] and not rows.loc["2", "significant"]
    # Signal in {1, 2}, but the data cannot say which component carries it.
    assert rows.loc["1+2", "min_true"] == 1
    assert rows.loc["1+2", "canonical_r2"] > 0.5
    assert rows.loc["1+2", "std_weight_1"] > 0 > rows.loc["1+2", "std_weight_2"]
    assert np.isnan(rows.loc["1+2", "std_weight_3"])
    assert rows.loc["1+2", "canonical_r2_adj"] < rows.loc["1+2", "canonical_r2"]


def test_rows_and_columns() -> None:
    info, coefficients = _study()
    table = add_family_selection(
        primary_combinations(coefficients, info, PRIMARY, CATEGORICAL, 200),
    )
    assert list(table.columns) == multivariate_columns((1, 2, 3))
    assert table["term"].tolist() == [t for t in PRIMARY for _ in range(7)]
    assert table["components"].tolist()[:7] == [
        "1",
        "2",
        "3",
        "1+2",
        "1+3",
        "2+3",
        "1+2+3",
    ]
    assert table["size"].tolist()[:7] == [1, 1, 1, 2, 2, 2, 3]
    rows = table.set_index(["term", "components"])
    assert rows.loc[("diagnosis", "1"), "level"] == "PD vs Control"
    assert rows.loc[("age", "1"), "level"] == ""
    assert rows.loc[("age", "1"), "covariates"] == "diagnosis + sex"
    assert rows.loc[("diagnosis", "1+2+3"), "significant"]
    assert rows.loc[("diagnosis", "1"), "significant"]


def test_three_level_factor_has_a_test_but_no_direction() -> None:
    info, coefficients = _study()
    table = clinical_combinations(
        coefficients,
        info,
        ["apoe"],
        PRIMARY,
        CATEGORICAL,
        200,
    )
    assert table["df1"].iloc[-1] == 6  # s(2m + s + 1) with |S| = 3, q = 2.
    assert table["level"].eq("").all()
    assert table["canonical_r2"].isna().all()
    assert table["std_weight_1"].isna().all()
    assert table["note"].str.contains("direction").all()


def test_family_selection_levels() -> None:
    info, coefficients = _study()
    table = add_family_selection(
        clinical_combinations(
            coefficients,
            info,
            ["x", "noise_a", "noise_b"],
            PRIMARY,
            CATEGORICAL,
            2000,
        ),
        alpha=0.05,
    )
    full = table[table["size"] == 3].set_index("term")
    family = multipletests(full["p_perm"], method="fdr_by")[1]
    np.testing.assert_allclose(full["family_p_fdr"], family)
    selected = full["family_p_fdr"] <= 0.05
    assert selected.tolist() == [True, False, False]
    harmonic = 1 + 1 / 2 + 1 / 3
    assert table["alpha_within"].unique() == pytest.approx([0.05 * 1 / (3 * harmonic)])
    noise = table[table["term"] != "x"]
    assert not noise["significant"].any()
    assert (noise["min_true"] == 0).all()
    # A selected family's all-components test is always significant.
    assert full.loc["x", "significant"]


def test_nothing_selected_means_nothing_significant() -> None:
    info, coefficients = _study()
    table = add_family_selection(
        clinical_combinations(
            coefficients,
            info,
            ["noise_a", "noise_b"],
            PRIMARY,
            CATEGORICAL,
            500,
        ),
    )
    assert not table["significant"].any()
    assert (table["min_true"] == 0).all()
    assert (table["alpha_within"] == 0).all()


@pytest.mark.parametrize(
    "rows, change, reason",
    [
        # 8 subjects, 4 parameters: 4 residual df for 3 components.
        (slice(16, 24), lambda y: y, "components"),
        (
            slice(None),
            lambda y: np.column_stack([y[:, :2], np.zeros(len(y))]),
            "collinear",
        ),
        (
            slice(None),
            lambda y: np.column_stack([y[:, :2], y[:, 0] + y[:, 1]]),
            "collinear",
        ),
    ],
)
def test_untestable_variables_are_skipped_whole(
    rows: slice,
    change: Callable[[np.ndarray], np.ndarray],
    reason: str,
) -> None:
    info, coefficients = _study()
    y = change(coefficients[rows])
    table = add_family_selection(
        primary_combinations(y, info.iloc[rows], PRIMARY, CATEGORICAL, 100),
    )
    assert len(table) == 3 * 7
    assert table["note"].str.contains(reason).all()
    assert table["p_perm"].isna().all() and table["p_closed"].isna().all()
    assert not table["significant"].any()
    assert table["family_p_fdr"].isna().all()


def test_components_label_the_columns() -> None:
    info, coefficients = _study()
    table = primary_combinations(
        coefficients[:, [0, 2]],
        info,
        ["diagnosis"],
        CATEGORICAL,
        100,
        components=(1, 3),
    )
    assert table["components"].tolist() == ["1", "3", "1+3"]
    assert list(table.columns) == multivariate_columns((1, 3))


def test_same_seed_same_output() -> None:
    info, coefficients = _study()
    first = primary_combinations(coefficients, info, PRIMARY, CATEGORICAL, 300, seed=4)
    second = primary_combinations(coefficients, info, PRIMARY, CATEGORICAL, 300, seed=4)
    pd.testing.assert_frame_equal(first, second)


def test_docs_explain_every_column() -> None:
    documented = set(re.findall(r"^### `([a-z_0-9]+)`", DOCS.read_text(), re.MULTILINE))
    assert documented == set(MULTIVARIATE_COLUMNS)


def _lattice_p(rng: np.random.Generator, effect_on_first: float) -> dict:
    """Closed-testing p of every subset of 3 components for one simulated
    dataset: x correlated with a covariate, an effect on component 1 only."""
    n = 30
    covariate = rng.normal(size=n)
    x = covariate + rng.normal(size=n)
    y = np.column_stack(
        [0.8 * covariate + rng.standard_t(3, n) for _ in range(3)],
    )
    y[:, 0] += effect_on_first * x
    _, p = pillai_subsets(
        y,
        np.column_stack([np.ones(n), covariate]),
        x[:, None],
        permutations(n, 200, rng.integers(1e9)),
        SUBSETS_3,
    )
    return closed_testing(dict(zip(SUBSETS_3, p)))


@pytest.mark.slow
def test_null_family_rejection_rate_is_nominal() -> None:
    rng = np.random.default_rng(7)
    repeats = 300
    rejected = sum(_lattice_p(rng, 0.0)[(0, 1, 2)] <= 0.05 for _ in range(repeats))
    # 95% binomial interval around 0.05 for 300 tests: about [0.025, 0.075].
    assert 0.02 <= rejected / repeats <= 0.08


@pytest.mark.slow
def test_closed_testing_controls_errors_on_null_components() -> None:
    """Strong control: with an effect on component 1 only, a subset of the
    null components {2, 3} is rejected in at most about 5% of datasets."""
    rng = np.random.default_rng(8)
    repeats = 300
    errors = 0
    for _ in range(repeats):
        closed = _lattice_p(rng, 1.0)
        errors += any(closed[s] <= 0.05 for s in [(1,), (2,), (1, 2)])
    assert errors / repeats <= 0.08
