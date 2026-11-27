import dataclasses
from pathlib import Path
from typing import Any

import h5py
import pytest
from gMRItensor.options import CurvePredictionOptions
from gMRItensor.options import DecompositionOptions
from gMRItensor.options import DecompositionPlotOptions
from gMRItensor.options import FitOptions
from gMRItensor.options import GroupMapPlotOptions
from gMRItensor.options import MultivariateStatisticsOptions
from gMRItensor.options import options_from_json
from gMRItensor.options import options_to_json
from gMRItensor.options import OverviewPlotOptions
from gMRItensor.options import PreprocessingOptions
from gMRItensor.options import ReplicabilityOptions
from gMRItensor.options import StatisticsPlotOptions
from gMRItensor.options import SubjectStatisticsOptions
from gMRItensor.options import tensor_options_from_json
from gMRItensor.options import TensorOptions


def _decomposition(**overrides: Any) -> DecompositionOptions:
    values: dict[str, Any] = {
        "input": Path("roi_signal.parquet"),
        "output_dir": Path("out"),
        "method": "parafac2",
        "ranks": (2,),
        **overrides,
    }
    return DecompositionOptions(**values)


def test_preprocessing_options(tmp_path: Path) -> None:
    manifest = tmp_path / "scans.csv"
    manifest.touch()

    options = PreprocessingOptions(manifest, tmp_path / "out", "T1map", "ms")

    assert (options.time_unit, options.store_voxels, options.n_procs) == (
        "ms",
        False,
        5,
    )
    # R1 maps are usually in 1/s and T1 maps in ms: no unit is assumed.
    for input_type in ("T1map", "R1map"):
        with pytest.raises(ValueError, match="time_unit is required"):
            PreprocessingOptions(manifest, tmp_path, input_type)  # type: ignore
    assert PreprocessingOptions(manifest, tmp_path, "T1w").time_unit is None
    with pytest.raises(ValueError, match="input_type"):
        PreprocessingOptions(manifest, tmp_path, "T2map")  # type: ignore[arg-type]
    with pytest.raises(FileNotFoundError, match="missing.csv"):
        PreprocessingOptions(tmp_path / "missing.csv", tmp_path, "T1map", "ms")


@pytest.mark.parametrize(
    "settings, name",
    [
        ({}, ""),
        ({"negative_cutoff": 4.0}, "k4"),
        ({"negative_cutoff": 3.5}, "k3.5"),
        ({"negative_cutoff": 4.0, "noise_sd": 0.01}, "k4_sd0.01"),
        ({"negative_cutoff": 4.0, "noise_sd": (0.01, 0.025)}, "k4_sd0.01-0.025"),
        ({"negative_cutoff": 4.0, "max_invalid_voxel_fraction": 0.25}, "k4_f0.25"),
        ({"negative_cutoff": 4.0, "noise_source": "inside"}, "k4_inside"),
        ({"negative_cutoff": 4.0, "noise_shell_mm": 15.0}, "k4_shell15"),
        ({"negative_cutoff": 4.0, "csf_offset": 20000}, "k4_csf20000"),
        (
            {
                "negative_cutoff": 4.0,
                "csf_offset": 20000,
                "noise_source": "outside",
                "max_invalid_voxel_fraction": 0.3,
                "noise_sd": 0.02,
                "noise_shell_mm": 5.0,
            },
            "k4_sd0.02_f0.3_outside_shell5_csf20000",
        ),
    ],
)
def test_preprocessing_variant_names_every_changed_setting(
    tmp_path: Path,
    settings: dict[str, Any],
    name: str,
) -> None:
    manifest = tmp_path / "scans.csv"
    manifest.touch()

    options = PreprocessingOptions(manifest, tmp_path, "T1map", "ms", **settings)

    assert options.variant() == name
    assert options.data_dir() == tmp_path / "data" / name


@pytest.mark.parametrize(
    "settings, match",
    [
        ({"negative_cutoff": 0.0}, "negative_cutoff must be > 0"),
        ({"negative_cutoff": float("inf")}, "negative_cutoff must be > 0"),
        ({"negative_cutoff": 4.0, "max_invalid_voxel_fraction": 1.5}, "in \\[0, 1\\]"),
        ({"negative_cutoff": 4.0, "noise_shell_mm": 0.0}, "noise_shell_mm"),
        ({"negative_cutoff": 4.0, "noise_sd": -0.01}, "noise_sd"),
        ({"negative_cutoff": 4.0, "noise_sd": (0.01,)}, "noise_sd"),
        ({"negative_cutoff": 4.0, "noise_source": "nearby"}, "noise_source"),
        ({"negative_cutoff": 4.0, "csf_offset": 0}, "csf_offset"),
        ({"noise_source": "inside"}, "noise_source needs negative_cutoff"),
        ({"noise_sd": 0.01}, "noise_sd needs negative_cutoff"),
        ({"max_invalid_voxel_fraction": 0.2}, "needs negative_cutoff"),
        ({"noise_shell_mm": 5.0}, "needs negative_cutoff"),
        ({"csf_offset": 20000}, "needs negative_cutoff"),
    ],
)
def test_preprocessing_noise_options_are_checked(
    tmp_path: Path,
    settings: dict[str, Any],
    match: str,
) -> None:
    manifest = tmp_path / "scans.csv"
    manifest.touch()

    with pytest.raises(ValueError, match=match):
        PreprocessingOptions(manifest, tmp_path, "T1map", "ms", **settings)
    with pytest.raises(ValueError, match="T1w"):
        PreprocessingOptions(manifest, tmp_path, "T1w", negative_cutoff=4.0)


@pytest.mark.parametrize(
    "modes, expected",
    [("auto", "auto"), (None, None), ((2, 0, 2), (0, 2))],
)
def test_non_negative_modes_are_normalised(modes: Any, expected: Any) -> None:
    assert FitOptions(non_negative_modes=modes).non_negative_modes == expected


def test_fit_tolerance_defaults_to_the_solvers() -> None:
    assert FitOptions().tolerance is None


@pytest.mark.parametrize(
    "key, flag",
    [
        ("init_repeats", "--restarts"),
        ("max_iter", "--max-iter"),
        ("tolerance", "--tolerance"),
        ("restart_procs", "--restart-procs"),
        ("rank", "--ranks"),
        ("allow_nan_imputation", "pipeline"),
        ("compute_device", "GMRITENSOR_USE_GPU"),
    ],
)
def test_fit_options_cannot_override_the_flags(key: str, flag: str) -> None:
    # Distributed and local runs would otherwise disagree: `plan` reads the
    # flags, not `extra`.
    with pytest.raises(ValueError, match=flag):
        FitOptions(extra={key: 5})


@pytest.mark.parametrize("method", ["cp", "parafac2", "cmf"])
def test_unknown_fit_option_fails_before_fitting(method: str) -> None:
    with pytest.raises(ValueError, match="bogus"):
        _decomposition(method=method, fit=FitOptions(extra={"bogus": 1}))


@pytest.mark.parametrize(
    "make, match",
    [
        (lambda: FitOptions(non_negative_modes=(3,)), "non_negative_modes"),
        (lambda: FitOptions(restarts=0), "restarts"),
        (lambda: FitOptions(tolerance=0.0), "tolerance"),
        (lambda: FitOptions(tolerance=-1.0), "tolerance"),
        (lambda: FitOptions(extra={"nn_modes": (0,)}), "nn_modes"),
        (lambda: FitOptions(solver="other"), "solver"),  # type: ignore[arg-type]
        (
            lambda: TensorOptions(invalid_session_fraction=1.5),
            "invalid_session_fraction",
        ),
        (lambda: TensorOptions(invalid_roi_fraction=-0.1), "invalid_roi_fraction"),
        (
            lambda: _decomposition(tensor=TensorOptions(invalid_roi_fraction=0.5)),
            "invalid_roi_fraction",
        ),
        (
            lambda: _decomposition(
                method="cmf",
                tensor=TensorOptions(invalid_roi_fraction=0.5),
            ),
            "invalid_roi_fraction",
        ),
        (lambda: _decomposition(ranks=()), "ranks"),
        (lambda: _decomposition(method="tucker"), "method"),
        (lambda: _decomposition(statistic="max"), "statistic"),
        (
            lambda: _decomposition(
                method="cp",
                fit=FitOptions(non_negative_modes=(0,)),
            ),
            "CP",
        ),
        (
            lambda: _decomposition(method="cp", fit=FitOptions(solver="matcouply")),
            "solver",
        ),
        (
            lambda: _decomposition(method="cmf", fit=FitOptions(solver="tensorly")),
            "solver",
        ),
        (lambda: _decomposition(tensor=TensorOptions(center=True)), "center"),
    ],
)
def test_option_errors(make: Any, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        make()


def test_center_without_non_negativity() -> None:
    options = _decomposition(
        tensor=TensorOptions(center=True, scale=False),
        fit=FitOptions(non_negative_modes=None),
    )

    assert options.tensor.center and options.fit.non_negative_modes is None
    assert options.store_dir == Path("out") / "restarts"


def test_replicability_rules(tmp_path: Path) -> None:
    common: dict[str, Any] = {
        "input": Path("x.parquet"),
        "output_dir": Path("out"),
        "method": "parafac2",
        "ranks": (2,),
    }
    with pytest.raises(ValueError, match="splits"):
        ReplicabilityOptions(**common, engine="cv", repeats=1, splits=2)
    with pytest.raises(ValueError, match="stratify_by"):
        ReplicabilityOptions(**common, engine="halfhalf", repeats=1, stratify_by="x")
    # Settings that would be accepted and then ignored are refused.
    with pytest.raises(ValueError, match="splits applies to engine cv only"):
        ReplicabilityOptions(**common, engine="halfhalf", repeats=1, splits=3)
    with pytest.raises(ValueError, match="subject_info is only read with"):
        ReplicabilityOptions(
            **common,
            engine="halfhalf",
            repeats=1,
            subject_info=_subject_info(tmp_path),
        )
    with pytest.raises(ValueError, match="restart_procs applies to decompose"):
        ReplicabilityOptions(
            **common,
            engine="halfhalf",
            repeats=1,
            fit=FitOptions(restart_procs=2),
        )


def _subject_info(tmp_path: Path) -> Path:
    path = tmp_path / "subjects.csv"
    path.write_text("subjects,diagnosis,sex,age\nsub-01,PD,F,61\n")
    return path


def test_statistics_plot_options(tmp_path: Path) -> None:
    subject_info = _subject_info(tmp_path)
    common: dict[str, Any] = {
        "roi_signal": tmp_path / "roi_signal.parquet",
        "subject_info": subject_info,
        "group_variable": "diagnosis",
        "output_dir": tmp_path,
    }

    default = StatisticsPlotOptions(**common)
    assert default.statistics == ("median",)
    assert "white_matter" in default.region_groups()  # all presets by default
    only_labels = StatisticsPlotOptions(**common, rois=("4", "10"))
    assert only_labels.region_groups() == {}
    assert only_labels.label_ids() == [4, 10]
    custom = StatisticsPlotOptions(**common, regions=("mine=17,53", "thalamus"))
    assert list(custom.region_groups()) == ["mine", "thalamus"]
    cases: list[tuple[dict[str, Any], str]] = [
        ({"statistics": ("max",)}, "statistics"),
        ({"regions": ("nope",)}, "nope"),
        ({"rois": ("csf",)}, "rois"),
        ({"relaxivity": -1.0}, "relaxivity"),
        ({"layout": "grid"}, "layout"),
        ({"sd_bands": True, "layout": "panels"}, "--sd-bands needs --layout rows"),
    ]
    for bad, match in cases:
        with pytest.raises(ValueError, match=match):
            StatisticsPlotOptions(**common, **bad)


def test_overview_plot_options(tmp_path: Path) -> None:
    common: dict[str, Any] = {
        "roi_signal": tmp_path / "roi_signal.parquet",
        "subject_info": _subject_info(tmp_path),
        "group_variable": "diagnosis",
        "output_dir": tmp_path,
    }

    default = OverviewPlotOptions(**common)
    assert (default.statistics, default.z_cut) == (("median",), 3.5)
    cases: list[tuple[dict[str, Any], str]] = [
        ({"statistics": ("max",)}, "statistics"),
        ({"relaxivity": -1.0}, "relaxivity"),
        ({"z_cut": 0.0}, "z_cut must be > 0"),
        ({"dpi": 0}, "dpi"),
        ({"group_variable": "nope"}, "nope"),
    ]
    for bad, match in cases:
        with pytest.raises(ValueError, match=match):
            OverviewPlotOptions(**{**common, **bad})


def test_decomposition_plot_options(tmp_path: Path) -> None:
    model = tmp_path / "rank_2.h5"
    model.touch()
    subject_info = _subject_info(tmp_path)
    common: dict[str, Any] = {
        "model": model,
        "subject_info": subject_info,
        "group_variable": "diagnosis",
        "output_dir": tmp_path,
    }

    assert DecompositionPlotOptions(**common).selected_parts() == (
        "mode_grid",
        "subject_mode",
        "time",
        "spatial",
        "outliers",
    )
    assert DecompositionPlotOptions(**common, parts=("time",)).selected_parts() == (
        "time",
    )
    with pytest.raises(ValueError, match="parts"):
        DecompositionPlotOptions(**common, parts=("everything",))
    with pytest.raises(ValueError, match="slices"):
        DecompositionPlotOptions(**common, slices=(1, 2))  # type: ignore[arg-type]
    for alpha in (0.0, 1.0):
        with pytest.raises(ValueError, match="outlier_alpha"):
            DecompositionPlotOptions(**common, outlier_alpha=alpha)
    with pytest.raises(FileNotFoundError, match="input"):
        DecompositionPlotOptions(**common, input=tmp_path / "missing.parquet")


def test_exclude_subjects_are_sorted_unique_ids() -> None:
    tensor = TensorOptions(exclude_subjects=("sub-07", "sub-03", "sub-07"))

    assert tensor.exclude_subjects == ("sub-03", "sub-07")
    assert TensorOptions().exclude_subjects == ()
    with pytest.raises(ValueError, match="exclude_subjects"):
        TensorOptions(exclude_subjects=("sub-03", " "))


def test_invalid_roi_fraction_defaults_to_the_method_rule() -> None:
    assert TensorOptions().invalid_roi_fraction is None
    assert TensorOptions().invalid_session_fraction == 0.5
    cp = _decomposition(method="cp", tensor=TensorOptions(invalid_roi_fraction=0.5))
    assert cp.tensor.invalid_roi_fraction == 0.5
    # 0 is the PARAFAC2/CMF rule, so it is accepted.
    _decomposition(tensor=TensorOptions(invalid_roi_fraction=0.0))


def test_options_from_json_reads_the_old_session_fraction_key() -> None:
    data = options_to_json(_decomposition())
    tensor = data["options"]["tensor"]
    del tensor["invalid_session_fraction"], tensor["invalid_roi_fraction"]
    tensor["max_invalid_fraction"] = 0.9

    back = options_from_json(data)

    assert back.tensor == TensorOptions(invalid_session_fraction=0.9)
    assert tensor_options_from_json(tensor) == back.tensor


def test_options_json_round_trip() -> None:
    options = _decomposition(
        ranks=(2, 3),
        method="cp",
        tensor=TensorOptions(
            min_timepoints=2,
            invalid_roi_fraction=0.25,
            exclude_subjects=("sub-03",),
        ),
        fit=FitOptions(non_negative_modes=(0, 1, 2), extra={"progress_bar": True}),
    )

    back = options_from_json(options_to_json(options))

    # Paths come back absolute (relative to where `plan` ran).
    assert (back.input, back.output_dir) == (
        Path("roi_signal.parquet").resolve(),
        Path("out").resolve(),
    )
    assert back == dataclasses.replace(
        options,
        input=back.input,
        output_dir=back.output_dir,
    )


def test_decomposition_plot_options_split_subject_variables(tmp_path: Path) -> None:
    model = tmp_path / "pd_rank_2.h5"
    model.touch()
    common: dict[str, Any] = {
        "model": model,
        "subject_info": _subject_info(tmp_path),
        "group_variable": "diagnosis",
        "output_dir": tmp_path,
    }

    options = DecompositionPlotOptions(
        **common,
        categorical=("sex", "diagnosis"),
        numerical=("age",),
    )

    assert options.categorical == ("sex", "diagnosis")
    assert options.numerical == ("age",)
    with pytest.raises(ValueError, match="min_panel_width"):
        DecompositionPlotOptions(**common, min_panel_width=0.0)


@pytest.mark.parametrize("prefix", ["a/b", "a\\b", ".hidden"])
def test_decomposition_plot_options_reject_bad_subject_prefix(
    tmp_path: Path,
    prefix: str,
) -> None:
    model = tmp_path / "pd_rank_2.h5"
    model.touch()
    with pytest.raises(ValueError, match="subject_prefix"):
        DecompositionPlotOptions(
            model=model,
            subject_info=_subject_info(tmp_path),
            group_variable="diagnosis",
            output_dir=tmp_path,
            subject_prefix=prefix,
        )


def _misspelled_column_cases(tmp_path: Path) -> list[tuple[Any, str]]:
    subject_info = _subject_info(tmp_path)
    model = tmp_path / "pd_rank_2.h5"
    model.touch()
    plot: dict[str, Any] = {
        "model": model,
        "subject_info": subject_info,
        "group_variable": "diagnosis",
        "output_dir": tmp_path,
    }
    misspelled_group: dict[str, Any] = {**plot, "group_variable": "diagnose"}
    return [
        (
            lambda: DecompositionPlotOptions(**misspelled_group),
            "'diagnose' (--group-variable)",
        ),
        (
            lambda: DecompositionPlotOptions(**plot, categorical=("sexx",)),
            "'sexx' (--categorical)",
        ),
        (
            lambda: DecompositionPlotOptions(**plot, numerical=("agee",)),
            "'agee' (--numerical)",
        ),
        (
            lambda: StatisticsPlotOptions(
                roi_signal=tmp_path / "roi_signal.parquet",
                subject_info=subject_info,
                group_variable="diagnose",
                output_dir=tmp_path,
            ),
            "'diagnose' (--group-variable)",
        ),
        (
            lambda: GroupMapPlotOptions(
                input=tmp_path / "voxels.parquet",
                subject_info=subject_info,
                group_variable="diagnose",
                output_dir=tmp_path,
            ),
            "'diagnose' (--group-variable)",
        ),
        (
            lambda: ReplicabilityOptions(
                input=Path("x.parquet"),
                output_dir=Path("out"),
                method="parafac2",
                ranks=(2,),
                engine="halfhalf",
                repeats=1,
                subject_info=subject_info,
                stratify_by="diagnose",
            ),
            "'diagnose' (--stratify-by)",
        ),
    ]


def test_misspelled_subject_columns_list_the_available_ones(tmp_path: Path) -> None:
    for make, missing in _misspelled_column_cases(tmp_path):
        with pytest.raises(ValueError) as error:
            make()
        message = str(error.value)
        assert "subjects.csv" in message
        assert missing in message
        assert "available columns: subjects, diagnosis, sex, age" in message


def test_subject_statistics_options(tmp_path: Path) -> None:
    model = tmp_path / "cp_rank_2.h5"
    model.touch()
    common: dict[str, Any] = {
        "model": model,
        "subject_info": _subject_info(tmp_path),
        "output_dir": tmp_path,
    }

    options = SubjectStatisticsOptions(
        **common,
        primary_categorical=("diagnosis", "sex"),
        primary_numerical=("age",),
    )
    assert options.primary == ("diagnosis", "sex", "age")
    assert options.clinical == ()
    assert options.categorical == ("diagnosis", "sex")

    with pytest.raises(ValueError, match="at least one primary"):
        SubjectStatisticsOptions(**common, clinical_numerical=("age",))
    with pytest.raises(ValueError, match=r"more than once: \['age'\]"):
        SubjectStatisticsOptions(
            **common,
            primary_numerical=("age",),
            clinical_categorical=("age",),
        )
    with pytest.raises(ValueError, match="'subjects' is the subject id"):
        SubjectStatisticsOptions(**common, primary_categorical=("subjects",))
    with pytest.raises(ValueError, match="n_permutations"):
        SubjectStatisticsOptions(
            **common,
            primary_numerical=("age",),
            n_permutations=10,
        )
    with pytest.raises(ValueError, match="alpha"):
        SubjectStatisticsOptions(**common, primary_numerical=("age",), alpha=1.0)
    with pytest.raises(ValueError, match="subject_prefix"):
        SubjectStatisticsOptions(
            **common,
            primary_numerical=("age",),
            subject_prefix="a/b",
        )
    with pytest.raises(ValueError, match="'egfr' \\(--clinical-numerical\\)"):
        SubjectStatisticsOptions(
            **common,
            primary_numerical=("age",),
            clinical_numerical=("egfr",),
        )
    with pytest.raises(FileNotFoundError, match="model"):
        SubjectStatisticsOptions(
            **dict(common, model=tmp_path / "missing.h5"),
            primary_numerical=("age",),
        )

    columns: dict[str, Any] = {
        "primary_categorical": ("diagnosis",),
        "clinical_categorical": ("sex",),
        "clinical_numerical": ("age",),
    }
    pair = SubjectStatisticsOptions(
        **common,
        **columns,
        interactions=(("age", "diagnosis"),),
    )
    assert pair.interactions == (("age", "diagnosis"),)
    with pytest.raises(ValueError, match="'sex' is not a --clinical-numerical"):
        SubjectStatisticsOptions(
            **common,
            **columns,
            interactions=(("sex", "diagnosis"),),
        )
    with pytest.raises(ValueError, match="'sex' is not a --primary-categorical"):
        SubjectStatisticsOptions(**common, **columns, interactions=(("age", "sex"),))
    with pytest.raises(ValueError, match="more than once"):
        SubjectStatisticsOptions(
            **common,
            **columns,
            interactions=(("age", "diagnosis"), ("age", "diagnosis")),
        )


def test_multivariate_statistics_options(tmp_path: Path) -> None:
    model = tmp_path / "cp_rank_3.h5"
    model.touch()
    common: dict[str, Any] = {
        "model": model,
        "subject_info": _subject_info(tmp_path),
        "output_dir": tmp_path,
        "primary_categorical": ("diagnosis",),
    }

    options = MultivariateStatisticsOptions(
        **common,
        primary_numerical=("age",),
        components=(1, 3),
    )
    assert options.primary == ("diagnosis", "age")
    assert options.categorical == ("diagnosis",)
    assert options.components == (1, 3)
    assert MultivariateStatisticsOptions(**common).components == ()
    for components, match in [
        ((1, 1), "more than once"),
        ((0, 2), ">= 1"),
        ((2,), "2 to 8"),
        (tuple(range(1, 10)), "2 to 8"),
    ]:
        with pytest.raises(ValueError, match=match):
            MultivariateStatisticsOptions(**common, components=components)

    # The checks shared with `gmri stats`.
    with pytest.raises(ValueError, match="at least one primary"):
        MultivariateStatisticsOptions(
            **dict(common, primary_categorical=()),
            clinical_numerical=("age",),
        )
    with pytest.raises(ValueError, match=r"more than once: \['age'\]"):
        MultivariateStatisticsOptions(
            **common,
            primary_numerical=("age",),
            clinical_numerical=("age",),
        )
    with pytest.raises(ValueError, match="'egfr' \\(--clinical-numerical\\)"):
        MultivariateStatisticsOptions(**common, clinical_numerical=("egfr",))
    with pytest.raises(ValueError, match="n_permutations"):
        MultivariateStatisticsOptions(**common, n_permutations=10)
    with pytest.raises(ValueError, match="alpha"):
        MultivariateStatisticsOptions(**common, alpha=1.0)
    with pytest.raises(ValueError, match="subject_prefix"):
        MultivariateStatisticsOptions(**common, subject_prefix="a/b")
    with pytest.raises(FileNotFoundError, match="model"):
        MultivariateStatisticsOptions(**dict(common, model=tmp_path / "missing.h5"))


def _h5_model(path: Path, method: str) -> Path:
    with h5py.File(path, "w") as file:
        file.attrs["method"] = method
    return path


def test_curve_prediction_options(tmp_path: Path) -> None:
    common: dict[str, Any] = {
        "model": _h5_model(tmp_path / "cmf_rank_2.h5", "cmf"),
        "subject_info": _subject_info(tmp_path),
        "output_dir": tmp_path,
        "outcomes": ("age",),
        "primary_categorical": ("diagnosis", "sex"),
    }

    options = CurvePredictionOptions(**common)
    assert options.primary == ("diagnosis", "sex")
    assert options.strata == "diagnosis"
    assert CurvePredictionOptions(**common, stratify_by="sex").strata == "sex"
    assert CurvePredictionOptions(**dict(common, primary_categorical=())).strata is None

    cp = _h5_model(tmp_path / "cp_rank_2.h5", "cp")
    with pytest.raises(ValueError, match="needs a PARAFAC2 or CMF model, got cp"):
        CurvePredictionOptions(**dict(common, model=cp))
    with pytest.raises(ValueError, match="at least one outcome"):
        CurvePredictionOptions(**dict(common, outcomes=()))
    with pytest.raises(ValueError, match=r"more than once: \['sex'\]"):
        CurvePredictionOptions(**dict(common, outcomes=("sex",)))
    with pytest.raises(ValueError, match="test_fraction"):
        CurvePredictionOptions(**common, test_fraction=0.6)
    with pytest.raises(ValueError, match="stratify_by"):
        CurvePredictionOptions(**common, stratify_by="age")
    with pytest.raises(ValueError, match="cv_folds"):
        CurvePredictionOptions(**common, cv_folds=1)
    with pytest.raises(ValueError, match="n_permutations"):
        CurvePredictionOptions(**common, n_permutations=10)
    with pytest.raises(ValueError, match="'egfr' \\(--outcomes\\)"):
        CurvePredictionOptions(**dict(common, outcomes=("egfr",)))
