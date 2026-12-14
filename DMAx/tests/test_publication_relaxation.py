import json

import numpy as np
import pandas as pd
import pytest

from dmax2.publication.relaxation import fit_relaxation, project_relaxation


def _native_sweeps():
    rows = []
    for temperature in (275, 295, 315, 335, 355, 375):
        time_s = 1e-13 * np.exp(750 / (temperature - 130))
        peak_GHz = 1e-9 / (2 * np.pi * time_s)
        rows.extend({"temperature_K": temperature, "frequency_GHz": peak_GHz * scale,
                     "loss_MPa_mean": loss, "loss_MPa_packing_SD": 0.2,
                     "status": "ok", "polymer": "synthetic polymer"}
                    for scale, loss in ((0.7, 2), (1.0, 7), (1.5, 4)))
    return pd.DataFrame(rows)


def test_numerically_equivalent_wlf_and_vft_parameters_and_held_out_checks(tmp_path):
    path = tmp_path / "native_sweeps.csv"
    _native_sweeps().to_csv(path, index=False)
    vft = fit_relaxation(path, "vft", "M″", "angular")
    wlf = fit_relaxation(path, "wlf", "M″", "angular", 315)
    assert vft["status"] == wlf["status"] == "exploratory_fit"
    assert vft["parameters"]["T0_K"] == pytest.approx(130, abs=1e-5)
    assert vft["parameters"]["B_K"] == pytest.approx(750, abs=1e-4)
    assert vft["parameters"]["log10_tau0_s"] == pytest.approx(-13)
    assert wlf["parameters"]["C2_K"] == pytest.approx(315 - 130)
    assert wlf["parameters"]["C1"] == pytest.approx(750 / ((315 - 130) * np.log(10)))
    assert vft["calibration_range_K"] == [275, 375]
    for result in (vft, wlf):
        assert not result["independent_Tg_prediction"] and not result["scientific_TTS_accepted"]
        assert len(result["leave_one_temperature_out"]) == 6
        assert all(fold["within_native_peak_bracket"] for fold in result["leave_one_temperature_out"])
        assert result["leave_one_temperature_out_rmse_log10_time_s"] < 1e-6
        assert all(row["used_in_fit"] for row in result["native_peaks"])
        json.dumps(result, allow_nan=False)


def test_edge_tied_qc_and_variability_censoring_precede_fit(tmp_path):
    data = _native_sweeps()
    data.loc[[0, 1, 2], "loss_MPa_mean"] = [1, 2, 7]
    data.loc[[3, 4, 5], "loss_MPa_mean"] = [1, 7, 7]
    data.loc[6, "loss_MPa_mean"] = np.nan
    data.loc[10, "loss_MPa_packing_SD"] = 4
    path = tmp_path / "native_sweeps.csv"
    data.to_csv(path, index=False)
    result = fit_relaxation(path, "wlf", "M″", "angular")
    assert result["status"] == "insufficient_resolved_interior_peaks"
    assert not result["fit_performed"]
    peaks = result["native_peaks"]
    assert peaks[0]["peak_status"] == "upper_edge"
    assert peaks[1]["exclusion_reason"] == "tied_sampled_maximum"
    assert peaks[2]["failed_qc"]
    assert peaks[3]["exclusion_reason"] == "maximum_overlaps_other_samples_by_one_packing_SD"
    assert all(not row["used_in_fit"] for row in peaks)
    json.dumps(result, allow_nan=False)


def test_reject_mixed_strains_or_unaggregated_duplicate_frequency_rows(tmp_path):
    path = tmp_path / "native_sweeps.csv"
    data = _native_sweeps()
    data["strain_amplitude"] = 0.01
    data.loc[0, "strain_amplitude"] = 0.02
    data.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Select a single"):
        fit_relaxation(path, "wlf", "M″", "cyclic")
    data = _native_sweeps()
    pd.concat([data, data.iloc[[0]]], ignore_index=True).to_csv(path, index=False)
    with pytest.raises(ValueError, match="single row per temperature/frequency"):
        fit_relaxation(path, "wlf", "M″", "cyclic")


def test_supplied_literature_parameters_preserve_model_branches_and_calibration_domain():
    parameters = {"reference_temperature_K": 200.0, "reference_time_s": 100.0,
                  "C1": 17.44, "C2_K": 51.6}
    target = 1 / (2 * np.pi * 25e9)
    result = project_relaxation("wlf", target, parameters, "synthetic marker", "synthetic reference", [200, 290])
    expected = 200 + 51.6 * np.log10(100 / target) / (17.44 - np.log10(100 / target))
    assert result["temperature_K"] == pytest.approx(expected)
    assert result["range_status"] == "outside_calibration_range"
    assert not result["independent_Tg_prediction"]
    with pytest.raises(ValueError, match="finite branch"):
        project_relaxation("wlf", 1e-18, parameters, "synthetic marker", "synthetic reference")
    parameters = {"tau0_s": 1e-13, "B_K": 750, "T0_K": 130}
    result = project_relaxation("vft", 1e-13 * np.exp(750 / 150), parameters,
                                "synthetic marker", "synthetic reference", [250, 300])
    assert result["temperature_K"] == pytest.approx(280)
    assert result["range_status"] == "within_calibration_range"
    with pytest.raises(ValueError, match="target_time_s > tau0_s"):
        project_relaxation("vft", 1e-13, parameters, "synthetic marker", "synthetic reference")
