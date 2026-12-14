"""Conditional relaxation projections and feasibility checks on native loss peaks."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..analysis.master_curve import assess_frequency_sweep_peaks
from .analysis import conditional_wlf_temperature
from .build import sha


_TIME_FACTORS = {"angular": 2 * np.pi, "cyclic": 1.0}
_IDENTITY_COLUMNS = (
    "polymer", "architecture", "system", "repeat_units", "chains", "packing",
    "strain_amplitude", "strain", "operator", "signal", "parser", "forcefield",
)
_MINIMUM_FIT_TEMPERATURES = 5  # Leaves a residual degree of freedom in each held-out fit.


def _model(model):
    if model not in {"wlf", "vft"}:
        raise ValueError("Relaxation model must be 'wlf' or 'vft'.")
    return model


def project_relaxation(model, target_time_s, parameters, observable, source, calibration_range_K=None):
    """Translate a supplied literature timescale under its stated model and units.

    WLF parameters are C1, C2_K, reference_temperature_K, and reference_time_s.
    VFT parameters are tau0_s, B_K, and T0_K in the natural-exponential form.
    The caller chooses a timescale consistent with the reported observable.
    """
    _model(model)
    if not source.strip() or not observable.strip():
        raise ValueError("Supply the literature source and its relaxation observable.")
    expected = ({"C1", "C2_K", "reference_temperature_K", "reference_time_s"} if model == "wlf"
                else {"tau0_s", "B_K", "T0_K"})
    if set(parameters) != expected:
        raise ValueError(f"{model.upper()} parameters must be {', '.join(sorted(expected))}.")
    values = {key: float(value) for key, value in parameters.items()}
    target = float(target_time_s)
    if (not np.isfinite([target, *values.values()]).all() or target <= 0
            or any(value <= 0 for key, value in values.items() if key != "T0_K")):
        raise ValueError("Supply finite, positive times and constants, with a finite VFT pole in kelvin.")
    window = None
    if calibration_range_K is not None:
        window = [float(value) for value in calibration_range_K]
        if len(window) != 2 or not np.isfinite(window).all() or not 0 < window[0] < window[1]:
            raise ValueError("Calibration range must be two increasing positive temperatures in kelvin.")
    if model == "wlf":
        pole = values["reference_temperature_K"] - values["C2_K"]
        # Treat reciprocal times as equivalent frequencies so that the time convention cancels.
        marker = conditional_wlf_temperature(values["reference_temperature_K"],
                                              1.0 / values["reference_time_s"], 1.0 / target,
                                              values["C1"], values["C2_K"])
        temperature = marker["temperature_K"]
    else:
        pole = values["T0_K"]
        if target <= values["tau0_s"]:
            raise ValueError("A finite VFT temperature above the pole requires target_time_s > tau0_s.")
        temperature = pole + values["B_K"] / (np.log(target) - np.log(values["tau0_s"]))
    if not np.isfinite(temperature) or temperature <= max(0.0, pole):
        raise ValueError("The projection lies outside the finite, positive-temperature model branch.")
    if window is not None and window[0] <= pole:
        raise ValueError("The calibration range must lie above the supplied model's pole.")
    return {
        "model": model,
        "source": source,
        "observable": observable,
        "parameters": values,
        "target_time_s": target,
        "temperature_K": float(temperature),
        "calibration_range_K": window,
        "range_status": ("calibration_range_unspecified" if window is None else
                         "within_calibration_range" if window[0] <= temperature <= window[1] else
                         "outside_calibration_range"),
        "independent_Tg_prediction": False,
        "interpretation": "Conditional marker translation using the supplied experimental parameters.",
    }


def _native_peak_table(summary):
    aliases = {"frequency_ghz": "frequency_GHz", "loss_modulus_MPa": "loss_MPa",
               "loss_MPa_mean": "loss_MPa"}
    frame = summary.rename(columns={old: new for old, new in aliases.items()
                                    if old in summary and new not in summary}).copy()
    columns = ["temperature_K", "frequency_GHz", "loss_MPa"]
    if frame.empty or any(column not in frame for column in columns):
        raise ValueError("Provide a frequency summary with temperature_K, frequency_GHz, and loss_MPa.")
    frame[columns] = frame[columns].apply(pd.to_numeric, errors="raise")
    if (not np.isfinite(frame[columns[:2]].to_numpy()).all()
            or (frame[columns[:2]] <= 0).any().any()):
        raise ValueError("Temperatures in kelvin and frequencies in GHz must be finite and positive.")
    identity = [column for column in _IDENTITY_COLUMNS if column in frame]
    if any(frame[column].nunique(dropna=False) > 1 for column in identity):
        raise ValueError("Select a single polymer, architecture, strain, stress operator, and packing or packing aggregate.")
    if frame.duplicated(columns[:2]).any():
        raise ValueError("Use a single row per temperature/frequency. Aggregate independent packings explicitly.")
    if "status" not in frame:
        frame["status"] = "ok"
    frame["status"] = frame["status"].astype("object")
    broken = ~np.isfinite(frame.loss_MPa) | (frame.loss_MPa <= 0)
    frame.loc[broken, "status"] = "undefined_or_nonpositive_loss"
    # Keep invalid loss rows in the QC audit when the shared assessor filters missing values.
    frame.loc[~np.isfinite(frame.loss_MPa), "loss_MPa"] = 0.0
    peaks = assess_frequency_sweep_peaks(frame, metric="loss_MPa", frequency_col="frequency_GHz")
    for index, peak in peaks.iterrows():
        if not peak.fit_eligible:
            continue
        sweep = frame.loc[frame.temperature_K == peak.temperature_K].sort_values("frequency_GHz")
        frequency = sweep.frequency_GHz.to_numpy()
        loss = sweep.loss_MPa.to_numpy()
        position = int(np.argmax(loss))
        contenders = np.arange(len(sweep)) != position
        if np.count_nonzero(np.isclose(loss, loss[position], rtol=1e-10, atol=0)) > 1:
            exclusion = "tied_sampled_maximum"
        elif "loss_MPa_packing_SD" in sweep:
            spread = pd.to_numeric(sweep.loss_MPa_packing_SD, errors="raise").to_numpy()
            if not np.isfinite(spread).all() or np.any(spread < 0):
                exclusion = "missing_or_invalid_packing_SD"
            elif loss[position] - spread[position] <= np.max((loss + spread)[contenders]):
                exclusion = "maximum_overlaps_other_samples_by_one_packing_SD"
            else:
                exclusion = ""
        else:
            exclusion = ""
        if exclusion:
            peaks.loc[index, ["included_in_fit", "fit_eligible"]] = False
            peaks.loc[index, ["peak_status", "exclusion_reason"]] = ["unresolved", exclusion]
        else:
            peaks.loc[index, "lower_neighbor_frequency_GHz"] = frequency[position - 1]
            peaks.loc[index, "upper_neighbor_frequency_GHz"] = frequency[position + 1]
    return peaks, frame.iloc[0][identity].to_dict(), "loss_MPa_packing_SD" in frame


def _fit_pole(temperature, log_time):
    """Profile y=a+b/(T-T0), b>=0, over a nonnegative pole below all data."""
    mean_log_time = float(log_time.mean())
    if np.ptp(log_time) == 0:
        return 0.0, mean_log_time, 0.0, True
    centered_time = log_time - mean_log_time

    def at(pole):
        inverse = 1.0 / (temperature - pole)
        centered = inverse - inverse.mean()
        slope = max(0.0, float(centered @ centered_time / (centered @ centered)))
        intercept = mean_log_time - slope * inverse.mean()
        residual = centered_time - slope * centered
        return float(residual @ residual), float(intercept), slope

    grid = np.linspace(0.0, np.nextafter(temperature.min(), 0.0), 513)
    best = int(np.argmin([at(pole)[0] for pole in grid]))
    pole = grid[best]
    boundary = best in {0, len(grid) - 1}
    if not boundary:
        lower, upper = grid[best - 1], grid[best + 1]
        # Refine the best profiled grid interval without an extra optimization dependency.
        for _ in range(48):
            left, right = lower + (upper - lower) / 3, upper - (upper - lower) / 3
            if at(left)[0] < at(right)[0]:
                upper = right
            else:
                lower = left
        pole = (lower + upper) / 2
    _, intercept, slope = at(pole)
    return float(pole), intercept, slope, boundary


def _held_out(temperature, log_time, low_time, high_time):
    folds = []
    for index in range(len(temperature)):
        keep = np.arange(len(temperature)) != index
        pole, intercept, slope, boundary = _fit_pole(temperature[keep], log_time[keep])
        valid = temperature[index] > pole and slope > 0
        predicted = float(intercept + slope / (temperature[index] - pole)) if valid else None
        folds.append({
            "temperature_K": float(temperature[index]),
            "training_at_pole_bound": boundary,
            "training_pole_K": pole,
            "predicted_log10_time_s": predicted,
            "residual_log10_time_s": float(predicted - log_time[index]) if valid else None,
            "within_native_peak_bracket": bool(low_time[index] < predicted < high_time[index]) if valid else None,
        })
    return folds


def fit_relaxation(summary, model, observable, time_convention, reference_temperature_K=None):
    """Test whether one cohort's measured M'' peaks support estimating a relaxation law.

    The sampled maximum is a timescale proxy. Native neighboring frequencies
    bound the resolution; the fit does not interpolate a continuous loss peak.
    With packing SD available, clearly separated sampled peaks are required by a
    descriptive one-SD rule. This is distinct from a significance test, since
    packing responses across frequencies can be correlated.
    """
    _model(model)
    if time_convention not in _TIME_FACTORS or not observable.strip():
        raise ValueError("Name the loss observable and specify angular (1/2πf) or cyclic (1/f) time.")
    if model == "vft" and reference_temperature_K is not None:
        raise ValueError("A reference temperature is used for WLF only.")
    source = Path(summary)
    peaks, cohort, has_spread = _native_peak_table(pd.read_csv(source))
    included = peaks.loc[peaks.fit_eligible]
    report = {
        "status": "insufficient_resolved_interior_peaks",
        "model": model,
        "observable": observable,
        "time_convention": time_convention,
        "time_source": "inverse measured frequency at the sampled loss-modulus peak",
        "source": str(source.resolve()),
        "source_sha256": sha(source),
        "cohort": cohort,
        "peak_assessment": ("unique interior maximum with non-overlapping ±1 packing-SD intervals"
                            if has_spread else "unique interior sampled maximum; packing SD unavailable"),
        "minimum_fit_temperatures": _MINIMUM_FIT_TEMPERATURES,
        "fit_performed": False,
        "scientific_TTS_accepted": False,
        "independent_Tg_prediction": False,
        "interpretation": "A conditional native-frequency feasibility check. WLF and VFT are equivalent on this parameter branch. The diagnostic does not establish a relaxation assignment or cross-regime validity.",
    }
    if len(included) >= _MINIMUM_FIT_TEMPERATURES:
        temperature = included.temperature_K.to_numpy()
        reference = float(np.mean([temperature[0], temperature[-1]])) if reference_temperature_K is None else float(reference_temperature_K)
        if not temperature[0] <= reference <= temperature[-1]:
            raise ValueError("A WLF fit reference temperature must lie within the eligible temperature interval.")
        frequency_scale = _TIME_FACTORS[time_convention] * 1e9
        log_time = -np.log10(included.peak_frequency_ghz.to_numpy()) - np.log10(frequency_scale)
        low_time = -np.log10(included.upper_neighbor_frequency_GHz.to_numpy()) - np.log10(frequency_scale)
        high_time = -np.log10(included.lower_neighbor_frequency_GHz.to_numpy()) - np.log10(frequency_scale)
        peaks.loc[included.index, "log10_time_s"] = log_time
        pole, intercept, slope, boundary = _fit_pole(temperature, log_time)
        if slope <= 0:
            report["status"] = "no_positive_activation_fit"
        else:
            predicted = intercept + slope / (temperature - pole)
            folds = _held_out(temperature, log_time, low_time, high_time)
            residuals = [fold["residual_log10_time_s"] for fold in folds]
            condition = np.column_stack([np.ones(len(temperature)), 1.0 / (temperature - pole),
                                         1.0 / (temperature - pole) ** 2])
            singular_values = np.linalg.svd(condition / np.linalg.norm(condition, axis=0), compute_uv=False)
            delta = reference - pole
            parameters = ({"C1": slope / delta, "C2_K": delta, "reference_temperature_K": reference,
                           "log10_reference_time_s": intercept + slope / delta} if model == "wlf" else
                          {"log10_tau0_s": intercept, "B_K": float(slope * np.log(10.0)), "T0_K": pole})
            peaks.loc[included.index, "used_in_fit"] = True
            report.update({
                "status": "fit_at_pole_bound" if boundary else "exploratory_fit",
                "fit_performed": True,
                "parameters": parameters,
                "pole_search_K": [0.0, float(temperature[0])],
                "pole_at_search_bound": boundary,
                "pole_K": pole,
                "calibration_range_K": [float(temperature[0]), float(temperature[-1])],
                "column_normalized_jacobian_singular_values": singular_values.tolist(),
                "fit_rmse_log10_time_s": float(np.sqrt(np.mean((predicted - log_time) ** 2))),
                "fit_native_peak_bracket_count": int(np.sum((low_time < predicted) & (predicted < high_time))),
                "leave_one_temperature_out": folds,
                "leave_one_temperature_out_rmse_log10_time_s": (
                    float(np.sqrt(np.mean(np.square(residuals)))) if all(value is not None for value in residuals) else None),
            })
    report["native_peaks"] = peaks.astype(object).where(pd.notna(peaks), None).to_dict("records")
    return report
