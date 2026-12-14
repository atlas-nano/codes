"""Prepare independent, undriven scans of specific volume at 1 atm."""

from __future__ import annotations

from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path

from .build import data_sections, sha, validate_data
from .protocol import header


_HOLD_DEFAULTS_PS = {"PVDF": (250.0, 125.0, 0.5), "PDMS": (500.0, 250.0, 1.0)}
_TRACE = "specific_volume_trace.dat"


def _positive(value, name):
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite.")
    return float(value)


def specific_volume_temperatures(tg_k, below_k=100.0, above_k=100.0, spacing_k=25.0):
    """Keep the reference and both bounds, with short outer intervals if needed."""
    reference = Decimal(str(_positive(tg_k, "Reference Tg in K")))
    spacing = Decimal(str(_positive(spacing_k, "Temperature spacing in K")))
    if any(type(value) not in (float, int) or not math.isfinite(value) or value < 0
           for value in (below_k, above_k)):
        raise ValueError("Temperature offsets in K must be finite and nonnegative.")
    lower_offset, upper_offset = Decimal(str(below_k)), Decimal(str(above_k))
    lower, upper = reference - lower_offset, reference + upper_offset
    if lower <= 0 or lower == upper:
        raise ValueError("The scan requires a nonzero temperature window strictly above 0 K.")
    temperatures = [float(lower)]
    temperatures.extend(float(reference + i * spacing)
                        for i in range(-int(lower_offset // spacing), int(upper_offset // spacing) + 1)
                        if lower < reference + i * spacing < upper)
    temperatures.append(float(upper))
    if any(not math.isfinite(t) for t in temperatures) or len(set(temperatures)) != len(temperatures):
        raise ValueError("Temperature bounds or spacings exceed supported numeric precision.")
    return temperatures


def _read_parents(inventory, study):
    inventory = Path(inventory).resolve()
    payload = inventory.read_bytes()
    records = json.loads(payload)
    if not isinstance(records, list):
        raise ValueError("Parent inventory must be a JSON list of packing records.")
    packings = set(range(1, study["packings"] + 1))
    parents = {}
    checksums = set()
    for record in records:
        if not isinstance(record, dict) or not {"packing", "data_file", "temperature_K"} <= record.keys():
            raise ValueError("Each parent needs packing, data_file, and temperature_K.")
        packing = record["packing"]
        if type(packing) is not int or packing not in packings or packing in parents:
            raise ValueError("Supply one parent for each numbered study packing.")
        path = (inventory.parent / record["data_file"]).resolve()
        temperature = _positive(record["temperature_K"], "Parent temperature in K")
        supplied_digest = record.get("sha256")
        topology = validate_data(path, chains=study["polymer"]["chains"])
        digest = topology["data_sha256"]
        if supplied_digest is not None and digest != supplied_digest:
            raise ValueError(f"Parent checksum changed for packing {packing}.")
        if digest in checksums:
            raise ValueError("Different packing IDs require distinct parent files.")
        sections = data_sections(path)
        velocities = sections["Velocities"]
        if (any(len(row) != 4 or not all(math.isfinite(float(v)) for v in row[1:]) for row in velocities)
                or sorted(row[0] for row in velocities) != sorted(row[0] for row in sections["Atoms"])
                or not any(float(v) != 0 for row in velocities for v in row[1:])):
            raise ValueError(f"Prepared parent {path} must contain finite velocities for all atoms and nonzero motion.")
        parents[packing] = (path, temperature, digest)
        checksums.add(digest)
    if parents.keys() != packings:
        raise ValueError("Supply one parent for each numbered study packing.")
    return parents, inventory, hashlib.sha256(payload).hexdigest()


def _steps(ps, dt_fs, name):
    count = _positive(ps, name) * 1000.0 / dt_fs
    if not math.isfinite(count) or count < 1 or not math.isclose(count, round(count), rel_tol=0, abs_tol=1e-7):
        raise ValueError(f"{name} must span an integer number of MD steps.")
    return round(count)


def _volume_input(study, parent, source_k, target_k, ramp, conditioning, sampling, every, drag):
    prep = study["preparation"]
    bath = (f'{prep["thermostat_damping_fs"]} aniso 1.0 1.0 '
            f'{prep["barostat_damping_fs"]} drag {drag}')
    lines = header(parent, study)
    lines += [
        f'neigh_modify every 1 delay 0 check {prep.get("neighbor_check", "yes")}',
        f"thermo {every}",
        "thermo_style custom step time temp press pxx pyy pzz density vol lx ly lz pe etotal",
        "thermo_modify format float %.16g flush yes",
        "reset_timestep 0",
    ]
    if ramp:
        lines += [
            f"fix RAMP all npt temp {source_k} {target_k} {bath}",
            f"run {ramp}",
            "unfix RAMP",
            "reset_timestep 0",
        ]
    fields = {
        "time_ps": "step*dt/1000.0",
        "temperature_K": "temp",
        "pressure_atm": "press",
        "density_g_cm3": "density",
        "specific_volume_cm3_g": "1.0/v_density_g_cm3",
        "volume_A3": "vol",
        "lx_A": "lx",
        "ly_A": "ly",
        "lz_A": "lz",
    }
    variables = " ".join(f"v_{name}" for name in fields)
    lines += [
        f"fix NPT all npt temp {target_k} {target_k} {bath}",
        f"run {conditioning}",
        "reset_timestep 0",
        *(f"variable {name} equal {expression}" for name, expression in fields.items()),
        f'fix TRACE all ave/time {every} 1 {every} {variables} start {every} file {_TRACE} '
        f'format " %.16g" title1 "# Instantaneous 1 atm target-hold samples" title2 "# step {" ".join(fields)}"',
        f"run {sampling}",
        "unfix TRACE",
        "unfix NPT",
        "write_data final.data",
    ]
    return "\n".join(lines) + "\n"


def write_specific_volume_plan(study, parent_inventory, output, tg_k, *, below_k=100.0, above_k=100.0,
                               spacing_k=25.0, conditioning_ps=None, sampling_ps=None, output_interval_ps=None,
                               ramp_rate_k_per_ps=0.5, barostat_drag=1.0):
    """Write a LAMMPS deck per packing and target. The user executes the plan."""
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"New specific-volume plan directory required: {output}")
    temperatures = specific_volume_temperatures(tg_k, below_k, above_k, spacing_k)
    polymer = study["polymer"]
    prep = study["preparation"]
    dt = _positive(prep["timestep_fs"], "MD timestep in fs")
    _positive(prep["thermostat_damping_fs"], "Thermostat damping in fs")
    _positive(prep["barostat_damping_fs"], "Barostat damping in fs")
    rate = _positive(ramp_rate_k_per_ps, "Ramp rate in K/ps")
    if type(barostat_drag) not in (float, int) or not math.isfinite(barostat_drag) or barostat_drag < 0:
        raise ValueError("Barostat drag must be finite and nonnegative.")
    if prep.get("neighbor_check", "yes") not in ("yes", "no"):
        raise ValueError("Explicit yes/no neighbor policy required.")

    default_conditioning, default_sampling, default_interval = _HOLD_DEFAULTS_PS.get(
        polymer["name"], (None, None, 1.0)
    )
    conditioning_ps = default_conditioning if conditioning_ps is None else conditioning_ps
    sampling_ps = default_sampling if sampling_ps is None else sampling_ps
    if conditioning_ps is None or sampling_ps is None:
        raise ValueError("Specify conditioning and sampling durations in ps for this polymer.")
    interval = default_interval if output_interval_ps is None else output_interval_ps
    conditioning = _steps(conditioning_ps, dt, "Target conditioning time in ps")
    samples = _steps(sampling_ps, dt, "Target sampling time in ps")
    every = _steps(interval, dt, "Output spacing in ps")
    if samples % every != 0:
        raise ValueError("Target sampling time must be a multiple of the output spacing.")
    parents, inventory, inventory_digest = _read_parents(parent_inventory, study)

    jobs, cases, decks = [], [], []
    for packing, (parent, source_k, digest) in sorted(parents.items()):
        for index, target_k in enumerate(temperatures, 1):
            # Round to whole time steps. A nonzero temperature change gets at
            # least one step even for a very small requested temperature offset.
            ramp = max(1, round(abs(target_k - source_k) * 1000.0 / (rate * dt))) if target_k != source_k else 0
            directory = output / f"p{packing:02d}_target_{index:03d}"
            decks.append(_volume_input(study, parent, source_k, target_k, ramp, conditioning,
                                       samples, every, barostat_drag))
            jobs.append(dict(directory=str(directory), kind="specific_volume", depends_on=[],
                             source_path=str(parent), source_sha256=digest, expected_output="final.data"))
            cases.append(dict(case_id=directory.name, polymer=polymer["name"], repeat_units=polymer["repeat_units"],
                              chains=polymer["chains"], packing=packing, source=str(parent),
                              source_sha256=digest, source_temperature_K=source_k, temperature_K=target_k,
                              ramp_steps=ramp, ramp_ps=ramp * dt / 1000.0, conditioning_steps=conditioning,
                              sampling_steps=samples, output_every_steps=every, sampling_trace=_TRACE,
                              physical_equilibrium_established=False))

    output.mkdir(parents=True, exist_ok=False)
    for job, case, text in zip(jobs, cases, decks, strict=True):
        directory = Path(job["directory"])
        directory.mkdir()
        deck = directory / "in.lammps"
        deck.write_text(text)
        job["input_sha256"] = case["input_sha256"] = sha(deck)
        (directory / "case.json").write_text(json.dumps(case, indent=2) + "\n")
    manifest = dict(schema_version=1, kind="specific_volume", generated_only=True, MD_executed=False,
                    ensemble="undriven_anisotropic_NPT", pressure_atm=1.0, barostat_drag=barostat_drag,
                    temperature_reference_K=tg_k, below_reference_K=below_k, above_reference_K=above_k,
                    temperature_spacing_K=spacing_k, temperatures_K=temperatures, timestep_fs=dt,
                    thermostat_damping_fs=prep["thermostat_damping_fs"],
                    barostat_damping_fs=prep["barostat_damping_fs"],
                    forcefield=study["forcefield"], neighbor_check=prep.get("neighbor_check", "yes"),
                    parent_inventory=str(inventory), parent_inventory_sha256=inventory_digest,
                    ramp_rate_K_per_ps=rate, conditioning_ps=conditioning_ps, sampling_ps=sampling_ps,
                    output_interval_ps=interval, execution_order=jobs, cases=cases,
                    physical_equilibrium_established=False)
    plan = output / "plan.json"
    plan.write_text(json.dumps(manifest, indent=2) + "\n")
    return plan
