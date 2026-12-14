import json
from pathlib import Path

import pytest

from dmax2.publication.build import data_sections, sha
from dmax2.publication.protocol import study
from dmax2.publication.specific_volume import specific_volume_temperatures, write_specific_volume_plan


FIXTURES = Path(__file__).parent / "fixtures"


def _inventory(tmp_path, polymer, temperatures):
    model = FIXTURES / f"tiny_{polymer.lower()}.data"
    ids = [row[0] for row in data_sections(model)["Atoms"]]
    records = []
    for packing, temperature in enumerate(temperatures, 1):
        path = tmp_path / f"packing {packing}.data"
        velocities = "\n".join(f"{atom} 0.00 0.01 {packing / 100}" for atom in ids)
        path.write_text(model.read_text() + "\nVelocities\n\n" + velocities + "\n")
        records.append(dict(packing=packing, data_file=path.name, temperature_K=temperature, sha256=sha(path)))
    inventory = tmp_path / "parents.json"
    inventory.write_text(json.dumps(records))
    return inventory


def test_default_and_asymmetric_temperature_grids():
    assert specific_volume_temperatures(150.15) == [
        50.15, 75.15, 100.15, 125.15, 150.15, 175.15, 200.15, 225.15, 250.15,
    ]
    assert specific_volume_temperatures(260, 13, 40, 15) == [247, 260, 275, 290, 300]
    assert specific_volume_temperatures(260, 0, 20, 10) == [260, 270, 280]
    with pytest.raises(ValueError, match="strictly above 0 K"):
        specific_volume_temperatures(100)
    with pytest.raises(ValueError, match="spacing"):
        specific_volume_temperatures(200, spacing_k=0)


@pytest.mark.parametrize("polymer,repeats,conditioning,sampling,stride", [
    ("PVDF", 3, 500_000, 250_000, 1000),
    ("PDMS", 2, 1_000_000, 500_000, 2000),
])
def test_writes_independent_ramp_and_same_temperature_cases(
    tmp_path, polymer, repeats, conditioning, sampling, stride,
):
    config = study(polymer, repeats=repeats, chains=2, packings=2)
    inventory = _inventory(tmp_path, polymer, [250, 260])
    raw = write_specific_volume_plan(config, inventory, tmp_path / "out", 250)
    plan = json.loads(raw.read_text())
    assert len(plan["cases"]) == len(plan["execution_order"]) == 18
    assert plan["ensemble"] == "undriven_anisotropic_NPT" and plan["pressure_atm"] == 1.0
    assert plan["parent_inventory_sha256"] == sha(inventory)
    assert not plan["MD_executed"]
    for case, job in zip(plan["cases"], plan["execution_order"], strict=True):
        text = (Path(job["directory"]) / "in.lammps").read_text()
        assert job["input_sha256"] == sha(Path(job["directory"]) / "in.lammps")
        assert job["source_sha256"] == sha(job["source_path"])
        assert job["depends_on"] == [] and job["expected_output"] == "final.data"
        assert f'read_data "{job["source_path"]}"' in text and "velocity all" not in text
        assert " aniso 1.0 1.0 5000.0 drag 1.0" in text and " deform " not in text
        assert f"fix TRACE all ave/time {stride} 1 {stride}" in text
        assert "variable time_ps equal step*dt/1000.0" in text
        assert "variable specific_volume_cm3_g equal 1.0/v_density_g_cm3" in text
        assert text.index(f"run {conditioning}\nreset_timestep 0") < text.index("fix TRACE")
        assert text.index("fix TRACE") < text.index(f"run {sampling}\nunfix TRACE")
        assert text.index("unfix TRACE") < text.index("unfix NPT")
        difference = abs(case["source_temperature_K"] - case["temperature_K"])
        assert case["ramp_steps"] == round(difference * 4000)
        assert ("fix RAMP" in text) == (difference > 0)


def test_custom_durations_and_mandatory_prepared_parents(tmp_path):
    config = study("PVDF", repeats=3, chains=2, packings=1)
    inventory = _inventory(tmp_path, "PVDF", [250])
    config["polymer"]["name"] = "custom"
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="conditioning and sampling"):
        write_specific_volume_plan(config, inventory, output, 250)
    with pytest.raises(ValueError, match="multiple of the output spacing"):
        write_specific_volume_plan(config, inventory, output, 250, conditioning_ps=1, sampling_ps=1.5)
    path = write_specific_volume_plan(config, inventory, output, 250, conditioning_ps=1, sampling_ps=1)
    assert json.loads(path.read_text())["sampling_ps"] == 1
    parents = json.loads(inventory.read_text())
    parents[0].pop("sha256")
    parents[0]["data_file"] = str(FIXTURES / "tiny_pvdf.data")
    inventory.write_text(json.dumps(parents))
    with pytest.raises(ValueError, match="must contain finite velocities"):
        write_specific_volume_plan(config, inventory, tmp_path / "missing_velocities", 250,
                                   conditioning_ps=1, sampling_ps=1)
