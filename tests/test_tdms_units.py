"""Units of pigbrother TDMS channels: definitions, and no pint registry built per call."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pint
import pytest
from nptdms import ChannelObject, TdmsWriter

from python_magnetrun.field_defs import load_defs
from python_magnetrun.magnetdata import load_magnetdata
from python_magnetrun.magnetdata_base import _make_ureg

DEFS = load_defs("pigbrother-defs.json")


@pytest.mark.parametrize(
    "key, unit",
    [
        # Signal Stats files of 2021-08-31 to 2021-11-08: old groups, prefixed names
        ("Moy/moy_Courant_A1", "ampere"),
        ("Moy/moy_Champ_magn", "millitesla"),
        ("Sigma/sig_Tension_A2", "volt"),
        ("Low_f/lowf_Interne5", "volt"),
        ("Mid_f/midf_Courant_GR2", "ampere"),
        ("High_f/highf_ALL_externes", "volt"),
        # supra channels of a few M10 files (2021-2022)
        ("Courants_Alimentations/ChampSupra", "millitesla"),
        ("Courants_Alimentations/CourantSupra", "ampere"),
        ("Moy/moy_ChampSupra", "millitesla"),
        ("High_f/highf_CourantSupra", "ampere"),
        ("Stats_moy/moy_ChampSupra", "millitesla"),
        ("Stats_sigma/sig_CourantSupra", "ampere"),
        # probe name variants
        ("Stats_moy/moy_Interne12", "volt"),
        ("Stats_highf/highf_interne2", "volt"),
    ],
)
def test_defined_unit(key: str, unit: str) -> None:
    assert DEFS[key]["unit"] == unit


@pytest.mark.parametrize("key", ["THD/THD_UHT1_R", "THD/THD_IHT1_R", "THD/THD_IHT2_R"])
def test_thd_is_a_ratio(key: str) -> None:
    """0.056 in the file is 5.6 % (checked against the harmonics, 2026-12-08)."""
    unit = _make_ureg().parse_units(DEFS[key]["unit"])
    assert unit == _make_ureg().dimensionless


def test_every_unit_is_understood() -> None:
    ureg = _make_ureg()
    for key, definition in DEFS.items():
        if not key.startswith("_") and definition.get("unit") is not None:
            ureg.parse_expression(definition["unit"])


def _write_tdms(path: Path) -> Path:
    start = np.datetime64("2024-01-01T11:00:00", "us")
    waveform = {"wf_start_time": start, "wf_increment": 1.0, "wf_start_offset": 0.0}
    with TdmsWriter(str(path)) as writer:
        writer.write_segment(
            [
                ChannelObject("Courants_Alimentations", name, np.arange(10.0), waveform)
                for name in ("Courant_A1", "Champ_magn", "Unknown_channel")
            ]
            + [ChannelObject("Tensions_Aimant", "Interne1", np.arange(10.0), waveform)]
        )
    return path


def test_units_build_no_registry(tmp_path: Path, monkeypatch) -> None:
    """A pint registry takes about 0.1 s to build: only the shared one may be used."""
    _make_ureg()
    built = []

    class _Counting(pint.UnitRegistry):
        def __init__(self, *args, **kwargs):
            built.append(1)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(pint, "UnitRegistry", _Counting)
    data = load_magnetdata(str(_write_tdms(tmp_path / "M9_Overview_240101-1200.tdms")))
    data.Units()
    for key in data.getKeys():
        data.getUnitKey(key)
        channel = key.split("/")[-1]
        with pytest.raises(RuntimeError):
            data.getUnitKey(channel)  # the dashboard first tries the bare name
    assert data.getUnitKey("t")[1] == _make_ureg().second
    assert built == []
