"""
Tests for python_magnetrun.analysis.record_checks (overview-record checks).

Synthetic DataFrames and monkeypatched loaders only: no real Overview or
pupitre files are available in this repository.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from python_magnetrun.analysis import record_checks
from python_magnetrun.analysis.loaders import FileSet
from python_magnetrun.analysis.processing import OverviewRecord
from python_magnetrun.analysis.record_checks import (
    OverviewChannel,
    check_overview_record,
    field_cross_checks,
    field_file_values,
    overview_frame,
    overview_names,
    overview_rule_checks,
    pupitre_lag,
)

ORIGIN = pd.Timestamp(datetime(2025, 7, 1, 10, 0, 0))
LAG = 33  # [s] pupitre clock ahead of pigbrother


def _current(t: np.ndarray) -> np.ndarray:
    """A current [A] with distinct ramps and plateaux, so the lag is unique."""
    return (
        20000 * np.clip((t - 100) / 200, 0, 1)
        - 8000 * np.clip((t - 500) / 50, 0, 1)
        + 6000 * np.clip((t - 700) / 120, 0, 1)
        - 18000 * np.clip((t - 1000) / 100, 0, 1)
    )


def _overview_groups(n: int = 1300, field_factor: float = 1.0, zero_field: bool = False):
    """Raw Overview groups at 1 Hz on the pigbrother clock (Field = 1e-3 T/A × I)."""
    t = np.arange(n, dtype=float)
    ts = ORIGIN + pd.to_timedelta(t, unit="s")
    i = _current(t)
    courants = pd.DataFrame({
        "t": t, "timestamp": ts,
        "Courant_A1": i / 2, "Courant_A2": i / 2, "Courant_A3": i / 2,
        "Champ_magn": 0.0 * i if zero_field else 1e-3 * i * 1000 * field_factor,  # [mT]
    })
    tensions = pd.DataFrame({
        "t": t, "timestamp": ts,
        "Tension_A1": 0.01 * i, "Tension_A2": 0.01 * i + 2.0,
    })
    return {"Courants_Alimentations": courants, "Tensions_Alimentations": tensions}


def _pupitre(start: float, stop: float, lag: float = LAG) -> pd.DataFrame:
    """Pupitre rows (1 Hz) over true time [start, stop), timestamps shifted by *lag*."""
    t = np.arange(start, stop, dtype=float)
    i = _current(t)
    return pd.DataFrame({
        "t": t - start,
        "timestamp": ORIGIN + pd.to_timedelta(t + lag, unit="s"),
        "Field": 1e-3 * i, "Idcct1": i / 2, "Idcct3": i / 2,
    })


CHANNEL_MAP = {
    "Courants_Alimentations": {"Courant_A1", "Courant_A2", "Courant_A3", "Champ_magn"},
    "Tensions_Alimentations": {"Tension_A1", "Tension_A2"},
}


# =============================================================================
# overview_names
# =============================================================================
class TestOverviewNames:
    def test_aliased_channel_takes_pupitre_name_and_units(self):
        names = overview_names(CHANNEL_MAP)
        assert names["Field"] == OverviewChannel(
            "Courants_Alimentations", "Champ_magn", "millitesla", "tesla"
        )
        assert names["Idcct1"].channel == "Courant_A1"
        assert "Courant_A1" not in names
        assert "Champ_magn" not in names

    def test_channel_without_alias_keeps_bare_name(self):
        names = overview_names(CHANNEL_MAP)
        assert names["Tension_A1"] == OverviewChannel(
            "Tensions_Alimentations", "Tension_A1", None, None
        )

    def test_spaces_are_normalised(self):
        names = overview_names({"Courants Alimentations": {"Champ magn", "Courant GR1"}})
        assert names["Field"] == OverviewChannel(
            "Courants Alimentations", "Champ magn", "millitesla", "tesla"
        )
        assert names["Courant_GR1"].channel == "Courant GR1"

    def test_ambiguous_bare_name_is_left_out(self):
        names = overview_names({"G1": {"X"}, "G2": {"X", "Y"}})
        assert "X" not in names
        assert names["Y"].group == "G2"

    def test_non_identifier_channel_is_left_out(self):
        names = overview_names({"Tensions_Aimant": {"Interne1-2"}})
        assert names == {}


# =============================================================================
# overview_frame
# =============================================================================
class TestOverviewFrame:
    def test_renames_converts_and_joins_groups(self):
        groups = _overview_groups()
        names = overview_names(CHANNEL_MAP)
        frame = overview_frame(groups, names, ["Field", "Tension_A1", "Idcct1"])
        assert list(frame.columns) == ["timestamp", "Field", "Tension_A1", "Idcct1"]
        assert len(frame) == len(groups["Courants_Alimentations"])
        # mT -> T
        assert frame["Field"].max() == pytest.approx(20.0)
        assert frame["Tension_A1"].iloc[400] == pytest.approx(
            groups["Tensions_Alimentations"]["Tension_A1"].iloc[400]
        )

    def test_unknown_names_are_skipped(self):
        frame = overview_frame(_overview_groups(), overview_names(CHANNEL_MAP), ["Nope"])
        assert list(frame.columns) == ["timestamp"]


# =============================================================================
# overview_rule_checks
# =============================================================================
class TestOverviewRuleChecks:
    RULE = {"name": "U_A1_vs_A2", "expr": "Tension_A1 - Tension_A2", "stat": "max_abs",
            "tol": 1.0, "unit": "V", "tag": "check:x", "scope": "housing"}

    def _frame(self):
        names = overview_names(CHANNEL_MAP)
        return overview_frame(_overview_groups(), names, ["Tension_A1", "Tension_A2"])

    def test_failed_rule(self):
        (check,) = overview_rule_checks(self._frame(), [self.RULE])
        assert check["kind"] == "rule" and check["source"] == "overview"
        assert check["value"] == pytest.approx(2.0)
        assert check["ok"] is False
        assert (check["tag"], check["scope"], check["missing"]) == ("check:x", "housing", [])

    def test_passing_rule(self):
        (check,) = overview_rule_checks(self._frame(), [dict(self.RULE, tol=3.0)])
        assert check["ok"] is True

    def test_missing_column_gives_none(self):
        (check,) = overview_rule_checks(
            self._frame(), [dict(self.RULE, expr="Tension_A1 - Tension_A3")]
        )
        assert (check["ok"], check["value"], check["missing"]) == (None, None, ["Tension_A3"])


# =============================================================================
# pupitre_lag
# =============================================================================
class TestPupitreLag:
    @pytest.mark.xfail(
        strict=True,
        reason="pupitre_lag finds 24 s instead of 33 s: the Overview is cropped to the "
        "pupitre window before the lag is known",
    )
    def test_lag_of_a_short_file_inside_the_overview(self):
        ref = _overview_groups()["Courants_Alimentations"]
        lag = pupitre_lag(_pupitre(400, 900), ref, "rec")
        assert lag["lag_s"] == pytest.approx(LAG, abs=1)
        assert lag["method"] == "resample_1s"
        assert lag["reference"] == "Idcct1/Courant_A1"

    def test_falls_back_to_idcct3(self):
        ref = _overview_groups()["Courants_Alimentations"].drop(columns=["Courant_A1"])
        lag = pupitre_lag(_pupitre(400, 900), ref, "rec")
        assert lag["reference"] == "Idcct3/Courant_A3"

    def test_error_without_reference_pair(self):
        ref = _overview_groups()["Courants_Alimentations"].drop(
            columns=["Courant_A1", "Courant_A3"]
        )
        lag = pupitre_lag(_pupitre(400, 900), ref, "rec")
        assert set(lag) == {"error"}

    def test_error_without_overlap(self):
        ref = _overview_groups(n=200)["Courants_Alimentations"]
        lag = pupitre_lag(_pupitre(600, 900), ref, "rec")
        assert set(lag) == {"error"}


# =============================================================================
# field_file_values
# =============================================================================
def _overview_field(field_factor: float = 1.0, zero_field: bool = False) -> pd.DataFrame:
    groups = _overview_groups(field_factor=field_factor, zero_field=zero_field)
    return overview_frame(groups, overview_names(CHANNEL_MAP), ["Field"])


class TestFieldFileValues:
    def test_aligned_after_lag(self):
        values = field_file_values(_pupitre(400, 900), _overview_field(), LAG, 1.0)
        assert values["n"] > 300
        assert values["scale"] == pytest.approx(0.0, abs=1e-6)
        assert values["time"] == pytest.approx(0.0, abs=1e-6)
        assert values["reason"] is None

    def test_scale_mismatch(self):
        values = field_file_values(_pupitre(400, 900), _overview_field(1.02), LAG, 1.0)
        assert values["scale"] == pytest.approx(0.02, rel=1e-3)

    def test_without_lag_the_time_value_grows(self):
        values = field_file_values(_pupitre(400, 900), _overview_field(), 0.0, 1.0)
        assert values["time"] > 0.05

    def test_no_rows_above_min_field(self):
        values = field_file_values(_pupitre(400, 900), _overview_field(), LAG, 100.0)
        assert (values["n"], values["scale"], values["time"]) == (0, None, None)
        assert "1" in values["reason"] or "100" in values["reason"]

    def test_zero_overview_field(self):
        values = field_file_values(_pupitre(400, 900), _overview_field(zero_field=True), LAG, 1.0)
        assert (values["scale"], values["time"]) == (None, None)
        assert "zero" in values["reason"]


# =============================================================================
# field_cross_checks (worst file)
# =============================================================================
def _values(scale, time, n=100, reason=None):
    return {"n": n, "scale": scale, "time": time, "reason": reason}


class TestFieldCrossChecks:
    def test_worst_file_decides(self):
        per_file = {"a.txt": _values(0.001, 0.01), "b.txt": _values(0.02, 0.03)}
        scale, time = field_cross_checks(per_file, scale_tol=0.005, time_tol=0.05)
        assert (scale["kind"], scale["name"]) == ("cross", "Field_scale")
        assert scale["value"] == pytest.approx(0.02)
        assert scale["ok"] is False
        assert scale["files"] == {"a.txt": 0.001, "b.txt": 0.02}
        assert (time["name"], time["value"], time["ok"]) == ("Field_time", 0.03, True)

    def test_none_files_do_not_count(self):
        per_file = {
            "a.txt": _values(0.001, 0.01),
            "b.txt": _values(None, None, n=0, reason="no rows above 1 T"),
        }
        scale, _ = field_cross_checks(per_file, scale_tol=0.005, time_tol=0.05)
        assert (scale["value"], scale["ok"]) == (0.001, True)
        assert scale["files"] == {"a.txt": 0.001, "b.txt": None}
        assert scale["reasons"] == {"b.txt": "no rows above 1 T"}

    def test_all_files_none(self):
        per_file = {"a.txt": _values(None, None, n=0, reason="zero")}
        scale, time = field_cross_checks(per_file, scale_tol=0.005, time_tol=0.05)
        assert (scale["value"], scale["ok"], time["ok"]) == (None, None, None)

    def test_time_tol_none_records_value_only(self):
        per_file = {"a.txt": _values(0.001, 0.2)}
        _, time = field_cross_checks(per_file, scale_tol=0.005, time_tol=None)
        assert (time["value"], time["ok"]) == (0.2, None)


# =============================================================================
# check_overview_record
# =============================================================================
class TestCheckOverviewRecord:
    @pytest.fixture()
    def record(self, monkeypatch):
        groups = _overview_groups(field_factor=1.0)
        pupitre = {
            "/d/2025.07.01 - 10:06:40.txt": _pupitre(400, 700),
            "/d/2025.07.01 - 10:11:40.txt": _pupitre(700, 1100),
        }
        loaded_groups = []

        def fake_map(record):
            return CHANNEL_MAP

        def fake_group(files, housing, group):
            loaded_groups.append(group)
            return groups[group]

        def fake_pupitre(file, housing, keys):
            return pupitre[file]

        monkeypatch.setattr(record_checks, "_overview_channel_map", fake_map)
        monkeypatch.setattr(record_checks, "_load_overview_group", fake_group)
        monkeypatch.setattr(record_checks, "_load_pupitre_file", fake_pupitre)
        rec = OverviewRecord(
            filename="M9_Overview_250701-1000",
            housing="M9",
            sources=FileSet(overview=["/d/M9_Overview_250701-1000.tdms"], pupitre=list(pupitre)),
        )
        return rec, loaded_groups

    @pytest.mark.xfail(
        strict=True,
        reason="Field_time fails: wrong pupitre_lag (see TestPupitreLag)",
    )
    def test_checks_and_lags(self, record):
        rec, loaded_groups = record
        rule = {"name": "U_A1_vs_A2", "expr": "Tension_A1 - Tension_A2", "stat": "max_abs",
                "tol": 1.0, "tag": "check:x"}
        checks, lags = check_overview_record(rec, [rule], time_tol=0.05)
        by_name = {c["name"]: c for c in checks}
        assert by_name["U_A1_vs_A2"]["ok"] is False
        assert by_name["Field_scale"]["ok"] is True
        assert by_name["Field_time"]["ok"] is True
        assert set(lags) == {"2025.07.01 - 10:06:40.txt", "2025.07.01 - 10:11:40.txt"}
        assert all(lag["lag_s"] == pytest.approx(LAG, abs=1) for lag in lags.values())
        assert sorted(set(loaded_groups)) == ["Courants_Alimentations", "Tensions_Alimentations"]

    def test_without_rules_only_needed_groups_load(self, record):
        rec, loaded_groups = record
        checks, _ = check_overview_record(rec, [])
        assert [c["name"] for c in checks] == ["Field_scale", "Field_time"]
        assert set(loaded_groups) == {"Courants_Alimentations"}
