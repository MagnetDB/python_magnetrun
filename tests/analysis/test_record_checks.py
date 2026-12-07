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
    PIGBROTHER_CLOCK_RATIO,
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
            "Courants_Alimentations", "Champ_magn", "millitesla", "tesla"
        )
        assert names["Courant_GR1"].channel == "Courant_GR1"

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
class TestOldOverviewFiles:
    """Before late 2021: ``Courants et Ref. Alimentations``, names with spaces."""

    MAP = {"Courants et Ref. Alimentations": {"Courant_A1", "Courant_A3", "Champ magn"}}

    def test_names_follow_the_tdms_reader(self):
        """Groups and channels are loaded under the names the reader gives them."""
        names = overview_names(self.MAP)
        assert names["Idcct1"].group == "Courants_Alimentations"
        assert (names["Field"].group, names["Field"].channel) == ("Courants_Alimentations", "Champ_magn")

    def test_lag_of_an_old_record(self, monkeypatch):
        groups = _overview_groups()
        monkeypatch.setattr(record_checks, "_overview_channel_map", lambda record: self.MAP)
        monkeypatch.setattr(record_checks, "_load_overview_group", lambda f, h, group: groups[group])
        monkeypatch.setattr(record_checks, "_load_pupitre_file", lambda f, h, keys: _pupitre(400, 900))
        rec = OverviewRecord(filename="M9_Overview_200605-0820", housing="M9",
                             sources=FileSet(overview=["/d/o.tdms"], pupitre=["/d/p.txt"]))
        _, lags = check_overview_record(rec, [])
        assert lags["p.txt"]["lag_s"] == pytest.approx(LAG, abs=0.1)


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
    def test_lag_of_a_short_file_inside_the_overview(self):
        ref = _overview_groups()["Courants_Alimentations"]
        lag = pupitre_lag(_pupitre(400, 900), ref)
        assert lag["lag_s"] == pytest.approx(LAG, abs=0.1)
        assert lag["method"] == "least_squares"
        assert lag["reference"] == "Idcct1/Courant_A1"
        assert lag["residual_a"] == pytest.approx(0.0, abs=1.0)

    @pytest.mark.parametrize("true_lag", [-221.0, 450.0, 3378.0, -3700.0])
    def test_large_lags_and_a_missing_hour(self, true_lag):
        """Up to 600 s, or around one hour (summer time missing on one clock)."""
        ref = _overview_groups()["Courants_Alimentations"]
        lag = pupitre_lag(_pupitre(0, 1300, true_lag), ref)
        assert lag["lag_s"] == pytest.approx(true_lag, abs=0.1)

    def test_pupitre_file_longer_than_the_overview(self):
        ref = _overview_groups()["Courants_Alimentations"]
        part = ref[ref["t"].between(350, 800)].reset_index(drop=True)
        assert pupitre_lag(_pupitre(0, 1300), part)["lag_s"] == pytest.approx(LAG, abs=0.1)

    def test_gap_between_overview_files_is_not_interpolated(self):
        ref = _overview_groups()["Courants_Alimentations"]
        ref = ref[~ref["t"].between(480, 720)].reset_index(drop=True)
        lag = pupitre_lag(_pupitre(0, 1300), ref)
        assert lag["lag_s"] == pytest.approx(LAG, abs=0.1)
        assert lag["residual_a"] == pytest.approx(0.0, abs=1.0)

    def test_error_when_the_current_does_not_vary(self):
        ref = _overview_groups()["Courants_Alimentations"]
        lag = pupitre_lag(_pupitre(310, 490), ref)  # plateau only: any lag fits
        assert set(lag) == {"error"}

    def test_error_when_no_lag_fits(self):
        """Another run attached by mistake: an error, not a doubtful lag."""
        ref = _overview_groups()["Courants_Alimentations"]
        other = _pupitre(0, 1300)
        other["Idcct1"] = other["Idcct3"] = 9000 * np.abs(np.sin(other["t"] / 90.0))
        assert set(pupitre_lag(other, ref)) == {"error"}

    def test_falls_back_to_idcct3(self):
        ref = _overview_groups()["Courants_Alimentations"].drop(columns=["Courant_A1"])
        lag = pupitre_lag(_pupitre(400, 900), ref)
        assert lag["reference"] == "Idcct3/Courant_A3"

    def test_error_without_reference_pair(self):
        ref = _overview_groups()["Courants_Alimentations"].drop(
            columns=["Courant_A1", "Courant_A3"]
        )
        lag = pupitre_lag(_pupitre(400, 900), ref)
        assert set(lag) == {"error"}

    def test_error_without_overlap(self):
        ref = _overview_groups(n=200)["Courants_Alimentations"]
        ref["timestamp"] += pd.Timedelta(days=1)
        assert set(pupitre_lag(_pupitre(400, 900), ref)) == {"error"}


# =============================================================================
# pigbrother clock drift
# =============================================================================
def _long_current(t: np.ndarray) -> np.ndarray:
    """A current [A] with a ramp every 10 to 20 min over several hours."""
    edges = np.cumsum(np.r_[300, np.tile([600, 900, 1200], 12)])
    steps = np.tile([9000, -4000, 3000, -6000, 5000, -7000], 7)[: len(edges)]
    return sum(s * np.clip((t - e) / 60, 0, 1) for e, s in zip(edges, steps, strict=True))


def _drifting_file(start: float, stop: float) -> pd.DataFrame:
    """One Overview file over true time [start, stop): its clock gains 0.173 % from its start."""
    true = start + np.arange(0, (stop - start) * PIGBROTHER_CLOCK_RATIO) / PIGBROTHER_CLOCK_RATIO
    t = np.arange(len(true), dtype=float)  # declared step: 1 s
    return pd.DataFrame({
        "t": t, "timestamp": ORIGIN + pd.to_timedelta(start + t, unit="s"),
        "Courant_A1": _long_current(true),
    })


class TestClockDrift:
    @pytest.fixture()
    def load(self, monkeypatch):
        """_load_overview_group on drifting files, given as (start, stop) true times [s]."""
        def run(*spans):
            files = {f"f{i}.tdms": _drifting_file(*s) for i, s in enumerate(spans)}
            monkeypatch.setattr(
                record_checks, "load_files_data",
                lambda names, housing, group, keys: files[names[0]].copy(),
            )
            return record_checks._load_overview_group(list(files), "M9", "Courants_Alimentations")
        return run

    def _pupitre(self, start, stop):
        t = np.arange(start, stop, dtype=float)
        return pd.DataFrame({
            "timestamp": ORIGIN + pd.to_timedelta(t + LAG, unit="s"), "Idcct1": _long_current(t),
        })

    @pytest.mark.parametrize("spans", [[(0, 25000)], [(0, 12000), (12100, 25000)]])
    def test_drift_removed_in_each_file(self, load, spans):
        """7 h drift by 43 s; with two files the drift starts again in the second one."""
        df = load(*spans)
        seconds = (df["timestamp"] - ORIGIN).dt.total_seconds().to_numpy()
        assert np.abs(df["Courant_A1"] - _long_current(seconds)).max() < 1.0
        assert df["t"].to_numpy() == pytest.approx(seconds, abs=1e-3)
        lag = pupitre_lag(self._pupitre(0, 25000), df)
        assert lag["lag_s"] == pytest.approx(LAG, abs=0.1)
        assert lag["residual_a"] < 20

    def test_no_file_loaded(self, monkeypatch):
        monkeypatch.setattr(record_checks, "load_files_data", lambda *a: pd.DataFrame())
        assert record_checks._load_overview_group(["f.tdms"], "M9", "g").empty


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

    def test_reversed_polarity_is_not_a_mismatch(self):
        """pigbrother gives a negative field when the polarity is reversed, the pupitre never does."""
        values = field_file_values(_pupitre(400, 900), _overview_field(-1.0), LAG, 1.0)
        assert values["scale"] == pytest.approx(0.0, abs=1e-6)
        assert values["time"] == pytest.approx(0.0, abs=1e-6)

    def test_polarity_changed_within_the_file(self):
        other = _overview_field()
        other.loc[other.index >= 600, "Field"] *= -1
        values = field_file_values(_pupitre(400, 900), other, LAG, 1.0)
        assert values["time"] == pytest.approx(0.0, abs=1e-2)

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
        assert all(lag["lag_s"] == pytest.approx(LAG, abs=0.1) for lag in lags.values())
        assert all(lag["clock_ratio"] == PIGBROTHER_CLOCK_RATIO for lag in lags.values())
        assert sorted(set(loaded_groups)) == ["Courants_Alimentations", "Tensions_Alimentations"]

    def test_without_rules_only_needed_groups_load(self, record):
        rec, loaded_groups = record
        checks, _ = check_overview_record(rec, [])
        assert [c["name"] for c in checks] == ["Field_scale", "Field_time"]
        assert set(loaded_groups) == {"Courants_Alimentations"}
