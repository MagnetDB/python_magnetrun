"""
record_checks — Checks of one overview record: Overview rules and pupitre ↔ Overview field.

Two kinds of checks, both returned as plain dicts (stored as JSON by the
caller, ``to_duckdb/check_overview_records.py``):

- **Overview rules** (``kind: "rule"``, ``source: "overview"``): the same
  rules as the pupitre ETL (:data:`~python_magnetrun.runetl.RULE_STATS`), on
  the record's Overview files joined end to end. Channels are named after
  their pupitre alias when they have one (``Courant_A1`` → ``Idcct1``,
  ``Champ_magn`` → ``Field`` converted to the pupitre unit), otherwise by
  their bare channel name (``Tension_A1``); see :func:`overview_names`.
- **Field cross-check** (``kind: "cross"``): pupitre ``Field`` against the
  Overview ``Champ_magn``, both computed from the factors in use, so they
  should agree. Absolute values are compared: the pigbrother field is
  negative when the polarity is reversed, the pupitre field never is. The
  pigbrother clock drift is removed from each Overview file
  (:data:`PIGBROTHER_CLOCK_RATIO`), one clock lag is fitted per pupitre file
  (:func:`pupitre_lag`), then per file (:func:`field_file_values`), over the
  rows where ``|Field| > min_field``:

  - ``Field_scale`` = ``|median(Overview / pupitre) − 1|``: a different
    field factor in one of the two systems;
  - ``Field_time`` = p95 of ``|Overview − pupitre| / |pupitre|``: timing
    (lag, gaps, wrong file attached).

  The record takes the **worst file** (:func:`field_cross_checks`).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..runetl import RULE_STATS, rule_columns
from .field_comparison import (
    REFERENCE_LAG_KEYS,
    _convert_units,
    _interpolate_onto,
    _load_overview_channel_map,
    discover_pupitre_pigbrother_fields,
)
from .loaders import FileSet, load_files_data
from .synchronization import apply_lag_correction

if TYPE_CHECKING:
    from .processing import OverviewRecord

logger = logging.getLogger("python_magnetrun.analysis.record_checks")

#: Rows with ``|Field|`` at or below this value [T] are left out of the field cross-check.
FIELD_MIN_T = 1.0
#: Tolerance of ``Field_scale`` (relative, 0.5 %).
FIELD_SCALE_TOL = 0.005
#: Tolerance of ``Field_time`` (relative, 1 %).
FIELD_TIME_TOL = 0.01

#: Time elapsed in a pigbrother file / true time. The declared ``wf_increment`` is
#: 0.1732 % too long (about 4808 Hz sampled, 4800 Hz declared): measured on current
#: ramps against Cirrus, dmesg and pupitre, and on the 50 Hz mains in raw TDMS files.
PIGBROTHER_CLOCK_RATIO = 1.001732
#: Half-width of the lag search [s].
LAG_SEARCH_S = 600.0
#: Centres [s] of the second search: summer time missing on one of the two clocks.
LAG_HOUR_CENTRES_S = (3600.0, -3600.0)
#: A fit is accepted when its residual is at most this fraction of the current range.
LAG_MAX_RESIDUAL = 0.02
#: Smallest current variation [A] that determines a lag.
LAG_MIN_RANGE_A = 500.0
#: Overview samples further apart than this [s] are not interpolated (gap between files).
_MAX_GAP_S = 5.0

_PUPITRE_KEYS = ["Field", *REFERENCE_LAG_KEYS]


@dataclass(frozen=True)
class OverviewChannel:
    """Where a rule name is read in an Overview file.

    Attributes
    ----------
    group : str
        TDMS group name, as given by the TDMS reader (:func:`_normalise`).
    channel : str
        TDMS channel name, as given by the TDMS reader.
    unit : str, optional
        Unit of the channel (``pigbrother-defs.json``), for an aliased channel.
    target_unit : str, optional
        Unit of the pupitre alias (``pupitre-defs.json``); the values are
        converted to it when it differs from *unit*.
    """

    group: str
    channel: str
    unit: str | None = None
    target_unit: str | None = None


def _normalise(name: str) -> str:
    """Name the TDMS reader gives to a group or channel (``magnetdata._fromtdms``).

    ``Champ magn`` → ``Champ_magn``; ``Courants et Ref. Alimentations`` (files
    before late 2021) → ``Courants_Alimentations``.
    """
    return name.replace(" ", "_").replace("_et_Ref.", "")


def overview_names(
    channel_map: dict[str, set[str]],
    pupitre_defs_file: str = "pupitre-defs.json",
    pigbrother_defs_file: str = "pigbrother-defs.json",
) -> dict[str, OverviewChannel]:
    """Name the channels of an Overview file for rules.

    Parameters
    ----------
    channel_map : dict
        ``{group: {channel, ...}}`` of the file(s), as read from the TDMS
        structure; names may contain spaces (older files).
    pupitre_defs_file, pigbrother_defs_file : str, optional
        Defs files giving the pupitre aliases and units.

    Returns
    -------
    dict[str, OverviewChannel]
        Rule name → channel. A channel with a pupitre alias takes the alias
        (``Idcct1``, ``Field``); any other channel takes its bare name with
        spaces replaced by ``_`` (``Tension_A1``). A bare name found in
        several groups, or that is not a Python identifier
        (``Interne1-2``), is left out.
    """
    aliases = {
        (af.pigbrother_group, af.pigbrother_channel): af
        for af in discover_pupitre_pigbrother_fields(pupitre_defs_file, pigbrother_defs_file)
    }
    names: dict[str, OverviewChannel] = {}
    bare: dict[str, list[OverviewChannel]] = {}
    for raw_group in sorted(channel_map):
        group = _normalise(raw_group)
        for name in sorted({_normalise(channel) for channel in channel_map[raw_group]}):
            af = aliases.get((group, name))
            if af is not None:
                names[af.pupitre_key] = OverviewChannel(
                    group, name, af.pigbrother_unit, af.pupitre_unit
                )
            elif name.isidentifier():
                bare.setdefault(name, []).append(OverviewChannel(group, name))
    for name, entries in bare.items():
        if len(entries) == 1 and name not in names:
            names[name] = entries[0]
    return names


def overview_frame(
    group_frames: dict[str, pd.DataFrame],
    names: dict[str, OverviewChannel],
    wanted: list[str],
) -> pd.DataFrame:
    """Build one DataFrame of Overview channels under their rule names.

    Parameters
    ----------
    group_frames : dict[str, :class:`~pandas.DataFrame`]
        Loaded TDMS groups (``timestamp`` + channels), by reader group name.
    names : dict[str, OverviewChannel]
        From :func:`overview_names`.
    wanted : list[str]
        Rule names to include; those not found are skipped.

    Returns
    -------
    :class:`~pandas.DataFrame`
        ``timestamp`` then the found names, in the order of *wanted*, in
        their pupitre unit. Groups are joined on the nearest timestamp
        (within 0.5 s).
    """
    present = [
        n for n in dict.fromkeys(wanted)
        if n in names
        and names[n].group in group_frames
        and names[n].channel in group_frames[names[n].group].columns
    ]
    frame: pd.DataFrame | None = None
    for group in dict.fromkeys(names[n].group for n in present):
        columns = {names[n].channel: n for n in present if names[n].group == group}
        part = group_frames[group][["timestamp", *columns]].rename(columns=columns)
        if frame is None:
            frame = part.reset_index(drop=True)
        else:
            frame = pd.merge_asof(
                frame.sort_values("timestamp"),
                part.sort_values("timestamp"),
                on="timestamp",
                direction="nearest",
                tolerance=pd.Timedelta(seconds=0.5),
            )
    if frame is None:
        first = next(iter(group_frames.values()), pd.DataFrame({"timestamp": []}))
        return first[["timestamp"]].reset_index(drop=True)
    for n in present:
        ch = names[n]
        if ch.unit and ch.target_unit and ch.unit != ch.target_unit:
            frame[n] = _convert_units(frame[n].to_numpy(dtype=float), ch.unit, ch.target_unit)
    return frame[["timestamp", *present]]


def overview_rule_checks(frame: pd.DataFrame, rules: list[dict]) -> list[dict]:
    """Evaluate rules on an Overview frame.

    Parameters
    ----------
    frame : :class:`~pandas.DataFrame`
        From :func:`overview_frame`.
    rules : list[dict]
        ``name``, ``expr``, ``stat``, ``tol`` and optionally ``unit``,
        ``tag``, ``scope`` (as merged by ``to_duckdb``).

    Returns
    -------
    list[dict]
        One result per rule, as the pupitre ETL's, plus ``source:
        "overview"``: ``value`` (the statistic, NaN ignored) and ``ok``
        (``value ≤ tol``); both ``None`` when a column is ``missing``.
    """
    results = []
    for rule in rules:
        columns = rule_columns(rule["expr"])
        result = {
            "kind": "rule",
            "source": "overview",
            "name": rule["name"],
            "scope": rule.get("scope"),
            "expr": rule["expr"],
            "stat": rule["stat"],
            "value": None,
            "tol": rule["tol"],
            "unit": rule.get("unit"),
            "tag": rule.get("tag"),
            "missing": [c for c in columns if c not in frame.columns],
            "ok": None,
        }
        if not result["missing"]:
            value = RULE_STATS[rule["stat"]](frame.eval(rule["expr"]))
            if value == value:  # not NaN
                result["value"] = float(value)
                result["ok"] = bool(value <= rule["tol"])
        results.append(result)
    return results


def _lag_residual(
    lag: float, tp: np.ndarray, yp: np.ndarray, to: np.ndarray, yo: np.ndarray
) -> tuple[float, float]:
    """Residual of one lag: (rms / current range, rms [A]); ``inf`` when too little is compared."""
    x = tp - lag
    i = np.searchsorted(to, x)
    ok = (i > 0) & (i < len(to))
    ok[ok] = to[i[ok]] - to[i[ok] - 1] <= _MAX_GAP_S
    if ok.sum() < 0.5 * min(len(tp), len(to)):
        return np.inf, np.inf
    span = float(np.ptp(yp[ok]))
    if span < LAG_MIN_RANGE_A:
        return np.inf, np.inf
    rms = float(np.sqrt(np.mean((np.interp(x[ok], to, yo) - yp[ok]) ** 2)))
    return rms / span, rms


def _best_lag(centre: float, *signals: np.ndarray) -> tuple[float, float, float]:
    """Least-squares lag within ``LAG_SEARCH_S`` of *centre*: (relative residual, rms [A], lag [s])."""
    best = (np.inf, np.inf, centre)
    for step, half in ((1.0, LAG_SEARCH_S), (0.1, 1.0)):
        middle = best[2]
        for lag in middle + np.arange(-round(half / step), round(half / step) + 1) * step:
            best = min(best, (*_lag_residual(lag, *signals), float(lag)))
        if not np.isfinite(best[0]):
            break
    return best


def pupitre_lag(pupitre_df: pd.DataFrame, reference_df: pd.DataFrame) -> dict[str, Any]:
    """Clock lag of one pupitre file against the Overview, by least squares on a current.

    The lag minimises the rms difference between the two currents, relative to
    the range of the current compared, over ±:data:`LAG_SEARCH_S`; when the
    fit is poor (:data:`LAG_MAX_RESIDUAL`), it is searched again around one
    hour (:data:`LAG_HOUR_CENTRES_S`). The first pair of
    :data:`~python_magnetrun.analysis.field_comparison.REFERENCE_LAG_KEYS`
    present on both sides, with a current that varies, is used.

    Parameters
    ----------
    pupitre_df : :class:`~pandas.DataFrame`
        One pupitre file: ``timestamp``, ``Idcct1`` and/or ``Idcct3`` [A].
    reference_df : :class:`~pandas.DataFrame`
        Overview data with the clock drift removed
        (:func:`_load_overview_group`): ``timestamp``, ``Courant_A1`` and/or
        ``Courant_A3`` [A].

    Returns
    -------
    dict
        ``lag_s`` [s] (subtract it from the pupitre timestamps to get the
        Overview clock; positive when the pupitre clock is ahead), ``method``,
        ``reference``, ``residual_a`` (rms [A]) and ``residual_rel`` (rms /
        current range); or only ``error`` when no lag fits.
    """
    fields = {af.pupitre_key: af for af in discover_pupitre_pigbrother_fields()}
    reason = "no reference current on both sides"
    for key in REFERENCE_LAG_KEYS:
        af = fields.get(key)
        if af is None or key not in pupitre_df or af.pigbrother_channel not in reference_df:
            continue
        p = pupitre_df[["timestamp", key]].dropna().sort_values("timestamp")
        o = reference_df[["timestamp", af.pigbrother_channel]].dropna().sort_values("timestamp")
        if len(p) < 2 or len(o) < 2:
            reason = "no current data"
            continue
        yp = p[key].to_numpy(dtype=float)
        if np.ptp(yp) < LAG_MIN_RANGE_A:
            reason = f"{key} varies by less than {LAG_MIN_RANGE_A:g} A"
            continue
        origin = o["timestamp"].iloc[0]
        signals = (
            (p["timestamp"] - origin).dt.total_seconds().to_numpy(), yp,
            (o["timestamp"] - origin).dt.total_seconds().to_numpy(),
            o[af.pigbrother_channel].to_numpy(dtype=float),
        )
        best = _best_lag(0.0, *signals)
        if best[0] > LAG_MAX_RESIDUAL:
            best = min(best, *(_best_lag(c, *signals) for c in LAG_HOUR_CENTRES_S))
        relative, rms, lag = best
        if relative <= LAG_MAX_RESIDUAL:
            return {
                "lag_s": round(lag, 1),
                "method": "least_squares",
                "reference": f"{key}/{af.pigbrother_channel}",
                "residual_a": rms,
                "residual_rel": relative,
            }
        reason = (
            f"no lag fits {key} (best residual {100 * relative:.1f} % of the current range at {lag:.0f} s)"
            if np.isfinite(relative) else "no time overlap between the pupitre file and the Overview"
        )
    return {"error": reason}


def field_file_values(
    pupitre_df: pd.DataFrame,
    overview_field: pd.DataFrame,
    lag_s: float,
    min_field: float = FIELD_MIN_T,
) -> dict[str, Any]:
    """Field cross-check values of one pupitre file, on absolute fields.

    Parameters
    ----------
    pupitre_df : :class:`~pandas.DataFrame`
        One pupitre file: ``timestamp``, ``Field`` [T].
    overview_field : :class:`~pandas.DataFrame`
        Overview ``timestamp``, ``Field`` [T] (:func:`overview_frame`).
    lag_s : float
        Lag of the file [s] (:func:`pupitre_lag`).
    min_field : float, optional
        Only rows with ``|Field| > min_field`` [T] count.

    Returns
    -------
    dict
        ``n`` (rows used), ``scale`` (``|median(ratio) − 1|``), ``time``
        (p95 of the relative difference), ``reason`` (why ``scale`` and
        ``time`` are ``None``, else ``None``).
    """
    out: dict[str, Any] = {"n": 0, "scale": None, "time": None, "reason": None}
    if "Field" not in pupitre_df or "Field" not in overview_field:
        out["reason"] = "no Field channel"
        return out
    corrected = apply_lag_correction(pupitre_df[["timestamp", "Field"]], lag_s).dropna()
    other = overview_field[["timestamp", "Field"]].dropna()
    if len(corrected) < 2 or len(other) < 2:
        out["reason"] = "no Field data"
        return out
    # absolute before interpolating: no false zero between two samples of opposite sign
    corrected["Field"], other["Field"] = corrected["Field"].abs(), other["Field"].abs()
    actual, predicted = _interpolate_onto(corrected, "Field", other, "Field")
    if len(actual) == 0:
        out["reason"] = "no time overlap"
        return out
    if not np.any(predicted):
        out["reason"] = "Overview field is zero"
        return out
    mask = actual > min_field
    out["n"] = int(mask.sum())
    if not out["n"]:
        out["reason"] = f"no rows above {min_field:g} T"
        return out
    a, p = actual[mask], predicted[mask]
    out["scale"] = float(abs(np.median(p / a) - 1.0))
    out["time"] = float(np.quantile(np.abs(p - a) / a, 0.95))
    return out


def field_cross_checks(
    per_file: dict[str, dict[str, Any]],
    scale_tol: float | None = FIELD_SCALE_TOL,
    time_tol: float | None = FIELD_TIME_TOL,
    min_field: float = FIELD_MIN_T,
) -> list[dict]:
    """Record-level field cross-checks: the worst file decides.

    Parameters
    ----------
    per_file : dict
        Pupitre file name → :func:`field_file_values` result.
    scale_tol, time_tol : float, optional
        Tolerances of ``Field_scale`` and ``Field_time``; ``None``: the
        value is recorded, ``ok`` stays ``None``.
    min_field : float, optional
        Threshold used [T], recorded in the checks.

    Returns
    -------
    list[dict]
        ``Field_scale`` and ``Field_time`` (``kind: "cross"``): ``value`` =
        the largest file value, ``ok`` = ``value ≤ tol``; ``files`` (value
        per file, ``None`` when not evaluated), ``rows``, ``reasons``. Both
        ``None`` when no file could be evaluated.
    """
    checks = []
    for key, name, stat, tol in (
        ("scale", "Field_scale", "median_ratio_dev", scale_tol),
        ("time", "Field_time", "p95_rel", time_tol),
    ):
        files = {f: v[key] for f, v in per_file.items()}
        values = [v for v in files.values() if v is not None]
        value = max(values) if values else None
        checks.append({
            "kind": "cross",
            "name": name,
            "source": "pupitre+overview",
            "stat": stat,
            "value": value,
            "tol": tol,
            "min_field": min_field,
            "files": files,
            "rows": {f: v["n"] for f, v in per_file.items()},
            "reasons": {f: v["reason"] for f, v in per_file.items() if v.get("reason")},
            "ok": None if value is None or tol is None else bool(value <= tol),
        })
    return checks


def _overview_channel_map(record: OverviewRecord) -> dict[str, set[str]]:
    """TDMS structure of the record's Overview files."""
    return _load_overview_channel_map(record)


def _load_overview_group(files: list[str], housing: str, group: str) -> pd.DataFrame:
    """One TDMS group of the Overview files joined end to end, the clock drift removed from each file.

    The drift starts again at each file, so ``timestamp`` is corrected before
    joining: start + elapsed / :data:`PIGBROTHER_CLOCK_RATIO`. ``t`` follows it.
    """
    frames = [f for file in files if not (f := load_files_data([file], housing, group, None)).empty]
    if not frames:
        return pd.DataFrame()
    for frame in frames:
        start = frame["timestamp"].iloc[0]
        frame["timestamp"] = start + (frame["timestamp"] - start) / PIGBROTHER_CLOCK_RATIO
    df = pd.concat(frames, ignore_index=True)
    df["t"] = df["t"].iloc[0] + (df["timestamp"] - df["timestamp"].iloc[0]).dt.total_seconds()
    return df


def _load_pupitre_file(file: str, housing: str, keys: list[str]) -> pd.DataFrame:
    """Selected columns of one pupitre file."""
    return load_files_data([file], housing, group="", keys=keys)


def check_overview_record(
    record: OverviewRecord,
    rules: list[dict],
    min_field: float = FIELD_MIN_T,
    scale_tol: float | None = FIELD_SCALE_TOL,
    time_tol: float | None = FIELD_TIME_TOL,
) -> tuple[list[dict], dict[str, dict]]:
    """Run the Overview rules and the field cross-check of one overview record.

    Parameters
    ----------
    record : OverviewRecord
        ``filename``, ``housing`` and ``sources`` (``overview`` and
        ``pupitre`` paths) are used.
    rules : list[dict]
        Overview rules (:func:`overview_rule_checks`).
    min_field : float, optional
        Field threshold of the cross-check [T].
    scale_tol, time_tol : float, optional
        Tolerances of the cross-check (:func:`field_cross_checks`).

    Returns
    -------
    tuple
        ``(checks, lags)``: the rule results then ``Field_scale`` and
        ``Field_time``; and pupitre file name → :func:`pupitre_lag` result,
        with the ``clock_ratio`` removed from the Overview.
    """
    sources = record.sources or FileSet()
    names = overview_names(_overview_channel_map(record))
    wanted = [*dict.fromkeys(c for rule in rules for c in rule_columns(rule["expr"])), "Field"]
    groups = dict.fromkeys(
        names[n].group for n in [*wanted, *REFERENCE_LAG_KEYS] if n in names
    )
    frames = {g: _load_overview_group(sources.overview, record.housing, g) for g in groups}

    checks = overview_rule_checks(overview_frame(frames, names, wanted), rules)
    field_df = overview_frame(frames, names, ["Field"])
    # pupitre_lag looks the reference channels up by their pigbrother names
    back = {
        af.pupitre_key: af.pigbrother_channel
        for af in discover_pupitre_pigbrother_fields()
        if af.pupitre_key in REFERENCE_LAG_KEYS
    }
    reference_df = overview_frame(frames, names, list(REFERENCE_LAG_KEYS)).rename(columns=back)

    per_file: dict[str, dict[str, Any]] = {}
    lags: dict[str, dict] = {}
    for file in sources.pupitre:
        name = Path(file).name
        pupitre_df = _load_pupitre_file(file, record.housing, _PUPITRE_KEYS)
        lag = pupitre_lag(pupitre_df, reference_df)
        lags[name] = lag
        if "error" in lag:
            per_file[name] = {"n": 0, "scale": None, "time": None, "reason": f"lag: {lag['error']}"}
        else:
            lag["clock_ratio"] = PIGBROTHER_CLOCK_RATIO
            per_file[name] = field_file_values(pupitre_df, field_df, lag["lag_s"], min_field)
    checks += field_cross_checks(per_file, scale_tol, time_tol, min_field)
    return checks, lags
