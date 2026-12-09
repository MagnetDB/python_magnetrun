"""Tests of the fast reader of Signal Stats files (``readers/tdms_blocks.py``).

The files are written with nptdms like the real ones: every second, the same few
blocks, with one value per channel.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from nptdms import ChannelObject, TdmsFile, TdmsWriter

from python_magnetrun.magnetdata import load_magnetdata
from python_magnetrun.readers import tdms_blocks

START = np.datetime64("2024-01-01T11:00:00.250000", "us")
NAME = "M9_Stats_240101-120000.tdms"
# group -> channels: one block per group and per second
GROUPS = {"Stats moy": ["U1", "U2"], "THD": ["THD_R"], "Q1": ["Q_R", "Q_S", "Q_T"]}


def _channel(group: str, name: str, value: float, dtype=np.float32, **properties) -> ChannelObject:
    waveform = {"wf_start_time": START, "wf_increment": 1.0, "wf_samples": 1, "wf_start_offset": 0.0}
    return ChannelObject(group, name, np.array([value], dtype), {**waveform, **properties})


def _blocks(second: int, groups=GROUPS, **kwargs) -> list[list[ChannelObject]]:
    """The blocks of one second."""
    return [
        [_channel(g, c, 1000 * i + 100 * j + second / 7, **kwargs) for j, c in enumerate(channels)]
        for i, (g, channels) in enumerate(groups.items())
    ]


def _write(path: Path, seconds: list[list[list[ChannelObject]]]) -> Path:
    with TdmsWriter(str(path)) as writer:
        for blocks in seconds:
            for block in blocks:
                writer.write_segment(block)
    return path


@pytest.fixture
def regular(tmp_path: Path) -> Path:
    return _write(tmp_path / NAME, [_blocks(s) for s in range(300)])


def _assert_same_as_nptdms(tdms, path: Path) -> None:
    reference = TdmsFile.read(str(path))
    assert [g.name for g in tdms.groups()] == [g.name for g in reference.groups()]
    for group, expected in zip(tdms.groups(), reference.groups(), strict=True):
        assert [c.name for c in group.channels()] == [c.name for c in expected.channels()]
        for channel, expected_channel in zip(group.channels(), expected.channels(), strict=True):
            assert dict(channel.properties) == dict(expected_channel.properties)
        df, expected_df = group.as_dataframe(), expected.as_dataframe()
        assert df.equals(expected_df)
        assert df.schema == expected_df.schema


class TestRegularFile:
    def test_same_content_as_nptdms(self, regular: Path) -> None:
        with patch.object(TdmsFile, "read", side_effect=AssertionError("whole file read with nptdms")):
            tdms = tdms_blocks.open_signal_stats(str(regular))
        _assert_same_as_nptdms(tdms, regular)

    @pytest.mark.parametrize("dtype", [np.float64, np.int32, np.uint16])
    def test_other_value_types(self, tmp_path: Path, dtype) -> None:
        path = _write(tmp_path / NAME, [_blocks(s, dtype=dtype) for s in range(50)])
        assert tdms_blocks.read_layout(str(path)) is not None
        _assert_same_as_nptdms(tdms_blocks.open_signal_stats(str(path)), path)

    def test_duration_reads_the_first_bytes_only(self, tmp_path: Path, monkeypatch) -> None:
        path = _write(tmp_path / NAME, [_blocks(s) for s in range(3000)])
        monkeypatch.setattr(tdms_blocks, "HEAD_BYTES", 20_000)
        assert path.stat().st_size > 10 * tdms_blocks.HEAD_BYTES
        with patch("nptdms.TdmsFile.read", side_effect=AssertionError("whole file read")):
            assert tdms_blocks.signal_stats_duration(str(path)) == 3000.0

    def test_load_magnetdata(self, regular: Path) -> None:
        with patch.object(TdmsFile, "read", side_effect=AssertionError("whole file read with nptdms")):
            data = load_magnetdata(str(regular))
        assert data._tdms_file is None or isinstance(data._tdms_file, tdms_blocks.SignalStatsFile)
        assert set(data.Groups) == {"Stats_moy", "THD", "Q1"}
        assert len(data.get_group_data("Stats_moy")) == 300
        assert data.getDuration() == pytest.approx(300.0)
        values = data.get_group_data("Q1")["Q_S"].to_numpy()
        np.testing.assert_allclose(values, [2100 + s / 7 for s in range(300)], rtol=1e-6)


def _cut(path: Path) -> None:
    path.write_bytes(path.read_bytes()[:-30])


def _late_channel(path: Path) -> None:
    """A channel added to a block after two minutes."""
    more = {**GROUPS, "THD": ["THD_R", "THD_S"]}
    _write(path, [_blocks(s, GROUPS if s < 120 else more) for s in range(300)])


def _missing_block(path: Path) -> None:
    seconds = [_blocks(s) for s in range(300)]
    del seconds[200][1]
    _write(path, seconds)


def _same_size_but_other_rhythm(path: Path) -> None:
    """Two blocks swapped in every second from the middle on: the size says nothing."""
    seconds = [_blocks(s) for s in range(300)]
    for blocks in seconds[150:]:
        blocks[0], blocks[2] = blocks[2], blocks[0]
    _write(path, seconds)


def _too_short(path: Path) -> None:
    _write(path, [_blocks(s) for s in range(2)])


def _scaled(path: Path) -> None:
    scale = {
        "NI_Number_Of_Scales": 1,
        "NI_Scale[0]_Scale_Type": "Linear",
        "NI_Scale[0]_Linear_Slope": 2.0,
        "NI_Scale[0]_Linear_Y_Intercept": 10.0,
        "NI_Scale[0]_Linear_Input_Source": 0xFFFFFFFF,
    }
    _write(path, [_blocks(s, **scale) for s in range(300)])


def _several_values_per_block(path: Path) -> None:
    def block(s):
        values = np.arange(5, dtype=np.float32) + s
        return [[ChannelObject("Stats moy", "U1", values, {"wf_start_time": START, "wf_increment": 0.2})]]

    _write(path, [block(s) for s in range(300)])


def _interruption(path: Path) -> None:
    """One second whose blocks carry an extra property: bigger segments, then the same rhythm again."""
    seconds = [_blocks(s) for s in range(300)]
    seconds[150] = _blocks(150, note="restart")
    _write(path, seconds)


def _value_missing_at_interruption(path: Path) -> None:
    """One channel without its value for one second: one value fewer than the others."""
    seconds = [_blocks(s) for s in range(300)]
    seconds[150][2] = seconds[150][2][:2]
    _write(path, seconds)


def _other_rhythm_after_interruption(path: Path) -> None:
    """From the middle on, two groups written in one block: 2 blocks per second instead of 3."""
    seconds = [_blocks(s) for s in range(300)]
    for blocks in seconds[150:]:
        blocks[0:2] = [blocks[0] + blocks[1]]
    _write(path, seconds)


def _many_short_pieces(path: Path) -> None:
    seconds = [_blocks(s, note="x") if s % 5 == 0 else _blocks(s) for s in range(300)]
    _write(path, seconds)


def _property_changes_in_a_piece(path: Path) -> None:
    """A property value that changes every second from the middle on, at constant size."""
    seconds = [_blocks(s) for s in range(150)] + [_blocks(s, note=f"{s:04d}") for s in range(150, 300)]
    _write(path, seconds)


def _changing_rhythm(path: Path) -> None:
    """Groups written every second or every two seconds: several values of a channel per repeat."""
    seconds = [_blocks(s, GROUPS if s % 2 == 0 else {"THD": GROUPS["THD"]}) for s in range(300)]
    _write(path, seconds)


PIECES = [
    _interruption,
    _value_missing_at_interruption,
    _other_rhythm_after_interruption,
    _same_size_but_other_rhythm,
    _many_short_pieces,
    _changing_rhythm,
]


class TestFileInPieces:
    """Regular pieces separated by interruptions: decoded piece by piece, same content as nptdms."""

    @pytest.mark.parametrize("make", PIECES)
    def test_decoded_from_the_pieces(self, tmp_path: Path, make) -> None:
        path = tmp_path / NAME
        make(path)
        with patch.object(TdmsFile, "read", side_effect=AssertionError("whole file read with nptdms")):
            tdms = tdms_blocks.open_signal_stats(str(path))
        assert isinstance(tdms, tdms_blocks.SignalStatsFile)
        _assert_same_as_nptdms(tdms, path)

    @pytest.mark.parametrize("make", PIECES + [_late_channel])
    def test_duration(self, tmp_path: Path, make) -> None:
        path = tmp_path / NAME
        make(path)
        reference = TdmsFile.read(str(path))
        first = next(g for g in reference.groups() if g.name != "Infos")
        expected = max(len(c) * c.properties["wf_increment"] for c in first.channels())
        assert tdms_blocks.signal_stats_duration(str(path)) == expected


class TestIrregularFile:
    """Whatever the reader, the content is the one of nptdms."""

    @pytest.mark.parametrize(
        "make",
        [
            _late_channel,
            _missing_block,
            _property_changes_in_a_piece,
            _too_short,
            _scaled,
            _several_values_per_block,
        ],
    )
    def test_same_content_as_nptdms(self, tmp_path: Path, make) -> None:
        path = tmp_path / NAME
        make(path)
        _assert_same_as_nptdms(tdms_blocks.open_signal_stats(str(path)), path)

    def test_cut_file(self, regular: Path) -> None:
        _cut(regular)
        tdms = tdms_blocks.open_signal_stats(str(regular))
        assert isinstance(tdms, TdmsFile)
        _assert_same_as_nptdms(tdms, regular)

    @pytest.mark.parametrize("make", [_scaled, _several_values_per_block])
    def test_read_by_nptdms(self, tmp_path: Path, make) -> None:
        path = tmp_path / NAME
        make(path)
        assert isinstance(tdms_blocks.open_signal_stats(str(path)), TdmsFile)

    @pytest.mark.parametrize("make", [_too_short, _several_values_per_block])
    def test_no_duration(self, tmp_path: Path, make) -> None:
        path = tmp_path / NAME
        make(path)
        assert tdms_blocks.signal_stats_duration(str(path)) is None


@pytest.mark.parametrize(
    "name, expected",
    [
        ("M9_Stats_240716-203939.tdms", True),
        ("/a/b/M10_Stats__210630-171550.tdms", True),
        ("M9_Overview_240716-2039.tdms", False),
        ("M9_Archive_240716-2039.tdms", False),
        ("M9_Stats_240716-203939.txt", False),
        ("2024.07.16 - 20:39:39.txt", False),
    ],
)
def test_is_signal_stats(name: str, expected: bool) -> None:
    assert tdms_blocks.is_signal_stats(name) is expected
