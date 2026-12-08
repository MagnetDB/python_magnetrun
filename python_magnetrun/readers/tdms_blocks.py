"""Fast reading of pigbrother Signal Stats files (``<housing>_Stats_<date>.tdms``).

These files grow by the same few TDMS segments every second, with one value per
channel: 162 000 segments for 3.5 h. nptdms goes through all of them, once per
channel when the channels are read one by one.

When the segments repeat exactly, the position of every value follows from the
first seconds of the file, and NumPy reads each channel in one operation. A file
that does not repeat exactly is read by nptdms, whole, with the same result.

Uses the segments that nptdms keeps internally (``TdmsFile._reader._segments``):
python_magnetrun pins its version.
"""

from __future__ import annotations

import io
import logging
import os
import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import polars as pl
    from nptdms import TdmsChannel, TdmsFile, TdmsGroup

logger = logging.getLogger(__name__)

HEAD_BYTES = 400_000
"""First bytes of a file, where the repeated segments are looked for."""

_MAX_SEGMENTS = 60  # per repeat; 5, 13 or 17 in the files of 2019-2026
_MIN_REPEATS = 3  # to see in the first bytes, after the initial segments
_LEAD_IN = struct.Struct("<4sIIQQ")  # tag, flags, version, next segment, raw data
_TAG = b"TDSm"
_UNFINISHED = 0xFFFFFFFFFFFFFFFF  # "next segment" when the writer was stopped
_BIG_ENDIAN, _DAQMX = 1 << 6, 1 << 7  # flags


@dataclass(frozen=True)
class _Value:
    """Where the values of one channel are in the file."""

    dtype: np.dtype
    first: tuple[int, ...]  # offsets before the repeats
    repeated: int  # offset in the first repeat


@dataclass(frozen=True)
class Layout:
    """Structure of a Signal Stats file whose segments repeat.

    Parameters
    ----------
    start : int
        Size of the initial segments, before the repeats [bytes].
    size : int
        Size of one repeat [bytes].
    n_repeats : int
        Number of repeats.
    segments : tuple of int
        Offset of each segment in a repeat [bytes].
    values : dict
        Position of the values by channel path.
    head : nptdms.TdmsFile
        Groups, channels and properties, read from the first segments.
    """

    start: int
    size: int
    n_repeats: int
    segments: tuple[int, ...]
    values: dict[str, _Value]
    head: TdmsFile


def is_signal_stats(filename: str) -> bool:
    """Tell whether a file name is the one of a Signal Stats file.

    Parameters
    ----------
    filename : str
        Name or path of the file.

    Returns
    -------
    bool
        ``True`` for ``<housing>_Stats_<date>.tdms``.
    """
    name, extension = os.path.splitext(os.path.basename(filename))
    return extension.lower() == ".tdms" and name.split("_")[1:2] == ["Stats"]


def _segment_sizes(head: bytes) -> list[int]:
    """Size of each segment that is complete in the first bytes of a file."""
    sizes, offset = [], 0
    while offset + _LEAD_IN.size <= len(head):
        tag, flags, _version, next_segment, _raw = _LEAD_IN.unpack_from(head, offset)
        size = _LEAD_IN.size + next_segment
        if (
            tag != _TAG
            or flags & (_BIG_ENDIAN | _DAQMX)
            or next_segment == _UNFINISHED
            or offset + size > len(head)
        ):
            break
        sizes.append(size)
        offset += size
    return sizes


def _period(sizes: list[int]) -> int | None:
    """Number of segments after which the sizes repeat, the first ones left out."""
    for n in range(1, _MAX_SEGMENTS + 1):
        if len(sizes) < (_MIN_REPEATS + 1) * n:
            return None
        if all(sizes[i] == sizes[i + n] for i in range(n, len(sizes) - n)):
            return n
    return None


def _value_positions(head: TdmsFile, period: int) -> dict[str, _Value] | None:
    """Positions of the values, ``None`` unless every channel has one plain number per repeat."""
    first: dict[str, list[int]] = {}
    repeated: dict[str, list[int]] = {}
    dtypes: dict[str, np.dtype] = {}
    for i, segment in enumerate(head._reader._segments):
        offset = segment.data_position
        for obj in segment.ordered_objects:
            if not obj.has_data:
                continue
            nptype = obj.data_type.nptype
            if nptype is None or obj.number_values != 1:
                return None
            dtype = np.dtype(nptype).newbyteorder("<")
            if dtype.kind not in "fiu" or dtypes.setdefault(obj.path, dtype) != dtype:
                return None
            (first if i < period else repeated).setdefault(obj.path, []).append(offset)
            offset += dtype.itemsize
        if offset != segment.next_segment_pos:
            return None
    if any(len(offsets) != 1 for offsets in repeated.values()) or not first.keys() <= repeated.keys():
        return None
    return {
        path: _Value(dtypes[path], tuple(first.get(path, ())), offsets[0])
        for path, offsets in repeated.items()
    }


def _has_scaling(head: TdmsFile) -> bool:
    """Tell whether nptdms would scale a channel."""
    from nptdms.scaling import get_scaling

    return any(
        get_scaling(channel.properties, group.properties, head.properties) is not None
        for group in head.groups()
        for channel in group.channels()
    )


def _layout(head: bytes, file_size: int) -> Layout | None:
    """Structure of a file from its first bytes, ``None`` when it does not repeat."""
    from nptdms import TdmsFile

    sizes = _segment_sizes(head)
    period = _period(sizes)
    if period is None:
        return None
    start, size = sum(sizes[:period]), sum(sizes[period : 2 * period])
    n_repeats, rest = divmod(file_size - start, size)
    if rest:
        return None
    tdms = TdmsFile.open(io.BytesIO(head[: start + size]))
    values = _value_positions(tdms, period)
    if not values or _has_scaling(tdms):
        return None
    offsets = np.cumsum([0, *sizes[period : 2 * period - 1]])
    return Layout(start, size, n_repeats, tuple(int(o) for o in offsets), values, tdms)


def read_layout(filename: str) -> Layout | None:
    """Structure of a Signal Stats file, from its first bytes and its size.

    Parameters
    ----------
    filename : str
        Path of the file.

    Returns
    -------
    Layout or None
        ``None`` when the segments do not repeat exactly.
    """
    with open(filename, "rb", buffering=0) as f:
        head = f.read(HEAD_BYTES)
    return _layout(head, os.path.getsize(filename))


def _same_segments_everywhere(data: bytes, layout: Layout) -> bool:
    """Check that the lead-in of every segment is the one of the first repeat."""
    for offset in layout.segments:
        lead_ins = np.ndarray(
            (layout.n_repeats,),
            f"V{_LEAD_IN.size}",
            data,
            offset=layout.start + offset,
            strides=(layout.size,),
        )
        if not (lead_ins == lead_ins[0]).all():
            return False
    return True


class _BlockGroup:
    """Group of a :class:`SignalStatsFile`, used like a :class:`nptdms.TdmsGroup`."""

    def __init__(self, group: TdmsGroup, values: dict[str, np.ndarray]) -> None:
        self._group = group
        self._values = values
        self.name = group.name
        self.properties = group.properties

    def channels(self) -> list[TdmsChannel]:
        """Channels of the group, for their names and properties only."""
        return self._group.channels()

    def as_dataframe(self, **_options: Any) -> pl.DataFrame:
        """Values of the group, one column per channel."""
        import polars as pl

        return pl.DataFrame(
            {c.name: self._values.get(c.path, np.empty(0)) for c in self._group.channels()}
        )


class SignalStatsFile:
    """Signal Stats file decoded from its repeated segments.

    Has what the loader uses of :class:`nptdms.TdmsFile`.

    Parameters
    ----------
    layout : Layout
        Structure of the file.
    values : dict
        Values by channel path.
    """

    def __init__(self, layout: Layout, values: dict[str, np.ndarray]) -> None:
        self.properties = layout.head.properties
        self._groups = [_BlockGroup(group, values) for group in layout.head.groups()]

    def groups(self) -> list[_BlockGroup]:
        """Groups of the file."""
        return self._groups

    def close(self) -> None:
        """Do nothing: the file is already closed."""


def _decode(filename: str) -> SignalStatsFile | None:
    """Decode a file from its repeated segments, ``None`` when they do not repeat exactly."""
    with open(filename, "rb") as f:
        data = f.read()
    layout = _layout(data[:HEAD_BYTES], len(data))
    if layout is None or not _same_segments_everywhere(data, layout):
        return None
    values = {}
    for path, value in layout.values.items():
        repeated = np.ndarray(
            (layout.n_repeats,), value.dtype, data, offset=value.repeated, strides=(layout.size,)
        )
        first = [np.frombuffer(data, value.dtype, 1, offset) for offset in value.first]
        values[path] = np.concatenate([*first, repeated])
    # a channel that starts or stops apart from its group: nptdms pads it
    for group in layout.head.groups():
        if len({len(values[c.path]) for c in group.channels() if c.path in values}) > 1:
            return None
    return SignalStatsFile(layout, values)


def open_signal_stats(filename: str) -> SignalStatsFile | TdmsFile:
    """Read a Signal Stats file, the fast way when its segments repeat exactly.

    Parameters
    ----------
    filename : str
        Path of the file.

    Returns
    -------
    SignalStatsFile or nptdms.TdmsFile
        The file, all its data in memory.
    """
    from nptdms import TdmsFile

    tdms = _decode(filename)
    if tdms is None:
        logger.info(f"{filename}: segments do not repeat exactly, read with nptdms")
        return TdmsFile.read(filename)
    return tdms


def signal_stats_duration(filename: str) -> float | None:
    """Duration of a Signal Stats file, from its first bytes and its size.

    Parameters
    ----------
    filename : str
        Path of the file.

    Returns
    -------
    float or None
        Longest channel of the first group [s]; ``None`` when the segments do not
        repeat exactly or no channel has a time step.
    """
    layout = read_layout(filename)
    if layout is None:
        return None
    for group in layout.head.groups():
        durations = [
            (len(value.first) + layout.n_repeats) * float(channel.properties["wf_increment"])
            for channel in group.channels()
            if "wf_increment" in channel.properties
            and (value := layout.values.get(channel.path)) is not None
        ]
        if group.name != "Infos" and durations:
            return max(durations)
    return None
