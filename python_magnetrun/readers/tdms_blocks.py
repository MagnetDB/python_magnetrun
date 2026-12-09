"""Fast reading of pigbrother Signal Stats files (``<housing>_Stats_<date>.tdms``).

These files grow by the same few TDMS segments every second, with one value per
channel: 162 000 segments for 3.5 h. nptdms goes through all of them, once per
channel when the channels are read one by one.

When the segments repeat exactly, the position of every value follows from the
first seconds of the file, and NumPy reads each channel in one operation. A file
whose rhythm is interrupted now and then (a restart, a changed property) is read
piece by piece: nptdms reads a condensed copy holding the first repeat of every
piece and the interruptions, NumPy the other repeats. Any other file is read by
nptdms, whole, with the same result.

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
_MIN_PIECE_REPEATS = 4  # shorter runs are read by nptdms with the interruptions
_LEAD_IN = struct.Struct("<4sIIQQ")  # tag, flags, version, next segment, raw data
_TAG = b"TDSm"
_UNFINISHED = 0xFFFFFFFFFFFFFFFF  # "next segment" when the writer was stopped
_INTERLEAVED, _BIG_ENDIAN, _DAQMX = 1 << 5, 1 << 6, 1 << 7  # flags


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
        """Values of the group, one column per channel; shorter channels end with nulls, as with nptdms."""
        import polars as pl

        series = [
            pl.Series(c.name, self._values.get(c.path, np.empty(0, np.float64)))
            for c in self._group.channels()
        ]
        if not series:
            return pl.DataFrame({})
        length = max(len(s) for s in series)
        return pl.DataFrame(
            [
                s if len(s) == length else pl.concat([s, pl.Series(s.name, [None] * (length - len(s)), s.dtype)])
                for s in series
            ]
        )


class SignalStatsFile:
    """Signal Stats file decoded from its repeated segments.

    Has what the loader uses of :class:`nptdms.TdmsFile`.

    Parameters
    ----------
    head : nptdms.TdmsFile
        Groups, channels and properties.
    values : dict
        Values by channel path.
    """

    def __init__(self, head: TdmsFile, values: dict[str, np.ndarray]) -> None:
        self.properties = head.properties
        self.values = values
        self._groups = [_BlockGroup(group, values) for group in head.groups()]

    def groups(self) -> list[_BlockGroup]:
        """Groups of the file."""
        return self._groups

    def close(self) -> None:
        """Do nothing: the file is already closed."""


def _decode(data: bytes) -> SignalStatsFile | None:
    """Decode a file from its repeated segments, ``None`` when they do not repeat exactly."""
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
    return SignalStatsFile(layout.head, values)


# ---------------------------------------------------------------------------
# Files in regular pieces
# ---------------------------------------------------------------------------


def _all_segments(data: bytes) -> tuple[np.ndarray, np.ndarray] | None:
    """Offset and size of every segment; ``None`` unless the file ends on a complete segment."""
    offsets, sizes, offset = [], [], 0
    while offset < len(data):
        if offset + _LEAD_IN.size > len(data):
            return None
        tag, flags, _version, next_segment, _raw = _LEAD_IN.unpack_from(data, offset)
        size = _LEAD_IN.size + next_segment
        if (
            tag != _TAG
            or flags & (_BIG_ENDIAN | _DAQMX)
            or next_segment == _UNFINISHED
            or offset + size > len(data)
        ):
            return None
        offsets.append(offset)
        sizes.append(size)
        offset += size
    return np.array(offsets, np.int64), np.array(sizes, np.int64)


def _find_pieces(sizes: np.ndarray) -> list[tuple[int, int, int]]:
    """``(first segment, segments per repeat, repeats)`` of each regular piece, in file order."""
    n = len(sizes)
    # for each period, the segments whose size differs from the one a period before
    breaks = {
        p: np.flatnonzero(sizes[p:] != sizes[:-p]) + p for p in range(1, min(_MAX_SEGMENTS, n // 2) + 1)
    }
    pieces, i = [], 0
    while i < n:
        best = None
        for p, ends in breaks.items():
            k = int(np.searchsorted(ends, i + p))
            repeats = ((int(ends[k]) if k < len(ends) else n) - i) // p
            if repeats >= _MIN_PIECE_REPEATS and (best is None or p * repeats > best[0] * best[1]):
                best = (p, repeats)
        if best is None:
            i += 1
        else:
            pieces.append((i, *best))
            i += best[0] * best[1]
    return pieces


def _same_structure(data: bytes, offsets: np.ndarray, first: int, period: int, repeats: int) -> bool:
    """Check that every repeat of a piece has the lead-in and metadata of its first repeat."""
    cycle = int(offsets[first + period] - offsets[first])
    for k in range(first, first + period):
        start = int(offsets[k])
        raw = _LEAD_IN.unpack_from(data, start)[4]
        heads = np.ndarray((repeats,), f"V{_LEAD_IN.size + raw}", data, offset=start, strides=(cycle,))
        if not (heads == heads[0]).all():
            return False
    return True


def _segment_values(segment, flags: int, base: int) -> list[tuple[str, np.dtype, int, int]] | None:
    """``(path, dtype, offset in the segment, count)`` of the values of a segment, ``None`` if not plain numbers."""
    out, offset = [], segment.data_position
    objects = [o for o in segment.ordered_objects if o.has_data]
    if flags & _INTERLEAVED and any(o.number_values != 1 for o in objects):
        return None
    for obj in objects:
        nptype = obj.data_type.nptype
        if nptype is None:
            return None
        dtype = np.dtype(nptype).newbyteorder("<")
        if dtype.kind not in "fiu":
            return None
        out.append((obj.path, dtype, offset - base, int(obj.number_values)))
        offset += dtype.itemsize * obj.number_values
    return out if offset == segment.next_segment_pos else None


def _decode_pieces(data: bytes) -> SignalStatsFile | None:
    """Decode a file made of regular pieces, ``None`` when it cannot be done safely."""
    from nptdms import TdmsFile

    found = _all_segments(data)
    if found is None:
        return None
    offsets, sizes = found
    pieces = _find_pieces(sizes)
    if not pieces:
        return None
    for first, period, repeats in pieces:
        if not _same_structure(data, offsets, first, period, repeats):
            return None
    # condensed copy: every segment but the repeats after the first one of each piece
    skipped = np.zeros(len(sizes), bool)
    piece_ends = {}  # last segment of a first repeat -> piece
    for first, period, repeats in pieces:
        skipped[first + period : first + period * repeats] = True
        piece_ends[first + period - 1] = (first, period, repeats)
    kept = np.flatnonzero(~skipped)
    condensed = b"".join(data[offsets[k] : offsets[k] + sizes[k]] for k in kept)
    head = TdmsFile.open(io.BytesIO(condensed))
    segments = head._reader._segments
    if len(segments) != len(kept) or _has_scaling(head):
        return None

    chunks: dict[str, list[np.ndarray]] = {}
    dtypes: dict[str, np.dtype] = {}
    position = 0  # of the segment in the condensed copy
    layouts: dict[int, list] = {}  # file segment -> its values
    for segment, k in zip(segments, kept, strict=True):
        flags = _LEAD_IN.unpack_from(condensed, position)[1]
        values = _segment_values(segment, flags, position)
        if values is None:
            return None
        layouts[int(k)] = values
        for path, dtype, offset, count in values:
            if dtypes.setdefault(path, dtype) != dtype:
                return None
            chunks.setdefault(path, []).append(
                np.frombuffer(condensed, dtype, count, position + offset)
            )
        position += int(sizes[k])
        if int(k) in piece_ends:
            first, period, repeats = piece_ends[int(k)]
            cycle = int(offsets[first + period] - offsets[first])
            # a channel can be written several times per repeat: its values of
            # each repeat follow the order of the segments
            columns: dict[str, list[np.ndarray]] = {}
            for s in range(first, first + period):
                for path, dtype, offset, count in layouts[s]:
                    if count != 1:
                        return None
                    columns.setdefault(path, []).append(
                        np.ndarray(
                            (repeats - 1,),
                            dtype,
                            data,
                            offset=int(offsets[s]) + cycle + offset,
                            strides=(cycle,),
                        )
                    )
            for path, cols in columns.items():
                chunks[path].append(np.stack(cols, axis=1).reshape(-1))
    return SignalStatsFile(head, {path: np.concatenate(c) for path, c in chunks.items()})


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

    with open(filename, "rb") as f:
        data = f.read()
    tdms = _decode(data)
    if tdms is None:
        tdms = _decode_pieces(data)
        if tdms is None:
            logger.info(f"{filename}: not made of repeated segments, read with nptdms")
            return TdmsFile.read(filename)
    return tdms


def _first_group_duration(groups, lengths) -> float | None:
    """Longest channel of the first group with a time step [s], as nptdms properties give it."""
    for group in groups:
        durations = [
            lengths(channel) * float(channel.properties["wf_increment"])
            for channel in group.channels()
            if "wf_increment" in channel.properties and lengths(channel) is not None
        ]
        if group.name != "Infos" and durations:
            return max(durations)
    return None


def signal_stats_duration(filename: str) -> float | None:
    """Duration of a Signal Stats file.

    From the first bytes and the size when the segments repeat exactly; from
    the structure of the whole file when it is made of regular pieces.

    Parameters
    ----------
    filename : str
        Path of the file.

    Returns
    -------
    float or None
        Longest channel of the first group [s]; ``None`` when the file is not
        made of repeated segments or no channel has a time step.
    """
    layout = read_layout(filename)
    if layout is not None:
        def repeated(channel):
            value = layout.values.get(channel.path)
            return None if value is None else len(value.first) + layout.n_repeats

        return _first_group_duration(layout.head.groups(), repeated)
    with open(filename, "rb") as f:
        tdms = _decode_pieces(f.read())
    if tdms is None:
        return None
    return _first_group_duration(
        tdms.groups(), lambda channel: len(tdms.values[channel.path]) if channel.path in tdms.values else None
    )
