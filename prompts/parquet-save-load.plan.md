# Plan: fast loading of pigbrother files, then Parquet copies (ROADMAP D2)

**Status (2026-12-09): stage 1 done, with the units addition and the files in
pieces (stage 1b), see the [results](#results-of-stage-1-2026-12-08). Stage 2 is
decided once stage 1 is in use.**

This replaces the general save/load design of April 2026, never started. It is
kept in git: `git show 5b5d9e4:prompts/parquet-save-load.plan.md`. What still
holds is listed under [Kept from the first design](#kept-from-the-first-design).

Related: [curated-parquet-s3.plan.md](curated-parquet-s3.plan.md) (D3, rustfs);
in `magnetdb-duckdb-demo`, the faster-build plan (stage 1 replaces its part on the
end of `SignalStats` files).

## Goal

1. **Stage 1:** a Signal Stats file opens in about a second, from the raw file.
2. **Stage 2:** Parquet copies of the decoded data, used by the dashboard when
   they exist and are up to date, with the raw file as fallback. Signal Stats
   first.

## Findings (2026-12-08, calcul24)

### Why Signal Stats files are slow

They grow by one small set of blocks per second (5, 13 or 17 blocks; 162 000
blocks for 3.5 h). The loader asks `nptdms` for each channel separately, so the
blocks are gone through once per channel: 173 times in this file.

`M9_Stats_240716-203939.tdms`, 96 MB, file already in the local cache:

| Method | Time |
|---|---|
| `load_mrun` today | 30 s |
| `nptdms`, whole file at once | 7.5 s |
| **Decoding from the repeated blocks (prototype)** | **0.3 s** |

- The blocks repeat exactly, so the position of every value follows from the first
  seconds of the file. NumPy then reads each channel in one operation.
- **Values:** identical to `nptdms` on the 15 files tested (M5, M8, M9, M10,
  2021–2026, 40 to 320 channels).
- **Properties** (start time, step, units): the first two seconds give the same
  ones as the whole file, on 9 files.
- **Regular files:** 2 562 of the 2 663 `SignalStats` files, 94 % of the recorded
  hours. The other 101 are recognised as irregular (2026-12-07).

The first time, the file also comes over the network: 0.5 s for 40 MB, about 1 s
for 90 MB.

### Other types

| File | `nptdms`, whole file | `load_mrun` today |
|---|---|---|
| Archive, 152 MB | 1.9 s | 8.6 s |
| Overview, 3 MB | 0.02 s | 0.8 s |

Most of the time is in our loader here too: to profile after stage 1.

### Parquet

| File | Raw | Parquet | One sensor group read from a disk |
|---|---|---|---|
| Signal Stats, 3.5 h | 96 MB | 11 MB | 10–20 ms |
| Overview, 1.5 h | 3.0 MB | 2.6–3.2 MB | 6 ms |
| Archive, 1.5 h | 152 MB | 156 MB | not measured |

- All groups of the Signal Stats and Overview files tested have the same times:
  one Parquet file per recording is possible, and smaller than one per group. The
  Archive file has two sampling rates.
- Estimated total: Signal Stats 40 GB, Overview 25 GB, Archive **1.5 TB**. The disk
  of calcul18 had 769 GB free on 2026-10-30.

### What Parquet would bring (updated 2026-12-09, after stage 1b)

Stage 1 removed the main reason for Parquet: Signal Stats files open in 0.2–2 s
from the raw files. Stage 2 is kept for later; what it would still bring:

| Gain | Today, raw files | With Parquet copies |
|---|---|---|
| Records mount down or slow (rclone, VPN) | files cannot be opened | they open; also on a machine without the mount |
| Opening a Signal Stats file | 0.2–2 s, plus the network on first access | under 0.1 s |
| Opening an Archive file | about 8 s for 152 MB (2 s of reading) | well under a second, if copied |
| Space for Signal Stats | 312 GB on the records server | about 40 GB (8 times smaller) |
| Reading outside `python_magnetrun` (students, scripts, other tools) | needs our TDMS reader and definitions | pandas, polars, pyarrow, any Parquet reader |
| Queries over many files | each file loaded in Python | DuckDB `read_parquet` over a whole folder, in SQL, next to the database |
| Data after ETL, units checked (later) | ETL applied at each load | can be shared as is, with the ETL settings recorded |

No gain for Overview and pupitre files (about 0.1 s already), nor for the 9 tiny
Signal Stats files left to nptdms.

What it costs: a converter, a nightly job for new files, 40 GB on calcul18 for
Signal Stats (25 GB for Overview, 1.5 TB for all Archive files, so a selection
only), checks that a copy is up to date, and its upkeep.

**When to come back to it:** the records mount fails again or must be avoided;
students or scripts need the data without `python_magnetrun`; analyses over many
records in DuckDB; Archive files must open faster.

## Stage 1: fast reading of Signal Stats files

### Decisions

| Topic | Decision |
|---|---|
| Regular files | Decoded from the repeated blocks; same `TdmsMagnetData` object as today, data already loaded |
| When is a file regular | The block sizes repeat over the first 400 kB, the file size is an exact number of repeats, every expected block starts with the TDMS tag, each channel has one value per repeat and no scaling |
| Irregular files | Read whole with `nptdms` (7.5 s instead of 30 s for the file above) |
| End time (`extract_data`) | From the first 400 kB and the file size; the whole file only when irregular |
| Other types | Unchanged |

### Files affected (python_magnetrun)

| File | Action |
|---|---|
| `python_magnetrun/readers/tdms_blocks.py` | create: structure of the blocks, data, duration |
| `python_magnetrun/magnetdata.py` | edit: `_fromtdms` uses it for `SignalStats` files |
| `python_magnetrun/utils/files.py` | edit: end time of `SignalStats` files |
| `tests/readers/test_tdms_blocks.py` | create |
| `tests/test_file_end_times.py` | edit |
| this plan | edit: results |

In `magnetdb-duckdb-demo`: the submodule and `ROADMAP.md`. No dashboard change.

### Steps

1. Tests first, on small files written with `nptdms`: regular; cut off in the
   middle of a repeat; a block that changes size; a channel that starts late; too
   short to show a repeat; scaled channel → verify: they fail.
2. `tdms_blocks.py` → verify: tests pass; each irregular case is refused, never
   decoded.
3. `_fromtdms` and `extract_data` → verify: the python_magnetrun tests give the
   same results as before (known failures: missing Git LFS data).
4. Real files → verify:
   - 60 files over all housings and years: groups, keys, units, start, duration
     and every value equal to the current loader;
   - all 2 663 files: end time equal to the stored one, or recognised as
     irregular.
5. Dashboard, Signal Stats viewer → verify: same curves and CSV as today on three
   files; opening times noted.
6. Results here, ROADMAP.

One commit in python_magnetrun (branch `overview-record-checks`), one in
`magnetdb-duckdb-demo`. No push.

**Stop: the user tries the viewer and decides on stage 2.**

### Results of stage 1 (2026-12-08)

- **Tests:** 25 added, 1 548 pass; the known failures are the same (Git LFS data).
- **Same content:** 102 files of all housings, 2019–2026, loaded with the old and the
  new code: groups, keys, units, times, properties and 85 million values identical.
  92 were decoded from their blocks, 10 were irregular and read by `nptdms`.
- **End times:** 2 562 of the 2 663 files computed, all equal to the stored ones; 101
  irregular; 1 044 s from calcul24, 8 files at a time.
- **Loading** (`load_mrun`, 96 MB file): 1.7 s instead of 30 s, of which 0.4 s to read.
- **Viewer:** same menus, curves and CSV on three files, but still slow to open:

  | File | Before | Now | With a shared units table (measured, not done) |
  |---|---|---|---|
  | `M9_Stats_240716-203939` (3.5 h) | 41 s | 15 s | **0.6 s** |
  | `M10_Stats_220719-133224` (2 h) | 22 s | 10 s | **0.2 s** |
  | `M8_Stats_251020-144855` (4.2 h, irregular) | 121 s | 44 s | 19 s |

**Units addition** (approved 2026-12-08, done 2026-12-09):

- `PigBrotherUnits` and `getUnitKey` use the shared pint registry of
  `magnetdata_base._make_ureg()`: they built a new one at each call (about 0.1 s),
  once per group at loading and once per sensor in the viewer menus.
- `pigbrother-defs.json` (511 → 653 entries): the channels of the Signal Stats files
  of 2021-08-31 to 2021-11-08 (old groups `Moy`… `High_f`, names with prefixes, 130
  files): their field was shown in gauss instead of mT; `ChampSupra` (mT, assumed
  like `Champ_magn`, user 2026-12-08) and `CourantSupra` (A) of 32 M10 files of
  2021-2022; the probe names `Interne12` and `interne2` (V). The THD is a ratio, not
  a percentage: 0.056 in the files is 5.6 % (checked against the harmonics).
- Dashboard: the THD is shown in % (`GROUP_UNIT_OVERRIDES`), so 5.6 % instead of
  0.056 %, in the graph and the CSV.

Checked on 123 files (102 Signal Stats, 16 Overview, 5 Archive; 2 Archive files of
2020 and 2022 cannot be read, before as after): 568 of 20 366 channels change unit or
display, all of them listed above. Median per Signal Stats file: units resolved in
under 0.1 s instead of 16.7 s. 19 tests added.

| Opening in the viewer | Before stage 1 | After stage 1 | Now |
|---|---|---|---|
| `M9_Stats_240716-203939` (3.5 h) | 41 s | 15 s | **0.6 s** |
| `M10_Stats_220719-133224` (2 h) | 22 s | 10 s | **0.2 s** |
| `M8_Stats_251020-144855` (4.2 h, irregular) | 121 s | 44 s | 19 s |

**Stage 1b: files in regular pieces** (approved 2026-12-09, done the same day).
Of 15 known irregular files, the long recent ones (90–350 MB, 2025–2026) were 2 to
6 regular pieces separated by 3 or 54 other segments; the others had many
interruptions or were tiny. Every segment restates its channels, so:

- the whole file is walked lead-in by lead-in and cut into regular pieces;
- nptdms reads a condensed copy: every segment but the repeats after the first one
  of each piece, so that it has the same context as in the file;
- NumPy reads the other repeats, which must have the lead-in and metadata of the
  first repeat of their piece, byte for byte; a channel written several times per
  repeat keeps the order of the segments;
- channels shorter than the others in their group end with nulls, as with nptdms.

Results:

- **Tests:** 13 more, 1 580 pass, the same known failures.
- **Same content:** 107 files (the 102 of stage 1 and the irregular ones): every
  value (113.6 million), unit and property identical to stage 1. 104 decoded from
  their segments, 3 tiny files read by nptdms.
- **End times:** 2 654 of the 2 663 files computed, all equal to the stored ones;
  9 left, all very small (2026-12-09, 1 109 s).
- **Viewer:** `M8_Stats_251020-144855` (4.2 h) opens in 2.1 s instead of 19 s, with
  the same curves and CSV.

Left: Archive files (7.7 s for 152 MB, of which 1.9 s for nptdms).

## Stage 2: Parquet copies, Signal Stats first

To be detailed and approved after stage 1. Proposed decisions:

| Topic | Proposal |
|---|---|
| Role | A cache: can always be rebuilt from the raw files |
| Content | **Decoded data, before any ETL**: the values and properties of the TDMS file. Times, units and ETL are computed when loading, so a changed rule never makes a copy obsolete |
| Files | One per recording, same folders as the records: `pbsurv/M9/Fichiers_stats/M9_Stats_240716-203939.parquet`. Columns named `Group/Channel`; zstd |
| Validity | In the file: format version, size and modification time of the source. Another size or time: the raw file is used. Source unreachable: the copy is used, with a note in the log |
| Where | calcul18, `/home` disk, next to the DuckDB files; folder given by the configuration, mounted read-only in the container. No folder set: raw files only, as today |
| Writing | Temporary name, then rename |
| Converter | A command that handles new or outdated files only, several at a time. First run on calcul22, then copied to calcul18; then every night |
| Loading | In `load_mrun`, so that the dashboard pages and the scripts need no change |

The first conversion reads 312 GB: about 1 h at the 80 MB/s seen from calcul24, if
the records server allows it, and more for the irregular files.

## Later, each with its own plan

- **Archive and Overview loading:** profile the loader first, as for stage 1.
- **Overview copies** (25 GB); **Archive copies** for a selection only (recent or
  often opened files): all of them do not fit on calcul18.
- **Data after ETL** (pupitre first), to share with students or for analysis, once
  the wirings and rules are stable. These files must also record the ETL settings
  they were made with.
- **rustfs** (D3), when others than the dashboard read the files.

## Kept from the first design

- Units as text in pint's long form (`"meter ** 3 / second"`) when units are
  stored (D1).
- `pyarrow` to write, for its control of the metadata (D8); zstd compression (Q3).
- No S3 client in python_magnetrun (D7).

Dropped for now: `category` in the field definitions, `properties` (plateaux,
signature) and `saveParquet` / `loadParquet` on every data class. They belong to
the data after ETL.

## Assumptions and open questions

1. A file whose rhythm changes after the first 400 kB, and whose size is still an
   exact number of repeats, would be decoded wrongly if the tags were also in
   place by chance. Step 4 looks for such files.
2. Memory: the whole file is read at once (746 MB for the largest).
3. **For stage 2:** who will read the copies, the dashboard only or also students
   and scripts? It decides between the disk of calcul18 and rustfs.
