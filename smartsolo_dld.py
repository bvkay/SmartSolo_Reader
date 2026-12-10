"""Reader for SmartSolo IGU-16 / IGU-16HR raw ``seisNNNc.DLD`` files.

The DLD container is the native on-node recording format of DTCC SmartSolo
IGU-16 series nodes (file system banner "DigiSolo IGU-16 File System"). It is
not publicly documented. The layout implemented here was worked out from
IGU-16HR 3C recordings and checked sample-for-sample against miniSEED of the
same recordings produced through the vendor software.

File layout (all little-endian)::

    [ 512-byte file header ]
    [ block 0 ][ block 1 ] ... [ block N-1 ]      each block is 3072 bytes

    block = 1000 samples x 3 bytes (signed 24-bit)   3000 bytes
          + 72-byte trailer carrying the GPS time of the block's first sample

One file holds one component (X, Y or Z) for up to 172 800 blocks (8 days at
250 Hz); a node directory holds ``seis000X/Y/Z.DLD``, ``seis001X/Y/Z.DLD``, ...

Typical use::

    from smartsolo_dld import read_node

    node = read_node(r"D:\\survey\\raw\\453014109\\20220223225512",
                     start="2022-02-15T12:00:00", end="2022-02-15T12:10:00")
    z = node["Z"][0]            # first contiguous segment of component Z
    print(z.start_time, z.sample_rate, z.data[:10])

Command line::

    python smartsolo_dld.py info  <node_dir or .DLD file>
    python smartsolo_dld.py mseed <node_dir> <out.mseed> [--start T --end T]
        [--correct] [--x-azimuth DEG] [--remove-gain]

Raw data are X (node north), Y (node east), Z, inverted relative to FDSN
convention and with the preamp gain still in the counts. ``correct_node`` /
``--correct`` turns them into conventional N, E, Z; pass the magnetic
declination as the X azimuth when the survey was laid out to magnetic north.

Only numpy is required. ObsPy is needed for ``to_obspy_stream`` and the
``mseed`` command.
"""

from __future__ import annotations

import argparse
import dataclasses
import re
import sys
from pathlib import Path
from typing import Iterable

import numpy as np

MAGIC = b"DTCCSZ-TEC-FTS-0"
HEADER_SIZE = 512
BLOCK_SIZE = 3072
TRAILER_SIZE = 72
BYTES_PER_SAMPLE = 3
SAMPLES_PER_BLOCK = (BLOCK_SIZE - TRAILER_SIZE) // BYTES_PER_SAMPLE  # 1000
GPS_EPOCH = np.datetime64("1980-01-06T00:00:00", "ms")
MS_PER_WEEK = 7 * 86400 * 1000
DEFAULT_LEAP_SECONDS = 18  # GPS - UTC, valid from 2017-01-01 onwards.

# Full-scale conversion of the 24-bit ADC at 0 dB gain, counts per volt.
# 2**24 counts over a 5 V peak-to-peak range. Nominal, not a calibration.
COUNTS_PER_VOLT_0DB = 2**24 / 5.0

TRAILER_DTYPE = np.dtype(
    [
        ("reserved", "<u4"),
        ("gps_ms_of_week", "<u4"),
        ("gps_week", "<u4"),
        ("utc_time_ascii", "S11"),  # hhmmss.ss, from the GPS receiver, +/-1 s
        ("utc_date_ascii", "S9"),  # yyyymmdd
        ("latitude", "<f8"),
        ("clock_field_a", "<i4"),  # meaning unverified: looks like phase error
        ("clock_field_b", "<i4"),  # meaning unverified: counter since GPS sync
        ("longitude", "<f8"),
        ("gps_ms_of_week_ascii", "S16"),
    ]
)
assert TRAILER_DTYPE.itemsize == TRAILER_SIZE

_FILE_RE = re.compile(r"seis(\d{3})([XYZ])\.DLD$", re.IGNORECASE)


class DldFormatError(ValueError):
    """Raised when a file does not match the DLD layout this module knows."""


@dataclasses.dataclass(frozen=True)
class DldHeader:
    """Decoded 512-byte DLD file header.

    Attributes:
        path: File the header was read from.
        serial_number: Node serial number, e.g. ``"453014109"``.
        product_code: Manufacturer product string, e.g. ``"80004000001"``.
        project_name: Project name set in the deployment script.
        script_name: Deployment script name.
        bootloader_version: Bootloader version string.
        firmware_version: Firmware version string.
        segment_flag: uint32 at 0x10. Observed 2 on every file except the
            last of a deployment, where it is 1. Meaning unverified.
        leap_seconds: GPS minus UTC in seconds as stored by the node.
        start_time: UTC time of the first sample in the file.
        last_block_time: UTC time of the first sample of the last block.
        latitude: Latitude in decimal degrees (GPS fix at file close).
        longitude: Longitude in decimal degrees.
        altitude: Altitude in metres.
        n_blocks: Number of whole blocks, from the file size.
        unknown: Header words whose meaning is not established, keyed by
            hexadecimal offset. Kept so nothing is silently discarded.
    """

    path: Path
    serial_number: str
    product_code: str
    project_name: str
    script_name: str
    bootloader_version: str
    firmware_version: str
    segment_flag: int
    leap_seconds: int
    start_time: np.datetime64
    last_block_time: np.datetime64
    latitude: float
    longitude: float
    altitude: float
    n_blocks: int
    unknown: dict

    @property
    def n_samples(self) -> int:
        """Total samples in the file."""
        return self.n_blocks * SAMPLES_PER_BLOCK


@dataclasses.dataclass
class DldTrace:
    """One contiguous run of samples from one component.

    Attributes:
        serial_number: Node serial number.
        component: ``"X"`` (instrument north), ``"Y"`` (instrument east) or
            ``"Z"``. Unrotated, and inverted relative to FDSN convention.
        start_time: UTC time of ``data[0]`` (numpy datetime64).
        sample_interval_ms: Sample interval in milliseconds.
        data: Raw ADC counts as int32, exactly as recorded (gain included,
            instrument polarity).
    """

    serial_number: str
    component: str
    start_time: np.datetime64
    sample_interval_ms: float
    data: np.ndarray

    @property
    def sample_rate(self) -> float:
        """Sample rate in hertz."""
        return 1000.0 / self.sample_interval_ms

    @property
    def end_time(self) -> np.datetime64:
        """UTC time of the last sample."""
        return self.time_of(len(self.data) - 1)

    def time_of(self, index: int) -> np.datetime64:
        """Returns the UTC time of sample ``index``."""
        offset_us = int(round(index * self.sample_interval_ms * 1000))
        return self.start_time.astype("datetime64[us]") + np.timedelta64(
            offset_us, "us"
        )


def _cstr(raw: bytes) -> str:
    """Decodes a NUL-padded ASCII field."""
    return raw.split(b"\x00", 1)[0].decode("ascii", errors="replace")


def gps_to_utc(week, ms_of_week, leap_seconds: int = DEFAULT_LEAP_SECONDS):
    """Converts GPS week and millisecond-of-week to UTC.

    Args:
        week: GPS week number (scalar or array).
        ms_of_week: Milliseconds into the GPS week (scalar or array).
        leap_seconds: GPS minus UTC in seconds.

    Returns:
        numpy datetime64[ms] scalar or array in UTC.
    """
    total_ms = (
        np.asarray(week, dtype=np.int64) * MS_PER_WEEK
        + np.asarray(ms_of_week, dtype=np.int64)
        - leap_seconds * 1000
    )
    return GPS_EPOCH + total_ms.astype("timedelta64[ms]")


def read_header(path) -> DldHeader:
    """Reads and decodes the 512-byte header of a DLD file.

    Args:
        path: Path to a ``seisNNNc.DLD`` file.

    Returns:
        The decoded header.

    Raises:
        DldFormatError: If the magic string is wrong or the file size is not
            a header plus a whole number of blocks.
    """
    path = Path(path)
    size = path.stat().st_size
    with open(path, "rb") as fh:
        h = fh.read(HEADER_SIZE)
    if h[:16] != MAGIC:
        raise DldFormatError(f"{path}: bad magic {h[:16]!r}, expected {MAGIC!r}")
    n_blocks, remainder = divmod(size - HEADER_SIZE, BLOCK_SIZE)
    if remainder:
        raise DldFormatError(
            f"{path}: size {size} is not {HEADER_SIZE} + n x {BLOCK_SIZE} "
            f"({remainder} trailing bytes)"
        )
    u32 = lambda off: int(np.frombuffer(h, "<u4", 1, off)[0])  # noqa: E731
    i32 = lambda off: int(np.frombuffer(h, "<i4", 1, off)[0])  # noqa: E731
    leap = i32(0x104)
    lon, lat = np.frombuffer(h, "<f8", 2, 0x190)
    return DldHeader(
        path=path,
        serial_number=_cstr(h[0x20:0x30]),
        product_code=_cstr(h[0x30:0x40]),
        project_name=_cstr(h[0x40:0x60]),
        script_name=_cstr(h[0x140:0x190]),
        bootloader_version=_cstr(h[0x70:0x80]),
        firmware_version=_cstr(h[0x80:0x90]),
        segment_flag=u32(0x10),
        leap_seconds=leap,
        start_time=gps_to_utc(u32(0xD4), u32(0xD0), leap)[()],
        last_block_time=gps_to_utc(u32(0xDC), u32(0xD8), leap)[()],
        latitude=float(lat),
        longitude=float(lon),
        altitude=float(np.frombuffer(h, "<f4", 1, 0x11C)[0]),
        n_blocks=n_blocks,
        unknown={
            "0x060": i32(0x60),
            "0x064": i32(0x64),
            "0x108": i32(0x108),  # observed = 4 * n_blocks - 48
            "0x10c": i32(0x10C),
            "0x110": i32(0x110),
            "0x120": i32(0x120),
            "0x124": i32(0x124),
            "0x128": i32(0x128),
            "0x138": i32(0x138),
            "0x13c": i32(0x13C),
            "ascii_start": _cstr(h[0xA0:0xB0]) + "T" + _cstr(h[0x90:0xA0]),
            "ascii_end": _cstr(h[0xC0:0xD0]) + "T" + _cstr(h[0xB0:0xC0]),
        },
    )


def _block_view(path, n_blocks: int) -> np.ndarray:
    """Memory-maps the block region of a file as an (n_blocks, 3072) array."""
    return np.memmap(
        path, dtype=np.uint8, mode="r", offset=HEADER_SIZE,
        shape=(n_blocks, BLOCK_SIZE),
    )


def read_trailers(path, header: DldHeader | None = None) -> np.ndarray:
    """Reads the 72-byte trailer of every block in a file.

    Args:
        path: Path to a DLD file.
        header: Already-decoded header, to avoid reading it twice.

    Returns:
        Structured array of dtype ``TRAILER_DTYPE``, one row per block.
    """
    header = header or read_header(path)
    blocks = _block_view(path, header.n_blocks)
    raw = np.ascontiguousarray(blocks[:, BLOCK_SIZE - TRAILER_SIZE:])
    return raw.view(TRAILER_DTYPE).ravel()


def block_times(path, header: DldHeader | None = None) -> np.ndarray:
    """Returns the UTC time of the first sample of every block.

    Args:
        path: Path to a DLD file.
        header: Already-decoded header, to avoid reading it twice.

    Returns:
        numpy datetime64[ms] array of length ``n_blocks``.
    """
    header = header or read_header(path)
    tr = read_trailers(path, header)
    return gps_to_utc(tr["gps_week"], tr["gps_ms_of_week"], header.leap_seconds)


def decode_blocks(blocks: np.ndarray, chunk: int = 8192) -> np.ndarray:
    """Decodes the 24-bit samples of a run of blocks to int32.

    Args:
        blocks: uint8 array of shape (n, 3072).
        chunk: Blocks decoded per pass, to bound temporary memory.

    Returns:
        int32 array of ``n * 1000`` raw ADC counts.
    """
    n = blocks.shape[0]
    out = np.empty(n * SAMPLES_PER_BLOCK, dtype=np.int32)
    payload = SAMPLES_PER_BLOCK * BYTES_PER_SAMPLE
    for i in range(0, n, chunk):
        b = np.ascontiguousarray(blocks[i:i + chunk, :payload]).reshape(-1, 3)
        v = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        v = (v ^ 0x800000) - 0x800000  # sign-extend 24 -> 32 bits
        out[i * SAMPLES_PER_BLOCK:i * SAMPLES_PER_BLOCK + len(v)] = v
    return out


def _to_dt64(t) -> np.datetime64 | None:
    """Coerces a str / datetime / datetime64 / None to datetime64[ms] (UTC)."""
    if t is None:
        return None
    return np.datetime64(str(t).rstrip("Z"), "ms")


def read_dld(path, start=None, end=None) -> list[DldTrace]:
    """Reads one DLD file, optionally restricted to a UTC time window.

    Block timestamps are taken from each block's own trailer, so gaps or
    clock steps inside a file split the output into several traces rather
    than being papered over.

    Args:
        path: Path to a ``seisNNNc.DLD`` file.
        start: Inclusive UTC start (ISO string, datetime or datetime64), or
            None for the start of the file.
        end: Exclusive UTC end, or None for the end of the file.

    Returns:
        List of contiguous ``DldTrace`` objects in time order. Empty if the
        window does not overlap the file.

    Raises:
        DldFormatError: If the file is not a DLD file, or block spacing is
            not a constant number of milliseconds.
    """
    path = Path(path)
    m = _FILE_RE.search(path.name)
    component = m.group(2).upper() if m else "?"
    header = read_header(path)
    if header.n_blocks == 0:
        return []
    times = block_times(path, header)
    steps = np.diff(times).astype(np.int64)
    if len(steps):
        vals, counts = np.unique(steps, return_counts=True)
        block_ms = int(vals[np.argmax(counts)])
    else:
        block_ms = int(
            (header.last_block_time - header.start_time).astype(np.int64)
        ) or 4000
    if block_ms <= 0:
        raise DldFormatError(f"{path}: non-positive block spacing {block_ms} ms")
    dt_ms = block_ms / SAMPLES_PER_BLOCK
    breaks = np.flatnonzero(steps != block_ms) + 1
    bounds = np.concatenate(([0], breaks, [header.n_blocks]))
    start, end = _to_dt64(start), _to_dt64(end)
    blocks = _block_view(path, header.n_blocks)
    traces = []
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        t0 = times[b0]
        n = (b1 - b0) * SAMPLES_PER_BLOCK
        s0, s1 = 0, n
        if start is not None:
            s0 = int(np.ceil((start - t0).astype(np.int64) / dt_ms))
        if end is not None:
            s1 = int(np.ceil((end - t0).astype(np.int64) / dt_ms))
        s0, s1 = max(s0, 0), min(s1, n)
        if s1 <= s0:
            continue
        k0 = s0 // SAMPLES_PER_BLOCK
        k1 = -(-s1 // SAMPLES_PER_BLOCK)
        data = decode_blocks(blocks[b0 + k0:b0 + k1])
        data = data[s0 - k0 * SAMPLES_PER_BLOCK:s1 - k0 * SAMPLES_PER_BLOCK]
        t_first = t0.astype("datetime64[us]") + np.timedelta64(
            int(round(s0 * dt_ms * 1000)), "us"
        )
        traces.append(
            DldTrace(header.serial_number, component, t_first, dt_ms, data)
        )
    return traces


def _merge(traces: list[DldTrace]) -> list[DldTrace]:
    """Joins traces that abut exactly (e.g. across seis000 -> seis001)."""
    out: list[DldTrace] = []
    for tr in sorted(traces, key=lambda t: t.start_time):
        if out:
            prev = out[-1]
            expected = prev.time_of(len(prev.data))
            if (
                expected == tr.start_time.astype("datetime64[us]")
                and prev.sample_interval_ms == tr.sample_interval_ms
            ):
                prev.data = np.concatenate([prev.data, tr.data])
                continue
        out.append(tr)
    return out


def list_node_files(node_dir) -> dict[str, list[Path]]:
    """Lists the DLD files of a node directory by component.

    Args:
        node_dir: Directory holding ``seisNNNX/Y/Z.DLD``.

    Returns:
        Dict mapping component letter to files sorted by segment number.
    """
    found: dict[str, list[tuple[int, Path]]] = {}
    for p in Path(node_dir).iterdir():
        m = _FILE_RE.search(p.name)
        if m:
            found.setdefault(m.group(2).upper(), []).append((int(m.group(1)), p))
    return {c: [p for _, p in sorted(v)] for c, v in sorted(found.items())}


def read_node(
    node_dir, components: Iterable[str] = "XYZ", start=None, end=None
) -> dict[str, list[DldTrace]]:
    """Reads a node directory, joining consecutive segment files.

    Args:
        node_dir: Directory holding ``seisNNNX/Y/Z.DLD`` for one node.
        components: Components to read, any of ``X``, ``Y``, ``Z``.
        start: Inclusive UTC start, or None.
        end: Exclusive UTC end, or None.

    Returns:
        Dict mapping component to a list of contiguous traces. A deployment
        with no gaps yields one trace per component.

    Raises:
        FileNotFoundError: If a requested component has no files.
    """
    files = list_node_files(node_dir)
    start, end = _to_dt64(start), _to_dt64(end)
    out = {}
    for c in components:
        c = c.upper()
        if c not in files:
            raise FileNotFoundError(f"no seis???{c}.DLD in {node_dir}")
        traces = []
        for p in files[c]:
            if start is not None or end is not None:
                h = read_header(p)
                last = h.last_block_time + np.timedelta64(60, "s")
                if (end is not None and h.start_time >= end) or (
                    start is not None and last <= start
                ):
                    continue
            traces.extend(read_dld(p, start, end))
        out[c] = _merge(traces)
    return out


def apply_corrections(
    x, y, z, x_azimuth_deg: float = 0.0, gain_db: float | None = None,
    invert: bool = True,
):
    """Converts raw X, Y, Z counts to conventional N, E, Z without losing bits.

    Applies the standard corrections for IGU-16HR data at full raw
    resolution (no integer truncation):

    * Polarity: every channel is inverted relative to FDSN convention, so
      all three are multiplied by -1 (``invert=True``). This holds for the
      IGU-16HR geophone nodes and the BD3C broadband nodes alike.
    * Orientation: X is the node's north axis and Y its east axis. If the
      survey was laid out to geographic (true) north, leave
      ``x_azimuth_deg=0``. If it was laid out to magnetic north, pass the
      magnetic declination (east positive).
    * Gain: by default the preamp gain is left in the counts, which keeps
      the data integer and lossless; account for it in the response
      (sensitivity x ``10**(gain_dB/20)``). Pass ``gain_db`` to divide it
      out instead, which returns floats.

    Args:
        x: Raw X counts (instrument north axis).
        y: Raw Y counts (instrument east axis).
        z: Raw Z counts.
        x_azimuth_deg: Azimuth of the X axis east of true north, degrees.
            0 for a geographic-north layout, the declination for a
            magnetic-north layout.
        gain_db: Preamp gain in dB to remove, or None to leave it in.
        invert: Apply the IGU-16HR polarity inversion.

    Returns:
        Tuple ``(n, e, z)``. int32 when no rotation and no gain removal are
        requested (exact), otherwise float64.
    """
    sign = -1 if invert else 1
    if x_azimuth_deg == 0.0 and gain_db is None:
        return tuple(
            (sign * np.asarray(v, np.int32)).astype(np.int32) for v in (x, y, z)
        )
    scale = sign / (10.0 ** (gain_db / 20.0) if gain_db is not None else 1.0)
    a = np.radians(x_azimuth_deg)
    xf = np.asarray(x, np.float64) * scale
    yf = np.asarray(y, np.float64) * scale
    zf = np.asarray(z, np.float64) * scale
    return (
        xf * np.cos(a) - yf * np.sin(a),
        xf * np.sin(a) + yf * np.cos(a),
        zf,
    )


def correct_node(
    node: dict[str, list[DldTrace]], x_azimuth_deg: float = 0.0,
    gain_db: float | None = None, invert: bool = True,
) -> dict[str, list[DldTrace]]:
    """Applies ``apply_corrections`` to the output of ``read_node``.

    Args:
        node: Output of ``read_node`` holding X, Y and Z.
        x_azimuth_deg: See ``apply_corrections``.
        gain_db: See ``apply_corrections``.
        invert: See ``apply_corrections``.

    Returns:
        Dict with components ``N``, ``E`` and ``Z`` (corrected).

    Raises:
        ValueError: If the three components are not segment-for-segment
            aligned in start time and length.
    """
    xs, ys, zs = node["X"], node["Y"], node["Z"]
    if not (len(xs) == len(ys) == len(zs)):
        raise ValueError("X, Y, Z have different numbers of segments")
    out: dict[str, list[DldTrace]] = {"N": [], "E": [], "Z": []}
    for tx, ty, tz in zip(xs, ys, zs):
        if not (
            tx.start_time == ty.start_time == tz.start_time
            and len(tx.data) == len(ty.data) == len(tz.data)
        ):
            raise ValueError("X, Y, Z segments are not aligned")
        for comp, data in zip(
            "NEZ",
            apply_corrections(
                tx.data, ty.data, tz.data, x_azimuth_deg, gain_db, invert
            ),
        ):
            out[comp].append(
                DldTrace(
                    tx.serial_number, comp, tx.start_time,
                    tx.sample_interval_ms, data,
                )
            )
    return out


def node_gain_db(node_dir) -> float:
    """Returns the programmed preamp gain in dB from ``DigiSolo.LOG``.

    Args:
        node_dir: Node directory.

    Returns:
        The channel gain in dB.

    Raises:
        ValueError: If the channels do not all share one gain, or none is
            recorded.
    """
    gains = set()
    for rec in parse_digisolo_log(Path(node_dir) / "DigiSolo.LOG"):
        if rec["section"] == "DeviceInfo":
            gains.update(
                float(rec[f"Channel {i} Gain"])
                for i in (1, 2, 3)
                if f"Channel {i} Gain" in rec
            )
    if len(gains) != 1:
        raise ValueError(f"expected one gain for channels 1-3, found {gains}")
    return gains.pop()


def node_device_type(node_dir) -> str:
    """Returns the device type the node recorded in ``DigiSolo.LOG``.

    Args:
        node_dir: Node directory.

    Returns:
        The ``Device Type`` string, for example ``IGU-16HR 3C 5Hz`` or
        ``IGU-16 BD3C 5s``.

    Raises:
        ValueError: If no device type, or more than one, is recorded.
    """
    types = {
        rec["Device Type"]
        for rec in parse_digisolo_log(Path(node_dir) / "DigiSolo.LOG")
        if rec["section"] == "DeviceInfo" and "Device Type" in rec
    }
    if len(types) != 1:
        raise ValueError(f"expected one device type in DigiSolo.LOG, found {types}")
    return types.pop()


def counts_to_volts(data, gain_db: float) -> np.ndarray:
    """Converts raw counts to volts at the geophone terminals (nominal).

    Args:
        data: Raw ADC counts.
        gain_db: Preamp gain in dB.

    Returns:
        float64 array in volts. Uses the nominal ADC scale; not calibrated.
    """
    return np.asarray(data, np.float64) / (
        COUNTS_PER_VOLT_0DB * 10.0 ** (gain_db / 20.0)
    )


def to_obspy_stream(node: dict[str, list[DldTrace]], network="", station=""):
    """Converts ``read_node`` output to an ObsPy Stream of raw counts.

    Raw components are named ``DP1`` (X), ``DP2`` (Y) and ``DPZ``; corrected
    components from ``correct_node`` are named ``DPN``, ``DPE`` and ``DPZ``.

    Args:
        node: Output of ``read_node`` or ``correct_node``.
        network: FDSN network code to stamp on the traces.
        station: Station code; defaults to the last 5 digits of the serial.

    Returns:
        ``obspy.Stream``.
    """
    import obspy

    names = {"X": "DP1", "Y": "DP2", "Z": "DPZ", "N": "DPN", "E": "DPE"}
    st = obspy.Stream()
    for comp, traces in node.items():
        for tr in traces:
            st.append(
                obspy.Trace(
                    data=tr.data,
                    header={
                        "network": network,
                        "station": station or tr.serial_number[-5:],
                        "channel": names.get(comp, "DP" + comp),
                        "starttime": obspy.UTCDateTime(str(tr.start_time)),
                        "delta": tr.sample_interval_ms / 1000.0,
                    },
                )
            )
    return st


def parse_digisolo_log(path) -> list[dict]:
    """Parses ``DigiSolo.LOG`` into a list of records.

    Args:
        path: Path to ``DigiSolo.LOG``.

    Returns:
        One dict per ``[SectionNNNNN]`` block with keys ``section`` (name
        without the counter), ``index`` (the counter, or None) and one entry
        per ``key = value`` line, values left as stripped strings.
    """
    records, cur = [], None
    with open(path, "r", encoding="ascii", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            m = re.fullmatch(r"\[([A-Za-z_ ]+?)(\d+)?\]", line)
            if m:
                cur = {
                    "section": m.group(1),
                    "index": int(m.group(2)) if m.group(2) else None,
                }
                records.append(cur)
            elif cur is not None and "=" in line:
                k, v = line.split("=", 1)
                cur[k.strip()] = v.strip().strip('"')
    return records


def _cmd_info(target: Path) -> None:
    """Prints a summary of a DLD file or node directory."""
    files = (
        [target]
        if target.is_file()
        else [p for v in list_node_files(target).values() for p in v]
    )
    for p in sorted(files):
        h = read_header(p)
        t = block_times(p, h)
        steps = np.unique(np.diff(t).astype(np.int64)) if len(t) > 1 else []
        print(
            f"{p.name}: serial={h.serial_number} fw={h.firmware_version} "
            f"project={h.project_name!r} blocks={h.n_blocks} "
            f"samples={h.n_samples} start={h.start_time}Z "
            f"last_block={h.last_block_time}Z leap={h.leap_seconds} "
            f"lat={h.latitude:.6f} lon={h.longitude:.6f} alt={h.altitude:.1f} "
            f"block_steps_ms={list(map(int, steps))}"
        )


def main(argv=None) -> int:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_info = sub.add_parser("info", help="summarise a .DLD file or node dir")
    p_info.add_argument("target", type=Path)
    p_ms = sub.add_parser("mseed", help="export raw counts to miniSEED")
    p_ms.add_argument("node_dir", type=Path)
    p_ms.add_argument("out", type=Path)
    p_ms.add_argument("--start")
    p_ms.add_argument("--end")
    p_ms.add_argument("--network", default="")
    p_ms.add_argument("--station", default="")
    p_ms.add_argument("--correct", action="store_true",
                      help="invert polarity and output N, E, Z")
    p_ms.add_argument("--x-azimuth", type=float, default=0.0,
                      help="azimuth of X east of true north, deg: 0 for a "
                           "geographic layout, the declination for a "
                           "magnetic layout (implies --correct)")
    p_ms.add_argument("--no-invert", action="store_true",
                      help="with corrections, keep the raw polarity")
    p_ms.add_argument("--remove-gain", action="store_true",
                      help="divide out the gain in DigiSolo.LOG; output "
                           "becomes float (implies --correct)")
    args = ap.parse_args(argv)
    if args.cmd == "info":
        _cmd_info(args.target)
    else:
        node = read_node(args.node_dir, start=args.start, end=args.end)
        if args.correct or args.x_azimuth or args.remove_gain:
            gain = node_gain_db(args.node_dir) if args.remove_gain else None
            node = correct_node(node, args.x_azimuth, gain,
                                invert=not args.no_invert)
        st = to_obspy_stream(node, args.network, args.station)
        st.write(str(args.out), format="MSEED")
        print(st)
    return 0


if __name__ == "__main__":
    sys.exit(main())
