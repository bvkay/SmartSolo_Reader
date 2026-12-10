"""Converts a whole SmartSolo survey from raw DLD to miniSEED and StationXML.

Point it at a survey folder laid out as ``<survey>/<serial>/<stamp>/seis*.DLD``
and it processes every node found, using ``smartsolo_dld`` for the decode:

* miniSEED day files in an SDS tree,
  ``<out>/<year>/<net>/<sta>/<chan>.D/<net>.<sta>.<loc>.<chan>.D.<year>.<doy>``
* one StationXML per station plus one for the whole network, in
  ``<out>/stationxml/``
* ``<out>/batch_summary.csv`` (one row per node) and
  ``<out>/processing_record.json`` (what was done, with which settings)

Corrections applied to the waveforms:

* Polarity inverted on all channels (convention fix). This applies to both
  the IGU-16HR geophone nodes and the BD3C broadband nodes: a co-located
  pair shows the two record with the same raw polarity.
* ``--layout geographic``: no rotation, N = -X, E = -Y.
  ``--layout magnetic --declination D``: horizontals rotated by D degrees
  to true north. ``--declination igrf`` computes D per station from IGRF
  (needs the ``ppigrf`` package) at its GPS position and start date.
* Preamp gain is left in the counts and carried in the StationXML response
  instead, so nothing is lost. Rotated data are rounded to the nearest raw
  count (an error of at most 0.5 raw count).
  ``--remove-gain`` divides the gain out and writes 32-bit floats instead.

Station codes come from ``--stations`` (CSV with ``serial,station`` columns
and an optional ``site`` column for per-station site names)
or ``--stations-from-fdsn`` (serial numbers in a data centre's StationXML).
Without either, the last five digits of the serial are used.

The instrument response, channel codes and polarity are chosen per node from
the device type recorded in its ``DigiSolo.LOG`` (see ``DEVICE_PROFILES``):

* ``IGU-16HR 3C 5Hz``: 5 Hz geophone, 76.6 V/(m/s), channels ``DP?``.
* ``IGU-16 BD3C 5s``: 5 s broadband, 209.4 V/(m/s) at 10 Hz, channels ``DH?``.

These are nominal responses, not per-unit calibrations. A node of any other
device type fails with a message naming the type; nothing is guessed.

Usage::

    python smartsolo_batch.py "D:\\survey\\raw" \
        --out "D:\\survey\\miniseed" --network XX \
        --layout magnetic --declination igrf \
        --stations stations.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import smartsolo_dld as dld  # noqa: E402

# Nominal responses by device type. ``pattern`` is matched (case-insensitive)
# against the ``Device Type`` line of DigiSolo.LOG. Poles and zeros are in
# rad/s; ``sensor_v_per_m_s`` applies at ``frequency_hz``. ``a0_sign`` is the
# sign of the normalisation factor that makes the passband response positive.
DEVICE_PROFILES = [
    {
        "name": "IGU-16HR 3C 5 Hz",
        "pattern": r"IGU-16HR\s*3C\s*5\s*Hz",
        "poles": [complex(-22.211059, 22.217768), complex(-22.211059, -22.217768)],
        "zeros": [0j, 0j],
        "a0_sign": 1.0,
        "sensor_v_per_m_s": 76.6,
        "frequency_hz": 50.0,
        "adc_counts_per_volt": 3355500.0,
        "sensor_type": "SP",
        "sensor_description": "DTCC SmartSolo IGU-16HR 3C 5 Hz",
        "model": "IGU-16HR 3C",
        "channel_prefix": "DP",
        "invert": True,
        "source": "nominal IGU-16HR 3C values: 5 Hz natural frequency, "
                  "0.707 damping",
    },
    {
        "name": "IGU-16 BD3C 5 s",
        "pattern": r"BD3C\s*-?\s*5\s*s?",
        "poles": [complex(-1720.4, 0.0), complex(-1.2, 0.9), complex(-1.2, -0.9)],
        "zeros": [0j, 0j, complex(-7162.0, 0.0), complex(14164.0, 0.0)],
        "a0_sign": -1.0,
        "sensor_v_per_m_s": 209.4,
        "frequency_hz": 10.0,
        "adc_counts_per_volt": 3355440.0,
        "sensor_type": "BB",
        "sensor_description": "DTCC SmartSolo IGU-BD3C-5 5 s broadband",
        "model": "IGU-BD3C-5",
        "channel_prefix": "DH",
        "invert": True,
        "source": "EarthScope Nominal Response Library: sensor DT-SOLO-BB "
                  "LP5 SG209.4, datalogger SmartSolo-IGU-BD3C-5 (FIR and "
                  "low-cut stages not included)",
    },
]
DAY = np.timedelta64(1, "D")


def say(message: str) -> None:
    """Prints a progress line with a wall-clock time stamp.

    Args:
        message: Text to print.
    """
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def fmt_duration(seconds: float) -> str:
    """Formats a duration as ``1h 02m``, ``3m 05s`` or ``12s``.

    Args:
        seconds: Duration in seconds.

    Returns:
        Short human-readable string.
    """
    seconds = int(round(seconds))
    if seconds >= 3600:
        return f"{seconds // 3600}h {seconds % 3600 // 60:02d}m"
    if seconds >= 60:
        return f"{seconds // 60}m {seconds % 60:02d}s"
    return f"{seconds}s"


def find_nodes(survey_dir: Path) -> list[tuple[str, Path]]:
    """Finds node download directories under a survey folder.

    Args:
        survey_dir: Folder holding ``<serial>/<stamp>/seis*.DLD``.

    Returns:
        Sorted list of ``(serial, node_dir)``.
    """
    nodes = []
    for sdir in sorted(p for p in survey_dir.iterdir() if p.is_dir()):
        for ndir in sorted(p for p in sdir.iterdir() if p.is_dir()):
            if dld.list_node_files(ndir):
                nodes.append((sdir.name, ndir))
    return nodes


def http_get(url: str, timeout: float = 180.0) -> bytes:
    """Fetches a URL and returns the body.

    Args:
        url: Full URL.
        timeout: Socket timeout in seconds.

    Returns:
        Response body bytes.
    """
    req = urllib.request.Request(url, headers={"User-Agent": "fdsn-client"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def serial_to_station(base_url: str, network: str) -> dict[str, dict]:
    """Maps node serial numbers to stations using a centre's StationXML.

    Args:
        base_url: FDSN web service root, e.g. ``https://service.example.org``.
        network: FDSN network code.

    Returns:
        Dict ``serial -> {"station", "start", "end"}``.
    """
    xml = http_get(
        f"{base_url}/fdsnws/station/1/query?network={network}"
        "&level=response&format=xml"
    ).decode("utf-8", "replace")
    out = {}
    for m in re.finditer(
        r'<Station code="([^"]+)" startDate="([^"]+)" endDate="([^"]+)"'
        r"(.*?)</Station>",
        xml,
        flags=re.S,
    ):
        sn = re.search(r"<SerialNumber>(\d+)</SerialNumber>", m.group(4))
        if sn:
            out[sn.group(1)] = {
                "station": m.group(1),
                "start": np.datetime64(m.group(2).rstrip("Z"), "ms"),
                "end": np.datetime64(m.group(3).rstrip("Z"), "ms"),
            }
    return out


def igrf_declination(latitude, longitude, elevation_m, when) -> float:
    """Returns the IGRF magnetic declination in degrees east.

    Args:
        latitude: Geodetic latitude, degrees.
        longitude: Longitude, degrees.
        elevation_m: Height above the ellipsoid, metres.
        when: Date (datetime64 or anything ``datetime64`` accepts).

    Returns:
        Declination, positive east of true north.

    Raises:
        ImportError: If the ``ppigrf`` package is not installed.
    """
    import datetime

    import ppigrf

    date = np.datetime64(when, "s").astype(datetime.datetime)
    be, bn, _ = ppigrf.igrf(longitude, latitude, elevation_m / 1000.0, date)
    return float(np.degrees(np.arctan2(np.ravel(be)[0], np.ravel(bn)[0])))


def load_station_map(csv_path: Path | None, fdsn_url: str | None, network: str):
    """Builds the serial -> station mapping.

    Args:
        csv_path: CSV with ``serial`` and ``station`` columns and an optional
            ``site`` column (site name for that station), or None.
        fdsn_url: FDSN web service root to read serial numbers from, or None.
        network: Network code (for the FDSN query).

    Returns:
        Dict ``serial -> {"station": code, "site": name or None}``. Entries
        from the CSV win.
    """
    mapping: dict[str, dict] = {}
    if fdsn_url:
        mapping.update(
            {s: {"station": v["station"], "site": None}
             for s, v in serial_to_station(fdsn_url, network).items()}
        )
    if csv_path:
        with open(csv_path, newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                mapping[row["serial"].strip()] = {
                    "station": row["station"].strip(),
                    "site": (row.get("site") or "").strip() or None,
                }
    return mapping


def build_network(code, stations, args):
    """Builds an ObsPy Network carrying the survey-level metadata.

    Args:
        code: Network code.
        stations: List of ``obspy.core.inventory.Station``.
        args: Parsed command-line arguments (description, DOI, citation,
            access status and optional network epoch are read from it).

    Returns:
        ``obspy.core.inventory.Network``.
    """
    from obspy import UTCDateTime
    from obspy.core.inventory import Comment, Network

    net = Network(
        code=code, stations=stations,
        description=args.network_description,
        restricted_status=args.access,
        start_date=UTCDateTime(args.network_start) if args.network_start
        else min(s.start_date for s in stations),
        end_date=UTCDateTime(args.network_end) if args.network_end
        else max(s.end_date for s in stations),
        comments=[Comment(args.citation)] if args.citation else [],
    )
    if args.doi:
        net.identifiers = ["DOI:" + args.doi.replace("https://doi.org/", "")]
    return net


def node_position(node_dir: Path) -> dict:
    """Returns the median GPS position of a node from ``DigiSolo.LOG``.

    Args:
        node_dir: Node directory.

    Returns:
        Dict with ``latitude``, ``longitude``, ``elevation`` (medians of all
        GPS fixes), ``n_fixes`` and ``scatter_m`` (median horizontal distance
        of fixes from the median position, metres).
    """
    lat, lon, alt = [], [], []
    for rec in dld.parse_digisolo_log(node_dir / "DigiSolo.LOG"):
        if rec["section"] == "GPS" and "Latitude" in rec and "Longitude" in rec:
            try:
                la, lo = float(rec["Latitude"]), float(rec["Longitude"])
                al = float(rec.get("Altitude", "nan"))
            except ValueError:
                continue
            if la == 0.0 and lo == 0.0:
                continue
            lat.append(la), lon.append(lo), alt.append(al)
    if not lat:
        h = dld.read_header(next(iter(dld.list_node_files(node_dir).values()))[0])
        return {"latitude": h.latitude, "longitude": h.longitude,
                "elevation": h.altitude, "n_fixes": 0, "scatter_m": float("nan")}
    la, lo = float(np.median(lat)), float(np.median(lon))
    dy = (np.array(lat) - la) * 111_320.0
    dx = (np.array(lon) - lo) * 111_320.0 * np.cos(np.radians(la))
    return {"latitude": la, "longitude": lo,
            "elevation": float(np.nanmedian(alt)), "n_fixes": len(lat),
            "scatter_m": float(np.median(np.hypot(dx, dy)))}


def device_profile(device_type: str) -> dict:
    """Picks the response profile for a recorded device type.

    Args:
        device_type: ``Device Type`` string from DigiSolo.LOG.

    Returns:
        The matching entry of ``DEVICE_PROFILES``.

    Raises:
        ValueError: If no profile, or more than one, matches. Unknown devices
            are refused; no default response is assumed.
    """
    hits = [p for p in DEVICE_PROFILES
            if re.search(p["pattern"], device_type, re.IGNORECASE)]
    if len(hits) != 1:
        known = ", ".join(p["name"] for p in DEVICE_PROFILES)
        raise ValueError(
            f"no response profile for device type {device_type!r} "
            f"(known: {known}); add one to DEVICE_PROFILES"
        )
    return hits[0]


def build_response(profile: dict, gain_db: float, gain_in_counts: bool,
                   sample_rate: float):
    """Builds the nominal response for one device profile.

    Args:
        profile: Entry of ``DEVICE_PROFILES``.
        gain_db: Programmed preamp gain in dB.
        gain_in_counts: True if the waveform counts still include the gain.
        sample_rate: Sample rate in hertz.

    Returns:
        ``obspy.core.inventory.response.Response`` from m/s to counts.
    """
    from obspy.core.inventory.response import (
        CoefficientsTypeResponseStage, InstrumentSensitivity,
        PolesZerosResponseStage, Response,
    )

    freq, zeros, poles = profile["frequency_hz"], profile["zeros"], profile["poles"]
    adc0 = profile["adc_counts_per_volt"]
    s = 2j * np.pi * freq
    h = np.prod([s - z for z in zeros]) / np.prod([s - p for p in poles])
    a0 = profile["a0_sign"] * float(1.0 / abs(h))
    adc = adc0 * (10 ** (gain_db / 20) if gain_in_counts else 1.0)
    stage1 = PolesZerosResponseStage(
        stage_sequence_number=1, stage_gain=profile["sensor_v_per_m_s"],
        stage_gain_frequency=freq,
        input_units="M/S", output_units="V",
        pz_transfer_function_type="LAPLACE (RADIANS/SECOND)",
        normalization_frequency=freq,
        zeros=zeros, poles=poles, normalization_factor=a0,
        input_units_description="Velocity in Meters per Second",
    )
    stage2 = CoefficientsTypeResponseStage(
        stage_sequence_number=2, stage_gain=adc, stage_gain_frequency=0.0,
        input_units="V", output_units="COUNTS",
        cf_transfer_function_type="DIGITAL", numerator=[], denominator=[],
        decimation_input_sample_rate=sample_rate, decimation_factor=1,
        decimation_offset=0, decimation_delay=0.0, decimation_correction=0.0,
        description=(
            f"24-bit ADC, {adc0:g} counts/V"
            + (f", including {gain_db:g} dB preamp gain" if gain_in_counts
               else f"; {gain_db:g} dB preamp gain removed from the data")
        ),
    )
    return Response(
        instrument_sensitivity=InstrumentSensitivity(
            value=profile["sensor_v_per_m_s"] * adc, frequency=freq,
            input_units="M/S", output_units="COUNTS",
        ),
        response_stages=[stage1, stage2],
    )


def build_station(serial, station, pos, start, end, sample_rate, gain_db,
                  gain_in_counts, site_name, comments, profile, country=None,
                  access=None):
    """Builds an ObsPy Station with north, east and vertical channels.

    Channel codes are the profile's ``channel_prefix`` plus N, E, Z.

    Args:
        profile: Entry of ``DEVICE_PROFILES`` for this node.
        serial: Node serial number.
        station: Station code.
        pos: Output of ``node_position``.
        start: UTC start of data (datetime64).
        end: UTC end of data (datetime64).
        sample_rate: Sample rate in hertz.
        gain_db: Programmed preamp gain in dB.
        gain_in_counts: True if the counts still include the gain.
        site_name: Site name for the station.
        country: Country name for the site, or None.
        access: Restricted status (``open``, ``closed``, ``partial``) or None.
        comments: List of comment strings to attach.

    Returns:
        ``obspy.core.inventory.Station``.
    """
    from obspy import UTCDateTime
    from obspy.core.inventory import Channel, Comment, Equipment, Site, Station

    t0, t1 = UTCDateTime(str(start)), UTCDateTime(str(end))
    chans = []
    for comp, az, dip in (("N", 0.0, 0.0), ("E", 90.0, 0.0), ("Z", 0.0, -90.0)):
        chans.append(Channel(
            code=profile["channel_prefix"] + comp, location_code="", latitude=pos["latitude"],
            longitude=pos["longitude"], elevation=pos["elevation"], depth=0.0,
            azimuth=az, dip=dip, sample_rate=sample_rate,
            sample_rate_ratio_number_samples=int(round(sample_rate * 1000))
            if sample_rate != int(sample_rate) else int(sample_rate),
            sample_rate_ratio_number_seconds=1000
            if sample_rate != int(sample_rate) else 1,
            restricted_status=access,
            start_date=t0, end_date=t1,
            sensor=Equipment(type=profile["sensor_type"],
                             description=profile["sensor_description"],
                             manufacturer="DTCC SmartSolo",
                             model=profile["model"], serial_number=serial),
            data_logger=Equipment(description=f"{profile['model']} (built-in)",
                                  serial_number=serial),
            response=build_response(profile, gain_db, gain_in_counts,
                                    sample_rate),
        ))
    return Station(
        code=station, latitude=pos["latitude"], longitude=pos["longitude"],
        elevation=pos["elevation"],
        site=Site(name=site_name, country=country), restricted_status=access,
        start_date=t0, end_date=t1, creation_date=t0, channels=chans,
        comments=[Comment(c) for c in comments],
    )


def write_day_files(node_dir, out, network, station, x_azimuth, gain_db,
                    remove_gain, start, end, overwrite, channel_prefix="DP",
                    invert=True):
    """Writes corrected miniSEED day files for one node.

    Args:
        node_dir: Node directory.
        out: Output root (SDS tree is created under it).
        network: Network code.
        station: Station code.
        x_azimuth: Azimuth of X east of true north, degrees.
        gain_db: Programmed gain in dB.
        remove_gain: Divide the gain out and write float32.
        start: Optional UTC start limit (datetime64) or None.
        end: Optional UTC end limit (datetime64) or None.
        overwrite: Replace existing day files.
        channel_prefix: Band and instrument code, e.g. ``DP`` or ``DH``.
        invert: Multiply all channels by -1 (geophone nodes).

    Progress is printed for each day: samples read and megabytes written.
    Day files are written to a ``.part`` name and renamed when complete, so
    an interrupted run never leaves a truncated file that a later run would
    skip.

    Returns:
        Dict with ``start``, ``end``, ``sample_rate``, ``n_samples`` (per
        channel), ``n_segments`` (max over channels; 1 means no gaps),
        ``n_files``, ``bytes`` and ``skipped_existing``.
    """
    from obspy import UTCDateTime

    heads = [dld.read_header(p) for p in dld.list_node_files(node_dir)["Z"]]
    t_first = min(h.start_time for h in heads)
    t_last = max(h.last_block_time for h in heads) + np.timedelta64(60, "s")
    lo = max(t_first, start) if start is not None else t_first
    hi = min(t_last, end) if end is not None else t_last
    stats = {"start": None, "end": None, "sample_rate": None, "n_samples": 0,
             "n_segments": 0, "n_files": 0, "bytes": 0, "skipped_existing": 0}
    segments_seen = 0
    day = lo.astype("datetime64[D]")
    n_days_total = int((hi - np.timedelta64(1, "ms")).astype("datetime64[D]")
                       .astype(int) - day.astype(int)) + 1
    say(f"    {station}: recording {str(lo)[:19]} to {str(hi)[:19]} UTC, "
        f"{n_days_total} day file(s) per channel")
    i_day = 0
    while day < hi:
        i_day += 1
        t_read = time.perf_counter()
        a = max(day.astype("datetime64[ms]"), lo.astype("datetime64[ms]"))
        b = min((day + DAY).astype("datetime64[ms]"), hi.astype("datetime64[ms]"))
        raw = dld.read_node(node_dir, start=a, end=b)
        t_read = time.perf_counter() - t_read
        n_day = sum(len(t.data) for t in raw["Z"])
        if not raw["Z"]:
            say(f"    {station} {day} ({i_day}/{n_days_total}): no data")
        if raw["Z"]:
            t_write = time.perf_counter()
            day_bytes = day_written = day_skipped = 0
            node = dld.correct_node(raw, x_azimuth,
                                    gain_db if remove_gain else None, invert)
            year = str(day)[:4]
            doy = int((day - np.datetime64(year, "D")).astype(int)) + 1
            segments_seen += len(node["Z"])
            for comp in "NEZ":
                code = channel_prefix + comp
                path = (out / year / network / station / f"{code}.D" /
                        f"{network}.{station}..{code}.D.{year}.{doy:03d}")
                for tr in node[comp]:
                    if comp == "Z":
                        stats["n_samples"] += len(tr.data)
                        stats["sample_rate"] = tr.sample_rate
                        if stats["start"] is None:
                            stats["start"] = tr.start_time
                        stats["end"] = tr.end_time
                if path.exists() and not overwrite:
                    stats["skipped_existing"] += 1
                    day_skipped += 1
                    continue
                if remove_gain:
                    cast, enc = (lambda d: d.astype(np.float32)), "FLOAT32"
                else:
                    cast, enc = (lambda d: np.rint(d).astype(np.int32)), "STEIM2"
                st = dld.to_obspy_stream({comp: node[comp]}, network, station)
                for t in st:
                    t.data = cast(t.data)
                    t.stats.channel = code
                    t.stats.starttime = UTCDateTime(str(t.stats.starttime))
                path.parent.mkdir(parents=True, exist_ok=True)
                part = path.with_name(path.name + ".part")
                st.write(str(part), format="MSEED", encoding=enc, reclen=4096)
                os.replace(part, path)
                stats["n_files"] += 1
                stats["bytes"] += path.stat().st_size
                day_written += 1
                day_bytes += path.stat().st_size
            say(f"    {station} {day} ({i_day}/{n_days_total}): read "
                f"{3 * n_day / 1e6:.1f} M samples in {t_read:.1f}s, "
                + (f"wrote {day_written} file(s), {day_bytes / 1e6:.0f} MB "
                   f"in {time.perf_counter() - t_write:.1f}s" if day_written
                   else "nothing written")
                + (f", skipped {day_skipped} existing" if day_skipped else "")
                + (f", {len(raw['Z'])} segments (gap)" if len(raw["Z"]) > 1 else ""))
        day += DAY
    n_days = max(1, int(np.ceil((hi - lo) / DAY)))
    # Contiguous data gives one segment per day; anything more means gaps.
    stats["n_segments"] = segments_seen
    stats["gaps_suspected"] = segments_seen > n_days + 1
    return stats


def main(argv=None) -> int:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("survey_dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--network", required=True)
    ap.add_argument("--layout", choices=["geographic", "magnetic"], required=True,
                    help="what the node north arrows were aligned to")
    ap.add_argument("--declination",
                    help="with --layout magnetic: declination in degrees "
                         "east, or 'igrf' to compute it per station from "
                         "its GPS position and deployment date")
    ap.add_argument("--stations", type=Path,
                    help="CSV with serial,station columns")
    ap.add_argument("--stations-from-fdsn", metavar="URL",
                    help="read serial -> station from this FDSN service")
    ap.add_argument("--site-name", default="",
                    help="site name for stations without one in the "
                         "--stations CSV 'site' column")
    ap.add_argument("--country", help="country written to each station's site")
    ap.add_argument("--network-description",
                    help="description of the network / survey")
    ap.add_argument("--doi", help="network DOI, e.g. 10.1234/abcd-efgh")
    ap.add_argument("--citation",
                    help="citation text, stored as a network comment")
    ap.add_argument("--access", choices=["open", "closed", "partial"],
                    help="restricted status written to network, stations "
                         "and channels")
    ap.add_argument("--network-start",
                    help="UTC network start; default is the earliest station")
    ap.add_argument("--network-end",
                    help="UTC network end; default is the latest station")
    ap.add_argument("--remove-gain", action="store_true")
    ap.add_argument("--start", help="UTC start limit")
    ap.add_argument("--end", help="UTC end limit")
    ap.add_argument("--only", nargs="+", metavar="SERIAL",
                    help="process only these serial numbers")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--metadata-only", action="store_true",
                    help="write StationXML and summary, no waveforms")
    args = ap.parse_args(argv)
    if args.layout == "magnetic" and args.declination is None:
        ap.error("--layout magnetic requires --declination (a number or 'igrf')")
    if args.layout == "geographic" and args.declination is not None:
        ap.error("--declination is only used with --layout magnetic")
    use_igrf = str(args.declination).lower() == "igrf"
    fixed_az = 0.0
    if args.layout == "magnetic" and not use_igrf:
        try:
            fixed_az = float(args.declination)
        except ValueError:
            ap.error("--declination must be a number or 'igrf'")
    start = np.datetime64(args.start.rstrip("Z"), "ms") if args.start else None
    end = np.datetime64(args.end.rstrip("Z"), "ms") if args.end else None

    from obspy import UTCDateTime
    from obspy.core.inventory import Inventory

    nodes = find_nodes(args.survey_dir)
    if args.only:
        nodes = [n for n in nodes if n[0] in set(args.only)]
    if not nodes:
        print(f"no node directories with DLD files under {args.survey_dir}")
        return 1
    if args.stations and not args.stations.is_file():
        print(f"station list not found: {args.stations}. "
              "Give --stations a CSV with a header line 'serial,station', or "
              "leave it off to use the last five digits of each serial.")
        return 1
    smap = load_station_map(args.stations, args.stations_from_fdsn, args.network)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "stationxml").mkdir(exist_ok=True)

    gain_note = (
        "Preamp gain divided out of the data (float32)." if args.remove_gain
        else "Preamp gain left in the counts and included in the response."
    )
    rows, stations, failures, used = [], [], [], {}
    t_batch = time.perf_counter()
    say(f"Survey {args.survey_dir}: {len(nodes)} node(s) to process, "
        f"output to {args.out}")
    for i_node, (serial, node_dir) in enumerate(nodes, 1):
        t_run = time.perf_counter()
        entry = smap.get(serial, {"station": serial[-5:], "site": None})
        station = entry["station"]
        site_name = entry["site"] or args.site_name
        say(f"[{i_node}/{len(nodes)}] Reading node {serial} -> station "
            f"{args.network}.{station}")
        row = {"serial": serial, "station": station, "node_dir": str(node_dir)}
        try:
            if station in used and used[station] != serial:
                raise ValueError(
                    f"station code {station} already used by serial {used[station]}"
                )
            used[station] = serial
            gain = dld.node_gain_db(node_dir)
            device = dld.node_device_type(node_dir)
            prof = device_profile(device)
            pos = node_position(node_dir)
            x_az = fixed_az
            if use_igrf:
                h0 = dld.read_header(dld.list_node_files(node_dir)["Z"][0])
                x_az = round(igrf_declination(
                    pos["latitude"], pos["longitude"], pos["elevation"],
                    h0.start_time), 3)
            say(f"    {station}: device '{device}' -> {prof['name']} response, "
                f"channels {prof['channel_prefix']}?, polarity "
                f"{'inverted' if prof['invert'] else 'as recorded'}")
            say(f"    {station}: gain {gain:g} dB, position "
                f"{pos['latitude']:.5f}, {pos['longitude']:.5f}, "
                f"{pos['elevation']:.0f} m from {pos['n_fixes']} GPS fixes, "
                + ("no rotation" if args.layout == "geographic"
                   else f"rotation {x_az:g} deg"))
            rotation_note = (
                "Nodes aligned to geographic north; no rotation applied."
                if args.layout == "geographic" else
                f"Horizontals rotated {x_az:g} deg from magnetic to true north "
                f"({'IGRF at this station' if use_igrf else 'user-supplied'})."
            )
            if args.metadata_only:
                heads = [dld.read_header(p)
                         for p in dld.list_node_files(node_dir)["Z"]]
                bt = dld.block_times(heads[0].path, heads[0])
                step = float(np.median(np.diff(bt).astype(np.int64))) if len(bt) > 1 else 4000.0
                st = {"start": min(h.start_time for h in heads),
                      "end": max(h.last_block_time for h in heads)
                      + np.timedelta64(int(step), "ms"),
                      "sample_rate": 1000.0 * dld.SAMPLES_PER_BLOCK / step,
                      "n_samples": sum(h.n_samples for h in heads),
                      "n_segments": "", "gaps_suspected": "", "n_files": 0,
                      "bytes": 0, "skipped_existing": 0}
            else:
                st = write_day_files(node_dir, args.out, args.network, station,
                                     x_az, gain, args.remove_gain, start, end,
                                     args.overwrite, prof["channel_prefix"],
                                     prof["invert"])
            if st["start"] is None:
                raise ValueError("no data in the requested window")
            sta = build_station(
                serial, station, pos, st["start"], st["end"], st["sample_rate"],
                gain, not args.remove_gain, site_name,
                [f"Converted from raw SmartSolo DLD (serial {serial}) by "
                 "smartsolo_batch.py.",
                 "Polarity inverted on all channels." if prof["invert"]
                 else "Polarity left as recorded.", rotation_note, gain_note,
                 f"Position is the median of {pos['n_fixes']} on-board GPS fixes "
                 f"(median scatter {pos['scatter_m']:.1f} m).",
                 f"Device type '{device}'. Response is the nominal "
                 f"{prof['name']} response ({prof['source']}), not a per-unit "
                 "calibration."],
                prof, country=args.country, access=args.access,
            )
            stations.append(sta)
            net = build_network(args.network, [sta], args)
            Inventory(networks=[net], source="smartsolo_batch.py").write(
                str(args.out / "stationxml" / f"{args.network}.{station}.xml"),
                format="STATIONXML",
            )
            row.update(
                status="ok", site=site_name,
                start=str(st["start"]), end=str(st["end"]),
                sample_rate=st["sample_rate"], n_samples=st["n_samples"],
                gaps_suspected=st["gaps_suspected"], gain_db=gain,
                device_type=device, response_profile=prof["name"],
                channels=prof["channel_prefix"] + "?",
                polarity_inverted=prof["invert"],
                x_azimuth_deg=x_az,
                latitude=pos["latitude"], longitude=pos["longitude"],
                elevation=pos["elevation"], gps_fixes=pos["n_fixes"],
                gps_scatter_m=round(pos["scatter_m"], 2),
                files_written=st["n_files"], files_skipped=st["skipped_existing"],
                mseed_bytes=st["bytes"],
                seconds=round(time.perf_counter() - t_run, 1),
            )
        except Exception as err:  # keep going; one bad node must not stop a survey
            row.update(status=f"FAILED: {type(err).__name__}: {err}")
            failures.append(serial)
        rows.append(row)
        elapsed = time.perf_counter() - t_batch
        remaining = elapsed / i_node * (len(nodes) - i_node)
        if row["status"] == "ok":
            say(f"[{i_node}/{len(nodes)}] Done {station}: "
                f"{3 * row['n_samples'] / 1e6:.0f} M samples, "
                f"{row['files_written']} file(s), "
                f"{row['mseed_bytes'] / 1e9:.2f} GB, StationXML written, "
                f"took {fmt_duration(row['seconds'])}"
                + (" - GAPS SUSPECTED" if row["gaps_suspected"] is True else ""))
        else:
            say(f"[{i_node}/{len(nodes)}] {station} {row['status']}")
        say(f"    Progress: {i_node}/{len(nodes)} nodes, {len(failures)} failed, "
            f"elapsed {fmt_duration(elapsed)}, about "
            f"{fmt_duration(remaining)} remaining")

    if stations:
        net = build_network(args.network, stations, args)
        Inventory(networks=[net], source="smartsolo_batch.py").write(
            str(args.out / "stationxml" / f"{args.network}.xml"), format="STATIONXML"
        )
    fields = sorted({k for r in rows for k in r}, key=lambda k: (
        ["serial", "station", "status"].index(k) if k in ("serial", "station", "status") else 99, k))
    with open(args.out / "batch_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fields)
        w.writeheader()
        w.writerows(rows)
    record = {
        "run_utc": str(UTCDateTime()), "script": "smartsolo_batch.py",
        "survey_dir": str(args.survey_dir), "network": args.network,
        "network_description": args.network_description, "doi": args.doi,
        "citation": args.citation, "access": args.access,
        "country": args.country,
        "layout": args.layout,
        "x_azimuth_deg": "IGRF per station, see batch_summary.csv"
        if use_igrf else fixed_az,
        "polarity_inverted": "per device type, see batch_summary.csv",
        "gain_removed_from_data": args.remove_gain,
        "sample_encoding": "FLOAT32" if args.remove_gain else "STEIM2 int32, "
        "rounded to nearest raw count after rotation",
        "window": [args.start, args.end], "metadata_only": args.metadata_only,
        "nodes_found": len(nodes), "nodes_ok": len(nodes) - len(failures),
        "nodes_failed": failures,
        "station_codes_from": ("csv " if args.stations else "")
        + ("fdsn " + args.stations_from_fdsn if args.stations_from_fdsn else "")
        or "serial suffix",
        "response_profiles": {
            p["name"]: {"poles": [str(x) for x in p["poles"]],
                        "zeros": [str(x) for x in p["zeros"]],
                        "sensor_v_per_m_s": p["sensor_v_per_m_s"],
                        "frequency_hz": p["frequency_hz"],
                        "adc_counts_per_volt": p["adc_counts_per_volt"],
                        "channels": p["channel_prefix"] + "?",
                        "polarity_inverted": p["invert"],
                        "source": p["source"]}
            for p in DEVICE_PROFILES
            if p["name"] in {r.get("response_profile") for r in rows}},
    }
    (args.out / "processing_record.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    say(f"Finished: {len(nodes) - len(failures)} of {len(nodes)} nodes ok; "
          f"output in {args.out}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
