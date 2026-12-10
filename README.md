# SmartSolo_Reader

Read SmartSolo broadband `IGU-16 BD3C 5s` and short-period `IGU-16HR 3C 5Hz` raw `.DLD` files directly in Python, and convert a whole survey to miniSEED and StationXML.

## What is here


| File                 | Purpose                                                                                                                                                        |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `smartsolo_dld.py`   | Reader for `seisNNNX/Y/Z.DLD` files: header, GPS block times, 24-bit samples, node directories, `DigiSolo.LOG` parser, and corrections to conventional N, E, Z |
| `smartsolo_batch.py` | Converts every node in a survey folder to miniSEED day files and StationXML                                                                                    |

## Requirements

Python 3.10 or later, `numpy` and `obspy`. `ppigrf` is needed only for `--declination igrf`.

```
pip install numpy obspy ppigrf
```

## Convert a survey

The survey folder is expected to look like `<survey>/<serial>/<download stamp>/seis000X.DLD ...`, which is how the nodes are harvested.

Nodes laid out to magnetic north, with the declination taken from IGRF at each station:

```
python smartsolo_batch.py "D:\survey\raw" --out "D:\survey\miniseed" --network XX --layout magnetic --declination igrf --stations stations.csv
```

Nodes laid out to geographic (true) north:

```
python smartsolo_batch.py "D:\survey\raw" --out "D:\survey\miniseed" --network XX --layout geographic --stations stations.csv
```

`stations.csv` maps serial numbers to station codes. The `site` column is optional and gives each station its site name:

```
serial,station,site
453014109,ST01,North Paddock
453014164,ST02,Creek Crossing
```

Without it, the last five digits of each serial are used as the station code.

Useful options:


| Option              | Effect                                                  |
| --------------------- | --------------------------------------------------------- |
| `--declination 6.5` | Use one fixed angle (degrees east) instead of IGRF      |
| `--start`, `--end`  | Limit to a UTC time window                              |
| `--only SERIAL ...` | Process selected nodes                                  |
| `--metadata-only`   | Write StationXML and the summary without waveforms      |
| `--remove-gain`     | Divide the preamp gain out of the data (writes float32) |
| `--site-name NAME`  | Site name for stations with none in `stations.csv`      |
| `--overwrite`       | Replace existing day files                              |

Survey details for the StationXML (all optional):


| Option                             | Effect                                                       |
| ------------------------------------ | -------------------------------------------------------------- |
| `--network-description TEXT`       | Description of the network                                   |
| `--doi DOI`                        | Network DOI, stored as an identifier                         |
| `--citation TEXT`                  | Citation, stored as a network comment                        |
| `--country NAME`                   | Country written to each station's site                       |
| `--access open`                    | Access status (`open`, `closed`, `partial`)                  |
| `--network-start`, `--network-end` | Network epoch; default is the span of the stations processed |

Output:

```
<out>/<year>/<net>/<sta>/<chan>.D/<net>.<sta>..<chan>.D.<year>.<doy>   miniSEED day files (SDS)
<out>/stationxml/<net>.<sta>.xml                                     one per station
<out>/stationxml/<net>.xml                                           whole network
<out>/batch_summary.csv                                              one row per node
<out>/processing_record.json                                         settings used
```

## What is done to the data

- **Polarity.** Raw channels are inverted relative to the usual convention, so all three are multiplied by -1. This applies to both the geophone and the broadband nodes; a co-located pair records with the same raw polarity.
- **Orientation.** Raw X is the node's north axis and Y its east axis. With `--layout magnetic` the horizontals are rotated by the declination to true north; with `--layout geographic` they are not rotated. The raw files do not record which was used in the field.
- **Gain.** The preamp gain is left in the counts and included in the StationXML response, so the miniSEED stays integer and lostless. Use the StationXML written alongside the data.
- **Time.** Taken from the GPS week and millisecond stored with every block, minus leap seconds.
- **Position.** Median of the node's own GPS fixes.
- **Response.** Chosen per node from the device type in its `DigiSolo.LOG`. Nominal values, not a per-unit calibration:


  | Device type       | Sensor        | Sensitivity            | Channels          | Polarity |
  | ------------------- | --------------- | ------------------------ | ------------------- | ---------- |
  | `IGU-16HR 3C 5Hz` | 5 Hz geophone | 76.6 V/(m/s)           | `DPN` `DPE` `DPZ` | inverted |
  | `IGU-16 BD3C 5s`  | 5 s broadband | 209.4 V/(m/s) at 10 Hz | `DHN` `DHE` `DHZ` | inverted |

  A node of any other device type fails with a message naming it; add an entry to `DEVICE_PROFILES` in `smartsolo_batch.py`. The broadband values are from the EarthScope Nominal Response Library (sensor only; the digitiser FIR and optional low-cut stages are not included).

## Read data in Python

```python
from smartsolo_dld import read_node, correct_node

raw = read_node(r"D:\survey\raw\453014109\20220223225512",
                start="2022-02-15T12:00:00", end="2022-02-15T12:10:00")
z = raw["Z"][0]                      # raw counts, instrument frame
print(z.start_time, z.sample_rate, z.data[:5])

nez = correct_node(raw, x_azimuth_deg=6.5)   # N, E, Z; 0 for a geographic layout
```

Inspect files, or export one node:

```
python smartsolo_dld.py info "D:\survey\raw\453014109\20220223225512"
python smartsolo_dld.py mseed "D:\survey\raw\453014109\20220223225512" out.mseed --correct
```

## File format

```
512-byte header | block | block | ...        each block 3072 bytes
block = 1000 samples x 3 bytes (signed 24-bit, little-endian) + 72-byte trailer
trailer holds the GPS week and millisecond of the block's first sample, and position
```

One file per component, a new file every 172 800 blocks (8 days at 250 Hz).

## Limits

Tested on IGU-16HR 3C nodes at 250 Hz, 24 dB gain, firmware V1.0.6.1ke, and on IGU-16 BD3C 5 s node at 250 Hz, 6 dB gain, firmware V1.1.0.7kdp. Also run on IGU-16HR 3C nodes with firmware V1.0.8.1be at 18 and 24 dB. A broadband node was checked against a co-located geophone node: same raw polarity, vertical amplitudes within about 6 % between 0.5 and 3 Hz; below about 2 Hz the two nominal responses disagree in phase. One recording with a gap (a node restart) converted correctly. Other sample rates, firmware versions and the 1C node are untested. A few header fields are not yet identified; none affect samples or timing.
