"""Cache 32 s of H1/L1 GWOSC strain around each event as ringdown.Data HDF files (`<event>/data/<EVENT>/<ifo>_data.h5`).

Read back with `rd.Data.read(path, kind='hdf')` (as in gw150914/example_GW150914.ipynb).

- GW150914: downloaded from GWOSC with gwpy (4 kHz, the GWOSC default; the notebook's ds = 2 gives 2 kHz),
  plus the GWTC-2.1 IMR posterior (zenodo.org/records/6513631) in gw150914/data/GW150914/imr/.
- GW250114: cut from the 16 kHz GWOSC files already in gw250114/gwosc/ (from
  https://gwosc.org/eventapi/json/O4_Discovery_Papers/GW250114_082203/v1/); if they are missing they are downloaded.
  This is the plain GWOSC strain. The LVK analysis frames are it advanced by half a 16 kHz sample
  (see archive/gw250114/gwosc_data.py), which matters only for matching their segments to 1e-4.

Usage: python fetch_data.py [GW150914] [GW250114]     (default: both; existing files are kept, --force rewrites)
"""

import os
import sys
import urllib.request

import h5py
import numpy as np
import ringdown as rd

HERE = os.path.dirname(os.path.abspath(__file__))
SEGLEN = 32.0  # s, centred on t0
IFOS = ["H1", "L1"]

EVENTS = {
    # geocentre peak times used in the analyses
    "GW150914": dict(t0=1126259462.4083147, folder="gw150914"),
    "GW250114": dict(t0=1420878141.235932112, folder="gw250114"),
}

GW250114_FILES = {
    "H1": "H-H1_GWOSC_O4b_16KHZ_R1-1420877824-4096.hdf5",
    "L1": "L-L1_GWOSC_O4b_16KHZ_R1-1420877824-4096.hdf5",
}
GW250114_URL = "https://gwosc.org/eventapi/json/O4_Discovery_Papers/GW250114_082203/v1/"


def gw150914(ifo, t0):
    return rd.Data.fetch("gwosc", t0=t0, seglen=SEGLEN, ifo=ifo, cache=True)


def gw250114(ifo, t0):
    path = os.path.join(HERE, "gw250114", "gwosc", GW250114_FILES[ifo])
    if not os.path.exists(path):
        download_gw250114(ifo, path)
    with h5py.File(path) as f:
        s = f["strain/Strain"]
        t_start, dt = s.attrs["Xstart"], s.attrs["Xspacing"]
        i = int(round((t0 - SEGLEN / 2 - t_start) / dt))
        y = s[i:i + int(round(SEGLEN / dt))]
    assert np.isfinite(y).all(), f"{ifo}: non-finite strain in the segment"
    return rd.Data(y, index=t_start + dt * (i + np.arange(len(y))), ifo=ifo)


def download_gw250114(ifo, path):
    import json

    with urllib.request.urlopen(GW250114_URL) as r:
        event = next(iter(json.load(r)["events"].values()))
    url = next(s["url"] for s in event["strain"] if s["url"].endswith(GW250114_FILES[ifo]))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"  downloading {url}")
    urllib.request.urlretrieve(url, path)


GW150914_IMR = "IGWN-GWTC2p1-v2-GW150914_095045_PEDataRelease_mixed_cosmo.h5"  # GWTC-2.1 PE, 134 MB
GW150914_IMR_URL = f"https://zenodo.org/api/records/6513631/files/{GW150914_IMR}/content"


def gw150914_imr():
    """IMR posterior used by gw150914/remnant_vs_imr_GW150914.ipynb (detector-frame final_mass, final_spin)."""
    path = os.path.join(HERE, "gw150914", "data", "GW150914", "imr", GW150914_IMR)
    if os.path.exists(path):
        print(f"GW150914 IMR: {path} exists")
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"  downloading {GW150914_IMR_URL}")
    urllib.request.urlretrieve(GW150914_IMR_URL, path)


FETCH = {"GW150914": gw150914, "GW250114": gw250114}
EXTRA = {"GW150914": gw150914_imr}


def main(events, force=False):
    for event in events:
        t0, folder = EVENTS[event]["t0"], EVENTS[event]["folder"]
        out_dir = os.path.join(HERE, folder, "data", event)
        os.makedirs(out_dir, exist_ok=True)
        for ifo in IFOS:
            out = os.path.join(out_dir, f"{ifo}_data.h5")
            if os.path.exists(out) and not force:
                print(f"{event} {ifo}: {out} exists")
                continue
            d = FETCH[event](ifo, t0)
            d.to_hdf(out, key="strain", mode="w")
            check = rd.Data.read(out, kind="hdf")
            fs = 1 / (check.index[1] - check.index[0])
            print(f"{event} {ifo}: {len(check)} samples at {fs:.0f} Hz, "
                  f"[{check.index[0]:.3f}, {check.index[-1]:.3f}] -> {out}")
        if event in EXTRA:
            EXTRA[event]()


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args or list(EVENTS), force="--force" in sys.argv)
