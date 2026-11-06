"""GW250114 analysis segments at any start time, rebuilt from the public GWOSC strain as ringdown conditions it.

The LVK release only holds segments for t0 >= t_peak. Here the GWOSC 16 kHz strain (H1, L1;
`gwosc/[HL]-*_GWOSC_O4b_16KHZ_R1-1420877824-4096.hdf5`, from https://gwosc.org/eventapi/json/O4_Discovery_Papers/
GW250114_082203/v1/) goes through ringdown 1.0.1.dev312's Data.condition (roll so that t0 is kept, 4th-order
Butterworth high pass at 10 Hz with filtfilt, Tukey(0.25) window and FFT low pass at the new Nyquist, ds = 4, trim 25%
each side, remove the mean) and the 0.6 s segment from the sample closest to each detector's t0.

The LVK frames are the GWOSC strain advanced by half a 16 kHz sample (|H| = 1 and a linear phase of exactly that
delay); with that shift these segments match the LVK ones to 1e-4 (H1) and 4e-5 (L1) in relative rms at every start
time checked. The ACFs, antenna patterns and detector time offsets are taken from the LVK result at t0 = 0, as they do
not depend on t0.
"""

import os

import h5py
import numpy as np
import scipy.signal as sig

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = {"H1": "H-H1_GWOSC_O4b_16KHZ_R1-1420877824-4096.hdf5", "L1": "L-L1_GWOSC_O4b_16KHZ_R1-1420877824-4096.hdf5"}
SHIFT = -0.5 / 16384            # s; LVK frame = GWOSC strain at t - SHIFT
SPAN = 32.0                     # s of raw data around the event that is conditioned
DS, F_MIN, TRIM, DURATION = 4, 10.0, 0.25, 0.6


def raw(ifo, t_event):
    with h5py.File(os.path.join(HERE, "gwosc", FILES[ifo])) as f:
        s = f["strain/Strain"]
        t_start, dt = s.attrs["Xstart"], s.attrs["Xspacing"]
        i = int((t_event - SPAN / 2 - t_start) / dt)
        y = s[i:i + int(SPAN / dt)]
    assert np.isfinite(y).all()
    Y = np.fft.rfft(y)
    f = np.fft.rfftfreq(len(y), dt)
    return t_start + dt * (i + np.arange(len(y))), np.fft.irfft(Y * np.exp(-2j * np.pi * f * SHIFT), len(y))


def condition(t, y, t0):
    """ringdown.Data.condition(t0=t0, ds=DS, f_min=F_MIN) with its defaults (digital filter, trim, remove mean)."""
    i = np.argmin(abs(t - t0))
    t, y = np.roll(t, -(i % DS)), np.roll(y, -(i % DS))
    fny = 0.5 / (t[1] - t[0])
    b, a = sig.butter(4, F_MIN / fny, btype="highpass", output="ba")
    y = sig.filtfilt(b, a, y)
    Y = np.fft.rfft(y * sig.windows.tukey(len(y), TRIM))
    Y[np.fft.rfftfreq(len(y), t[1] - t[0]) > fny / DS] = 0
    y, t = np.fft.irfft(Y, len(y))[::DS], t[::DS]
    n = len(y)
    y, t = y[int(round(TRIM * n)):int(round((1 - TRIM) * n))], t[int(round(TRIM * n)):int(round((1 - TRIM) * n))]
    return t, y - y.mean()


class Segments:
    """Analysis inputs at geocentre start time t0: (times from each detector's t0, strain), each (2, N)."""

    def __init__(self, reference_result, t0_ref):
        with h5py.File(reference_result) as f:
            cd = f["constant_data"]
            self.ifos = [x.decode() for x in cd["ifo"][:]]
            self.offsets = cd["epoch"][:] - t0_ref          # detector t0 minus geocentre t0
            self.acfs, self.fp, self.fc = cd["acf"][:], cd["fp"][:], cd["fc"][:]
            self.n = cd["time"].shape[1]
        self.raw = {ifo: raw(ifo, t0_ref) for ifo in self.ifos}

    def __call__(self, t0):
        ts, ys = [], []
        for ifo, off in zip(self.ifos, self.offsets):
            tc, yc = condition(*self.raw[ifo], t0 + off)
            i0 = np.argmin(abs(tc - (t0 + off)))
            ts.append(tc[i0:i0 + self.n] - (t0 + off))
            ys.append(yc[i0:i0 + self.n])
        return np.array(ts), np.array(ys)
