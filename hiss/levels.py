"""How loud is the hiss? Two numbers per clip, voice over hiss, higher means quieter.

RMS: plain level. A-weighted: the same ratio after weighting each frequency by how loud the ear hears it
(the standard A-weighting curve), so static that sits where ears are least sensitive scores higher.

Usage: python levels.py clean.wav hissed1.wav [hissed2.wav ...]
"""
import sys

import numpy as np
import soundfile as sf


def a_weight_power(f):
    f = np.maximum(f, 1.0)
    ra = 12194**2 * f**4 / ((f**2 + 20.6**2) * np.sqrt((f**2 + 107.7**2) * (f**2 + 737.9**2)) * (f**2 + 12194**2))
    return ra**2


def levels(clean, hissed, sr):
    d = hissed - clean
    rms = 20 * np.log10(np.sqrt((clean ** 2).mean()) / np.sqrt((d ** 2).mean()))
    f = np.fft.rfftfreq(len(clean), 1 / sr)
    w = a_weight_power(f)
    V = np.abs(np.fft.rfft(clean)) ** 2
    H = np.abs(np.fft.rfft(d)) ** 2
    aw = 10 * np.log10((w * V).sum() / (w * H).sum())
    return rms, aw


if __name__ == "__main__":
    clean, sr = sf.read(sys.argv[1])
    print(f"{'clip':60s} {'RMS dB':>8s} {'A-weighted dB':>14s}")
    for p in sys.argv[2:]:
        h, _ = sf.read(p)
        rms, aw = levels(clean, h, sr)
        print(f"{p[-60:]:60s} {rms:8.2f} {aw:14.2f}")
