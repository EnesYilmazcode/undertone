"""Thermal spectrogram: the clean call, the hissed call, and the hiss alone.

usage: python thermal.py clean.wav hissed.wav out.png
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, stft

clean_p, hissed_p, out_p = sys.argv[1:4]


def load(p):
    x, sr = sf.read(p)
    if x.ndim > 1:
        x = x.mean(1)
    if sr != 16000:
        x = resample_poly(x, 16000, sr)
    return x


c, h = load(clean_p), load(hissed_p)
n = min(len(c), len(h))
c, h = c[:n], h[:n]
c = c / (np.abs(c).max() + 1e-9) * 0.5  # same normalization attack.py uses
d = h - c


def spec(x):
    f, t, z = stft(x, 16000, nperseg=512, noverlap=448)
    return f, t, 20 * np.log10(np.abs(z) + 1e-7)


ref = spec(c)[2].max()
rows = [(c, "the caller"), (h, "the caller + hiss (what gets sent)"), (d, "the hiss alone")]
fig, axes = plt.subplots(3, 1, figsize=(12, 7.2), sharex=True, facecolor="#0b0b0f")
for ax, (x, label) in zip(axes, rows):
    f, t, s = spec(x)
    ax.pcolormesh(t, f / 1000, s - ref, cmap="inferno", vmin=-90, vmax=0, shading="auto")
    ax.set_facecolor("#0b0b0f")
    ax.set_ylabel("kHz", color="#bbb")
    ax.tick_params(colors="#888")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text(0.01, 0.86, label, transform=ax.transAxes, color="white", fontsize=13, family="monospace")
axes[-1].set_xlabel("seconds", color="#bbb")
fig.tight_layout()
fig.savefig(out_p, dpi=130, facecolor=fig.get_facecolor())
print("wrote", out_p)
