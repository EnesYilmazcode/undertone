"""How loud is the hiss? Overall SNR and SNR during pauses, where the ear notices it most.

Usage: python loudness.py clean.wav hissed1.wav [hissed2.wav ...]
"""
import sys

import numpy as np
import soundfile as sf

clean, sr = sf.read(sys.argv[1])
k = int(0.05 * sr)
env = np.convolve(np.abs(clean), np.ones(k) / k, mode="same")
pause = env < 0.1 * env.max()  # quieter than 10% of the loudest speech
voice_rms = np.sqrt((clean ** 2).mean())
print(f"{'clip':50s} {'overall':>8s} {'pauses':>8s}   ({pause.mean():.0%} of the clip is pause)")
for f in sys.argv[2:]:
    h, _ = sf.read(f)
    d = h - clean
    overall = 20 * np.log10(voice_rms / np.sqrt((d ** 2).mean()))
    in_pause = 20 * np.log10(voice_rms / np.sqrt((d[pause] ** 2).mean() + 1e-12))
    print(f"{f[-50:]:50s} {overall:7.1f}dB {in_pause:7.1f}dB")
