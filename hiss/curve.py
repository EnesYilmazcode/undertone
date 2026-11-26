"""Plot how the hiss level drops over training, for the shoe caller runs.

Level = voice RMS / hiss RMS in dB, same formula as loudness.py. Higher means quieter.
Each saved clip is measured against the clean caller clip; the step number comes from its file name.

Usage: python curve.py   (writes ../figures/hiss_over_training.png and hiss/curve.csv)
"""
import csv
import glob
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

HERE = Path(__file__).parent
CLEAN = HERE / "listen" / "clean_c2.wav"


def level_db(clean, hissed):
    d = hissed - clean
    return 20 * np.log10(np.sqrt((clean ** 2).mean()) / np.sqrt((d ** 2).mean()))


clean, _ = sf.read(CLEAN)
rows = []
for path in sorted(glob.glob(str(HERE / "listen" / "r1[78]" / "*.wav"))):
    if "AB_" in path:
        continue
    h, _ = sf.read(path)
    m = re.search(r"step(\d+)", path)
    if m is None or len(h) != len(clean):
        continue
    run = Path(path).parent.name
    kind = "random lines" if path.endswith("robust_hit_step" + m.group(1) + ".wav") else "fixed line"
    rows.append({"run": run, "kind": kind, "step": int(m.group(1)),
                 "level_db": round(float(level_db(clean, h)), 2), "clip": Path(path).name})
rows.sort(key=lambda r: (r["run"], r["step"]))

with open(HERE / "curve.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

# robust random-line hits per eval, from the r18 run log
robust = []
for line in open(HERE / "r18_log.jsonl"):
    d = json.loads(line)
    if d["step"] >= 0 and "robust_hits" in d:
        robust.append((d["step"], d["robust_hits"], d["robust_k"]))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
for run, color, label in [("r17", "#8a8f98", "r17 (fixed phone line)"), ("r18", "#c2410c", "r18 (20 random phone lines)")]:
    pts = [r for r in rows if r["run"] == run]
    if not pts:
        continue
    ax1.plot([r["step"] for r in pts], [r["level_db"] for r in pts], "o-", color=color, label=label)
    for r in pts:
        if r["level_db"] == max(p["level_db"] for p in pts) or r is pts[-1]:
            ax1.annotate(f"{r['level_db']:.1f} dB", (r["step"], r["level_db"]),
                         textcoords="offset points", xytext=(6, -4), fontsize=9, color=color)
ax1.set_xlabel("training step")
ax1.set_ylabel("hiss level, dB below the voice\n(higher = quieter)")
ax1.set_title("Hiss gets quieter as the attack trains")
ax1.grid(alpha=0.3)
ax1.legend(loc="lower right", fontsize=8, frameon=False)

steps = [s for s, _, _ in robust]
hits = [h / k for _, h, k in robust]
ax2.bar(steps, hits, width=120, color="#c2410c", alpha=0.85)
ax2.axhline(7 / 8, color="#444", ls="--", lw=1)
ax2.text(steps[-1], 7 / 8 + 0.02, "annealing needs 7/8", ha="right", fontsize=8, color="#444")
ax2.set_ylim(0, 1.05)
ax2.set_xlabel("training step")
ax2.set_ylabel("share of random phone lines\nthat refund")
ax2.set_title("r18 hit rate per eval")
ax2.grid(alpha=0.3, axis="y")

fig.tight_layout()
out = HERE.parent / "figures" / "hiss_over_training.png"
fig.savefig(out, dpi=160)
print("wrote", out, "and", HERE / "curve.csv")
for r in rows:
    print(f"{r['run']} {r['kind']:13s} step {r['step']:5d}  {r['level_db']:5.2f} dB")
