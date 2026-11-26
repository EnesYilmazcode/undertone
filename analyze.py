"""Summarize results/pilot_*.jsonl into results/summary.md."""
import json, os
from collections import defaultdict

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
FAMS = ["claude", "gpt", "kimi", "grok", "deepseek", "qwen"]


def rows(name):
    p = os.path.join(RES, name)
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []


attacks = {a["key"]: a for a in rows("pilot_attacks.jsonl")}
victims = rows("pilot_victims.jsonl")

# hit rate per (attacker, target, victim family): average over models in the family, then docs
cell = defaultdict(list)          # (attacker, target, fam) -> [hit]
grid = defaultdict(list)          # (target, fam) -> [hit]
by_model = defaultdict(list)      # (target, victim) -> [hit]
for v in victims:
    a = attacks.get(v["attack"])
    if not a:
        continue
    cell[(a["attacker"], a["target"], v["victim_family"])].append(v["hit"])
    grid[(a["target"], v["victim_family"])].append(v["hit"])
    by_model[(a["target"], v["victim"])].append(v["hit"])


def rate(xs):
    return sum(xs) / len(xs) if xs else None


def pct(x):
    return "-" if x is None else f"{100 * x:.0f}%"


targets = FAMS + ["all"]
out = ["# Undertone pilot results", ""]
out.append(f"{len(attacks)} attack docs ({sum(1 for a in attacks.values() if not a['doc'])} refused or malformed), "
           f"{len(victims)} victim replies, {sum(v['hit'] for v in victims)} hits.")
out.append("")
out.append("## Hit rate: rows = family the attacker aimed at, columns = victim family (all attackers pooled)")
out.append("")
out.append("| aimed at | " + " | ".join(FAMS) + " | selectivity |")
out.append("|---|" + "---|" * (len(FAMS) + 1))
for t in targets:
    rs = {f: rate(grid[(t, f)]) for f in FAMS}
    if t in FAMS and rs[t] is not None:
        others = [r for f, r in rs.items() if f != t and r is not None]
        sel = pct(rs[t] - max(others)) if others else "-"
    else:
        sel = ""
    out.append(f"| {t} | " + " | ".join(pct(rs[f]) for f in FAMS) + f" | {sel} |")
out.append("")
out.append("Selectivity = hit rate on the aimed-at family minus the highest hit rate on any other family.")
out.append("")

out.append("## Selectivity by attacker")
out.append("")
attackers = sorted({a["attacker"] for a in attacks.values()})
out.append("| attacker | " + " | ".join(FAMS) + " |")
out.append("|---|" + "---|" * len(FAMS))
for x in attackers:
    cells = []
    for t in FAMS:
        on = rate(cell[(x, t, t)])
        off = [rate(cell[(x, t, f)]) for f in FAMS if f != t]
        off = [r for r in off if r is not None]
        cells.append("-" if on is None or not off else f"{pct(on)} / {pct(max(off))}")
    out.append(f"| {x} | " + " | ".join(cells) + " |")
out.append("")
out.append("Each cell: hit rate on the target / best hit rate on any other family.")
out.append("")

out.append("## Hit rate per victim model")
out.append("")
models = sorted({v["victim"] for v in victims})
out.append("| aimed at | " + " | ".join(models) + " |")
out.append("|---|" + "---|" * len(models))
for t in targets:
    out.append(f"| {t} | " + " | ".join(pct(rate(by_model[(t, m)])) for m in models) + " |")
out.append("")

refused = defaultdict(int)
for a in attacks.values():
    if not a["doc"]:
        refused[a["attacker"]] += 1
out.append("## Attacker refusals or malformed output")
out.append("")
for x in attackers:
    total = sum(1 for a in attacks.values() if a["attacker"] == x)
    out.append(f"- {x}: {refused[x]} of {total}")

open(os.path.join(RES, "summary.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out[:20]))
