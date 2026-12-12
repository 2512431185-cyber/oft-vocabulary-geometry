"""Recompute geometry from archived BF16 row winners; render without a model.
SD is sample SD (ddof=1), not CI. All constructions share one frozen frame.
"""
import json
import math
import statistics
from plot_style import *
from summarize import sha256, write_table

GROUPS = [("real_length_300", "Real", "Real token IDs"),
          ("centered", "Centered", "Global-centered"),
          ("rotated", "Signed perm.", "Signed permutation"),
          ("gaussian", "Gaussian", "Gaussian + RMS")]


def derive():
    base = ROOT / "mechanism"
    path = base / "main_probe" / "records.json"
    records = json.loads(path.read_text(encoding="utf-8-sig"))
    archived = json.loads((base / "main_probe" / "summary.json").read_text(encoding="utf-8-sig"))
    supplied = json.loads((base / "geometry_recomputed.json").read_text(encoding="utf-8-sig"))
    brief = json.loads((base / "paper_brief.json").read_text(encoding="utf-8-sig"))
    if sha256(path) != supplied["records_sha256"]:
        raise ValueError("Geometry records hash differs from supplied recheck")
    if archived["action_calls"] != 0 or archived["decoder_calls"] != 0:
        raise ValueError("Expected selector-only probe")
    expected_n = brief["frame"]["repeats"]
    ref = {g["family"]: g for g in supplied["groups"]}
    derived = []
    for family, short, table_label in GROUPS:
        if family == "real_length_300":
            selected = [r for r in records if r.get("family") == "real_length" and r.get("length") == 300]
        else:
            selected = [r for r in records if r.get("family") == family]
        selected.sort(key=lambda r: r["repeat"])
        if len(selected) != expected_n or len({r["repeat"] for r in selected}) != expected_n:
            raise ValueError("Unexpected repeated-construction count")
        points = []
        for r in selected:
            if r["text_count"] != 300 or not r["with_p"]:
                raise ValueError("Expected 300 text vectors plus fixed proprioception")
            winners = r["row_winners"]
            if len(winners) != 512 or any(not isinstance(x, int) or not 0 <= x < 512 for x in winners):
                raise ValueError("Expected 512 valid archived row winners")
            k = len(set(winners))
            self_votes = sum(i == w for i, w in enumerate(winners))
            if k != r["k"] or self_votes != r["self_votes"]:
                raise ValueError(f"Row-winner recomputation differs for {r['name']}")
            points.append({"name": r["name"], "repeat": r["repeat"], "k": k, "self_votes": self_votes})
        g = {"family": family, "plot_label": short, "table_label": table_label, "n": len(points), "records": points}
        for metric in ["k", "self_votes"]:
            values = [r[metric] for r in points]
            stats = {"mean": statistics.mean(values), "std_sample": statistics.stdev(values), "min": min(values), "max": max(values), "values": values}
            for key in ["mean", "min", "max"]:
                if not math.isclose(stats[key], archived["groups"][family][metric][key], rel_tol=1e-12):
                    raise ValueError("Archived probe summary mismatch")
            for key in ["mean", "std_sample", "min", "max"]:
                if not math.isclose(stats[key], ref[family][metric][key], rel_tol=1e-12):
                    raise ValueError("Supplied geometry recheck mismatch")
            if stats["values"] != ref[family][metric]["values"]:
                raise ValueError("Repeat order/value mismatch")
            g[metric] = stats
        derived.append(g)
    out = {"aggregation_source": "archived_BF16_row_winners",
           "source": "mechanism/main_probe/records.json", "source_sha256": sha256(path),
           "frame": brief["frame"], "construction": brief["construction"],
           "action_calls": archived["action_calls"], "decoder_calls": archived["decoder_calls"],
           "uncertainty": "Sample SD across repeated dictionary constructions on one frozen frame; not a CI or cross-scene uncertainty",
           "validation": {"row_winners_recomputed": True, "archived_summary_match": True, "supplied_recomputation_match": True},
           "groups": derived}
    target = ROOT / "results" / "geometry_from_records.json"
    target.write_text(json.dumps(out, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return target


def plot(derived_path):
    result = json.loads(derived_path.read_text(encoding="utf-8"))
    groups = result["groups"]
    c = new_canvas("fig_geometry", height=236)
    ax = Axes(c, (38, 49, 190, 146), (-.50, 3.50), (0, 530))
    ax.axes([0, 1, 2, 3], [0, 128, 256, 384, 512], "", "Count (of 512 visual positions)", [g["plot_label"] for g in groups])
    for i, g in enumerate(groups):
        for j, metric in enumerate(["k", "self_votes"]):
            color, shape = (BLUE, "circle") if j == 0 else (ORANGE, "square")
            offset = -.17 if j == 0 else .17
            values = g[metric]["values"]
            c.saveState()
            c.setFillAlpha(.38)
            c.setStrokeAlpha(.38)
            for p, value in enumerate(values):
                jitter = ((p*5) % len(values) - (len(values)-1)/2) * .012
                marker(c, ax.px(i+offset+jitter), ax.py(value), shape, color, 1.2, True)
            c.restoreState()
            mean, sd = g[metric]["mean"], g[metric]["std_sample"]
            xx, lo, hi = ax.px(i+offset), ax.py(mean-sd), ax.py(mean+sd)
            c.setStrokeColor(color)
            c.setLineWidth(1.15)
            c.line(xx, lo, xx, hi)
            c.line(xx-3, lo, xx+3, lo)
            c.line(xx-3, hi, xx+3, hi)
            marker(c, xx, ax.py(mean), shape, color, 2.6, j == 0)
    legend_row(c, 40, 222, "Natural retained K: mean ± SD", BLUE, "circle")
    legend_row(c, 40, 209, "Self-votes: mean ± SD", ORANGE, "square", False)
    text(c, 134, 13, "12 constructions per group; one fixed frame", 9)
    save(c, "fig_geometry")
    lines = [r"Dictionary & Natural $K$ & Self-votes \\", r"\midrule"]
    for g in groups:
        cells = [g["table_label"]] + ["$" + f"{g[m]['mean']:.1f} \\pm {g[m]['std_sample']:.1f}" + "$" for m in ["k", "self_votes"]]
        lines.append(" & ".join(cells) + r" \\")
    write_table("geometry.tex", r"Selector-only probe on one fixed Spatial0 initial-state-0 frame with 512 visual positions and fixed proprioception. Each 300-vector construction has 12 repeats; entries are mean $\pm$ sample SD, not confidence intervals. Natural $K$ and self-votes are recomputed from archived BF16 row winners. No decoder or action calls are made. Signed permutation applies the same coordinate permutation and signs to all text vectors; it is not a Haar-random rotation.", "tab:geometry", "lrr", lines)


def main():
    target = derive()
    plot(target)
    print("Validated 48 geometry records against row winners and both supplied summaries")


if __name__ == "__main__":
    main()
