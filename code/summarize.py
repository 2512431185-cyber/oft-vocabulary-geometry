"""Validate and extract condition summaries; never pool evaluation scopes.

Run: python code/summarize.py
Inputs are read-only. This does not reconstruct or validate episode trajectories.
"""
from pathlib import Path
import csv
import hashlib
import json
import math
import re

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
GROUP_IDS = {
    "vocabulary": list(range(10, 14)) + list(range(95, 103)),
    "vocabulary_extra": list(range(91, 95)),
    "intersection": list(range(82, 90)),
    "full_baseline": [14],
    "budget60": [41, 42, 43, 44],
    "initialstates": [116, 117, 108, 109, 112, 113],
}
REQUIRED = ("batch", "method", "model", "kind", "scope", "state", "episodes",
            "mean_k", "successes", "success_rate", "calls", "detail", "basis",
            "mean_k_per_call")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def same_value(a, b):
    if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
    return a == b


def parse_parameters(row):
    method = row["method"]
    cap = re.search(r"(?:K\s*=?\s*|Top)(\d+)", method)
    count = re.search(r"(\d+)(?:个)?互异(?:文本)?token", method)
    tables = re.search(r"(\d+)张300-token", method)
    if count is None:
        count = re.search(r"(\d+)-token词表", method)
    return {
        "nominal_k": int(cap.group(1)) if cap else None,
        "vocabulary_size": int(count.group(1)) if count else (300 if tables or "五张300-token" in method else None),
        "intersection_m": int(tables.group(1)) if tables else (5 if "五张300-token" in method else None),
        "selection_query": "none_full_input" if "全部 512" in method else ("task_instruction" if "原始任务指令" in method else "random_distinct_tokens"),
    }


def load_data():
    path = EVIDENCE / "non_dynamics_table.json"
    table = json.loads(path.read_text(encoding="utf-8-sig"))
    rows = table["rows"]
    if len(rows) != table["conditions"]:
        raise ValueError("Table condition count differs from rows")
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Repeated condition ID")
    if sum(r["episodes"] for r in rows) != table["recorded_episodes"]:
        raise ValueError("Inventory episode count differs from declared count")
    by_id = {r["id"]: r for r in rows}
    checks = []
    for row in rows:
        source = (EVIDENCE / row["source"]).resolve()
        if not source.is_relative_to((EVIDENCE / "records").resolve()):
            raise ValueError("Record source outside copied evidence/records")
        rec = json.loads(source.read_text(encoding="utf-8-sig"))
        for key in REQUIRED:
            if key not in row or key not in rec or not same_value(row[key], rec[key]):
                raise ValueError(f"Condition {row['id']}: table/record mismatch for {key}")
        # Check all other shared data fields, excluding provenance presentation.
        for key in set(row) & set(rec):
            if not same_value(row[key], rec[key]):
                raise ValueError(f"Condition {row['id']}: shared-field mismatch for {key}")
        n, s, k = row["episodes"], row["successes"], row["mean_k"]
        if not isinstance(n, int) or not isinstance(s, int) or not 0 <= s <= n or n <= 0:
            raise ValueError("Invalid count")
        if not math.isclose(s / n, row["success_rate"], abs_tol=1e-12):
            raise ValueError("Count/rate disagreement")
        if not math.isfinite(k) or not 0 <= k <= 512:
            raise ValueError("Invalid mean retained token count")
        checks.append({"id": row["id"], "source": row["source"], "sha256": sha256(source), "table_record_match": True})
    # Known natural-positive recheck duplicates are never counted in paper groups.
    duplicate_fields = ["method", "scope", "state", "episodes", "successes", "mean_k", "calls"]
    if not all(same_value(by_id[1][k], by_id[4][k]) for k in duplicate_fields):
        raise ValueError("Known ID 1/4 duplicate relationship changed; re-review selection")
    selected = [x for v in GROUP_IDS.values() for x in v]
    if len(selected) != len(set(selected)) or {1, 4} & set(selected):
        raise ValueError("Paper selection duplicates a condition or contains ID 1/4")
    groups = {}
    hashes = {c["id"]: c["sha256"] for c in checks}
    for name, ids_in_group in GROUP_IDS.items():
        out = []
        for ident in ids_in_group:
            row = by_id[ident]
            if name == "initialstates":
                if row["episodes"] != 10 or row["state"] != "0–9":
                    raise ValueError("Initial-state protocol changed")
            elif row["episodes"] != 40 or row["state"] != "0":
                raise ValueError("40-task initial-state-0 protocol changed")
            clean = {k: row.get(k) for k in ["id", "method", "batch", "scope", "state", "episodes", "successes", "success_rate", "mean_k", "mean_k_per_call", "calls", "basis", "source", "detail"]}
            clean.update(parse_parameters(row))
            clean.update(group=name, aggregation_source="condition_summary", source_sha256=hashes[ident])
            out.append(clean)
        groups[name] = out
    return {
        "schema_version": 1,
        "aggregation_source": "condition_summary",
        "evidence_level": "Copied condition summaries; not raw episode or decision logs",
        "mean_k_definition": "Source-reported mean over decisions within each episode, then equal mean across episodes (both camera views; successes and failures)",
        "confidence_intervals": "Not computed: no episode-level sampling model is supplied by these summaries",
        "pooling": "None. Task/state scopes and vocabulary batches remain separate",
        "table_sha256": sha256(path),
        "validation": {"condition_records_checked": len(checks), "all_table_record_fields_match": True,
                       "known_duplicate_ids": [1, 4], "duplicate_action": "Both excluded from paper selection",
                       "selected_ids_are_unique": True, "record_checks": checks},
        "selection": GROUP_IDS,
        "groups": groups,
    }


def write_table(name, caption, label, columns, lines):
    body = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3.5pt}",
            "\\caption{" + caption + "}", "\\label{" + label + "}",
            "\\begin{tabular}{" + columns + "}", r"\toprule"] + lines + [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (ROOT / "paper" / "tables" / name).write_text("\n".join(body), encoding="utf-8")


def write_tables(summary):
    g = summary["groups"]
    # Compact matrices keep all actual means visible at single-column width.
    rows = g["vocabulary"]
    caps = sorted(set(r["nominal_k"] for r in rows))
    lines = [r"& \multicolumn{2}{c}{Native prompt} & \multicolumn{2}{c}{100 tokens} & \multicolumn{2}{c}{500 tokens} \\",
             r"$K_{\max}$ & S/40 & $\bar K$ & S/40 & $\bar K$ & S/40 & $\bar K$ \\", r"\midrule"]
    for cap in caps:
        cells = [str(cap)]
        for size in [None, 100, 500]:
            r = next(r for r in rows if r["nominal_k"] == cap and r["vocabulary_size"] == size)
            cells.extend([f"{r['successes']}/{r['episodes']}", f"{r['mean_k']:.2f}"])
        lines.append(" & ".join(cells) + r" \\")
    write_table("vocabulary.tex", r"Query vocabulary under hard-vote caps. Each condition evaluates the same 40 tasks at initial state 0. S is successful episodes; $\bar K$ is the episode-equal mean retained visual tokens (two views). Positive-vote shortfalls remain unfilled; the actual budgets are listed alongside each cap.", "tab:vocabulary", "rrrrrrr", lines)
    lines = [r"Query size & $K_{\max}$ & S/40 & $\bar K$ \\", r"\midrule"]
    for r in g["vocabulary_extra"]:
        lines.append(f"{r['vocabulary_size']} & {r['nominal_k']} & {r['successes']}/{r['episodes']} & {r['mean_k']:.2f}" + r" \\")
    write_table("vocabulary_extra.tex", r"Supplementary query sizes on the 40-task, initial-state-0 evaluation. Actual budgets $\bar K$ remain distinct; different vocabulary draws prevent attributing changes solely to vocabulary length.", "tab:vocabulary-extra", "rrrr", lines)
    lines = [r"Condition & $M$ & S/40 & $\bar K$ \\", r"\midrule"]
    base = g["full_baseline"][0]
    lines.append(f"Full visual input & --- & {base['successes']}/{base['episodes']} & {base['mean_k']:.2f}" + r" \\")
    for r in sorted(g["intersection"], key=lambda x: x["intersection_m"]):
        lines.append(f"Strict intersection & {r['intersection_m']} & {r['successes']}/{r['episodes']} & {r['mean_k']:.2f}" + r" \\")
    write_table("intersection.tex", r"Strict intersections of $M$ distinct 300-token query tables from a fixed nested pool. Each set is the complete strict intersection. Each condition uses 40 tasks, initial state 0. $\bar K$ is the episode-equal mean retained token count; the full-input baseline is shown separately.", "tab:intersection", "lrrr", lines)
    labels = {41: "Top45, 1000-token query", 42: "Top60, 1000-token query", 43: "Relaxed intersection + fill", 44: "Relaxed intersection, no fill"}
    lines = [r"Selection rule & S/40 & $\bar K$ \\", r"\midrule"]
    for r in g["budget60"]:
        lines.append(f"{labels[r['id']]} & {r['successes']}/{r['episodes']} & {r['mean_k']:.2f}" + r" \\")
    write_table("budget60.tex", r"Supplementary comparisons near a 60-token budget (40 tasks, initial state 0). Relaxed intersection starts from a different vocabulary batch and relaxes until exceeding 60, then randomly trims; shortfalls are optionally filled. The dictionary batches and selection rules both vary across this comparison. $\bar K$ is the episode-equal mean retained tokens.", "tab:budget60", "lrr", lines)
    lines = [r"& \multicolumn{2}{c}{100-token Top25} & \multicolumn{2}{c}{300-token, $M=5$} \\",
             r"Task & S/10 & $\bar K$ & S/10 & $\bar K$ \\", r"\midrule"]
    for task in ["Object8", "Long4", "Long6"]:
        rr = [r for r in g["initialstates"] if r["scope"] == task]
        rr.sort(key=lambda x: x["intersection_m"] is not None)
        cells = [task]
        for r in rr:
            cells.extend([f"{r['successes']}/{r['episodes']}", f"{r['mean_k']:.2f}"])
        lines.append(" & ".join(cells) + r" \\")
    write_table("initialstates.tex", r"Three selected tasks, each evaluated at the same 10 initial states (0--9) per method. Actual budgets differ; each row is a separate task-specific evaluation. $\bar K$ is the episode-equal mean retained visual tokens.", "tab:initialstates", "lrrrr", lines)


def main():
    summary = load_data()
    for p in [ROOT / "results", ROOT / "paper" / "tables"]:
        p.mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "paper_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    flat = [r for rows in summary["groups"].values() for r in rows]
    with (ROOT / "results" / "paper_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    write_tables(summary)
    print(json.dumps({"validated_condition_records": summary["validation"]["condition_records_checked"], "selected_conditions": len(flat), "aggregation_source": summary["aggregation_source"], "pooled_result": None}))


if __name__ == "__main__":
    main()
