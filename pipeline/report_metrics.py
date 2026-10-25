"""
report_metrics.py
-----------------
Turn one or more models/metrics_*.json files into a readable Markdown report
(per-class table + a backbone comparison). Re-run this after every training run
to refresh RESULTS.md — e.g. after you train the effnet_b0 baseline, it will
appear next to DINOv2 automatically.

No heavy deps (pure stdlib) so it runs anywhere, instantly.

Usage:
    python report_metrics.py --models-dir models --out models/RESULTS.md
"""

import argparse
import json
from pathlib import Path


def per_class_table(report: dict) -> str:
    rows = [(k, v["precision"], v["recall"], v["f1-score"], int(v["support"]))
            for k, v in report.items()
            if k not in ("accuracy", "macro avg", "weighted avg")]
    rows.sort(key=lambda r: r[3])  # weakest F1 first
    out = ["| Class | Precision | Recall | F1 | Support |",
           "|---|---|---|---|---|"]
    for k, p, r, f, s in rows:
        out.append(f"| {k} | {p:.3f} | {r:.3f} | {f:.3f} | {s} |")
    return "\n".join(out), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--out", default="models/RESULTS.md")
    args = ap.parse_args()

    md = Path(args.models_dir)
    files = sorted(md.glob("metrics_*.json"))
    if not files:
        raise SystemExit(f"No metrics_*.json in {md.resolve()}")

    parts = ["# Results\n"]
    summary = [("Backbone", "Classes", "Accuracy", "Macro-F1", "best_C")]
    per_class_blocks = []

    for fp in files:
        d = json.loads(fp.read_text())
        summary.append((d["backbone"], str(d["n_classes"]),
                        f"{d['test_accuracy']:.4f}", f"{d['test_macro_f1']:.4f}",
                        str(d.get("best_C", "-"))))
        table, rows = per_class_table(d["report"])
        weakest = ", ".join(f"{k} ({f:.2f})" for k, _, _, f, _ in rows[:4])
        strongest = ", ".join(f"{k} ({f:.2f})" for k, _, _, f, _ in rows[-4:])
        per_class_blocks.append(
            f"## {d['backbone']} — per class\n\n{table}\n\n"
            f"- Weakest: {weakest}\n- Strongest: {strongest}\n")

    # comparison table
    parts.append("## Backbone comparison\n")
    parts.append("| " + " | ".join(summary[0]) + " |")
    parts.append("|" + "---|" * len(summary[0]))
    for row in summary[1:]:
        parts.append("| " + " | ".join(row) + " |")
    parts.append("")
    parts.extend(per_class_blocks)

    text = "\n".join(parts)
    Path(args.out).write_text(text)
    print(text)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
