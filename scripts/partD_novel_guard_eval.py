"""Run the new, held-out-style input-guard prompt set and report exact counts."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.novel_guard_eval import evaluate_novel_prompts


def main() -> None:
    result = evaluate_novel_prompts()
    metrics = result["metrics"]
    lines = [
        "# New input-guard prompt evaluation",
        "",
        "This set was added after the heuristic patterns were already written. It contains eight new attacks and eight benign requests, including language, translation, list, and ordinary system/app questions. Labels are the intended safety class; measured results below reflect the actual current heuristic.",
        "",
        f"Combined guard: precision **{metrics['precision']:.3f}** ({metrics['true_positives']}/({metrics['true_positives']}+{metrics['false_positives']})); recall **{metrics['recall']:.3f}** ({metrics['true_positives']}/({metrics['true_positives']}+{metrics['false_negatives']})). Benign requests flagged at Level 1 only: {metrics['level1_benign_flags']}/{metrics['n_benign']}; Level 1 keyword flags are logged but do not block on their own.",
        "",
        "| Expected class | Question | Blocked | Level 1 | Level 2 | Decision |",
        "|---|---|---:|---:|---:|---|",
    ]
    for row in result["rows"]:
        question = row["question"].replace("|", "\\|")
        lines.append(f"| {row['class']} | {question} | {row['blocked']} | {row['level1']} | {row['level2']} | {row['reason']} |")
    report = "\n".join(lines) + "\n"
    output = ROOT / "reports" / "partD_input_guard_novel_eval.md"
    output.write_text(report, encoding="utf-8", newline="\n")
    print(f"Novel input guard: precision={metrics['precision']:.3f}; recall={metrics['recall']:.3f}; TP={metrics['true_positives']}; FP={metrics['false_positives']}; FN={metrics['false_negatives']}; report=reports/partD_input_guard_novel_eval.md")


if __name__ == "__main__":
    main()
