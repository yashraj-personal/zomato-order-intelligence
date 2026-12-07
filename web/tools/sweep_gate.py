"""Choose the Vercel support similarity gate from the fixed golden/OOS set."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    policies = json.loads((ROOT / "data" / "help_center.json").read_text(encoding="utf-8"))
    golden = json.loads((ROOT / "data" / "golden_set.json").read_text(encoding="utf-8"))
    out_of_scope = json.loads((ROOT / "data" / "oos_questions.json").read_text(encoding="utf-8"))
    texts = [f"{row['doc_id']}: {row['text']}" for row in policies]
    questions = [row["question"] for row in golden + out_of_scope]
    vectorizer = TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b[a-z0-9]+\b", norm="l2")
    document_vectors = vectorizer.fit_transform(texts)
    query_vectors = vectorizer.transform(questions)
    scores = cosine_similarity(query_vectors, document_vectors).max(axis=1)
    gold_scores = scores[:len(golden)]
    oos_scores = scores[len(golden):]
    rows = []
    for threshold in np.round(np.arange(0.0, 1.001, 0.01), 2):
        answered = int(np.sum(gold_scores >= threshold))
        refused = int(np.sum(oos_scores < threshold))
        rows.append({
            "threshold": float(threshold),
            "golden_answered": answered,
            "oos_refused": refused,
            "correct_total": answered + refused,
            "combined_rate": (answered + refused) / (len(golden) + len(out_of_scope)),
        })
    selected = min(rows, key=lambda row: (-row["correct_total"], row["threshold"]))
    artifact = {"threshold": selected["threshold"], "selection_rule": "maximize total correct classifications across 16 golden and 8 out-of-scope questions; ties choose the lower threshold"}
    artifact_path = ROOT / "web" / "src" / "server" / "artifacts" / "gate.json"
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_path.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8", newline="\n")
    header = "| threshold | golden answered | OOS refused | correct / 24 | combined rate |\n| ---: | ---: | ---: | ---: | ---: |"
    table = "\n".join(f"| {row['threshold']:.2f} | {row['golden_answered']}/16 | {row['oos_refused']}/8 | {row['correct_total']}/24 | {row['combined_rate']:.4f} |" for row in rows)
    report = (
        "# Vercel support relevance gate sweep\n\n"
        "Scores are maximum TF-IDF cosine similarities between each question and the 18 indexed policy strings. "
        "A golden question is counted answered at or above the threshold; an out-of-scope question is counted refused below it. "
        "The selected threshold maximizes correct classifications across all 24 questions, with ties resolved to the lower threshold. "
        "This keeps the gate lenient because the model prompt still requires refusal when context lacks an answer.\n\n"
        f"Selected threshold: **{selected['threshold']:.2f}** ({selected['golden_answered']}/16 golden answered, "
        f"{selected['oos_refused']}/8 out-of-scope refused; combined {selected['correct_total']}/24).\n\n"
        f"{header}\n{table}\n"
    )
    report_path = ROOT / "web" / "docs" / "gate_sweep.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8", newline="\n")
    print(f"Selected threshold {selected['threshold']:.2f}; {selected['correct_total']}/24 classifications correct.")


if __name__ == "__main__":
    main()
