"""Run the reproducible Part D ticket-classification evaluation."""
from __future__ import annotations
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ticket_classifier import evaluate_ticket_prompts


def main() -> None:
    result = evaluate_ticket_prompts(ROOT)
    out = ROOT / "reports" / "partD_ticket_classification.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, metrics in result["methods"].items():
        print(f"{name}: n={result['sample_size']} accuracy={metrics['accuracy']:.4f} "
              f"macro_precision={metrics['macro_precision']:.4f} macro_recall={metrics['macro_recall']:.4f} "
              f"macro_f1={metrics['macro_f1']:.4f} invalid_rate={metrics['invalid_output_rate']:.4f}")
    print(f"Few-shot text-disjoint assertion: {result['few_shot_texts_disjoint']}; report data: {out.relative_to(ROOT).as_posix()}")

if __name__ == "__main__":
    main()
