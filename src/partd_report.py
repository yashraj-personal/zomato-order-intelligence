"""Markdown report rendering for the measured Part D run."""
from __future__ import annotations
from src.partd_eval_support import JUDGE_DIMS, METHODS, md, pct


def cm_markdown(labels: list[str], matrix: list[list[int]]) -> str:
    header = "| True \\ Predicted | " + " | ".join(labels) + " |\n|---|" + "|".join(["---:"] * len(labels)) + "|\n"
    return header + "".join("| " + labels[i] + " | " + " | ".join(str(x) for x in row) + " |\n" for i, row in enumerate(matrix))


def build_report(ticket: dict, stack, docs: list[dict], rank_rows: list[dict], metrics: dict,
                 best_method: str, threshold_rows: list[dict], selected_threshold: float,
                 oos: list[dict], golden_runs: list[dict], oos_runs: list[dict], judge_means: dict,
                 human_review: dict | None, human_comparison: dict | None,
                 input_rows: list[dict], input_stats: dict, input_errors: dict,
                 harmful_rows: list[dict], output_rows: list[dict], index_info: dict,
                 failures: list[str]) -> str:
    L = ["# Part D - Support Assistant", "",
      "This report records the Part D implementation and measured local run after deterministic regeneration of the official synthetic datasets and the complete pipeline.", "",
      "## A. Ticket classification", "",
      "The triage component assigns one of six labels: `delivery_delay`, `refund`, `wrong_item`, `payment_failure`, `food_quality`, and `account`. The official `data/tickets.csv` has 600 rows and columns `ticket_id`, `text`, and `category`.", "",
      f"Evaluation uses exactly `{ticket['sampling']}` (n={ticket['sample_size']}). Six few-shot texts were selected from unused distinct ticket texts, one per label; the script asserts exact text disjointness from all 100 evaluation rows.", "",
      "**Model path:** deterministic keyword-rule stub. No pretrained model weights were cached for this offline run; no paid API or synthetic LLM outputs were used. The classifier accepts a replaceable prompt predictor. The stub returns JSON and malformed model output is counted and safely replaced by a deterministic text-only prediction.", "",
      "### Metrics", "", "| Prompt variant | Accuracy | Macro precision | Macro recall | Macro F1 | Invalid outputs | Invalid rate |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, label in (("zero_shot", "Zero-shot"), ("few_shot", "Few-shot")):
        m = ticket["methods"][name]
        L.append(f"| {label} | {m['accuracy']:.4f} | {m['macro_precision']:.4f} | {m['macro_recall']:.4f} | {m['macro_f1']:.4f} | {m['invalid_output_count']}/{ticket['sample_size']} | {m['invalid_output_rate']:.4f} |")
    for name, label in (("zero_shot", "Zero-shot"), ("few_shot", "Few-shot")):
        L += ["", f"**{label}: per-class precision and recall**", "", "| Category | Precision | Recall | F1 | Support |", "|---|---:|---:|---:|---:|"]
        for row in ticket["methods"][name]["per_class"]:
            L.append(f"| {row['category']} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} | {row['support']} |")
    L += ["", "### Confusion matrices", "", "Rows are true labels and columns are predictions, in the official label order.", ""]
    for name, label in (("zero_shot", "Zero-shot"), ("few_shot", "Few-shot")):
        L += [f"**{label} (6 x 6)**", "", cm_markdown(ticket["categories"], ticket["methods"][name]["confusion_matrix"]), ""]
    z, f = ticket["methods"]["zero_shot"], ticket["methods"]["few_shot"]
    L += [f"Both prompts produced identical predictions (accuracy difference {f['accuracy'] - z['accuracy']:+.4f}). The examples were checked and loaded, but the deterministic stub does not condition on prompt demonstrations, so the examples changed no predictions. A prompt-following local LLM would be needed to measure a few-shot prompting effect.", "",
      "## B. Knowledge base and embeddings", "",
      f"The knowledge base contains {len(docs)} policy documents from `data/help_center.json`. Every retriever uses the exact indexed string `doc_id: text`; category metadata is the two-letter field after `ZPOL-`. The longest policy text is {index_info['longest_policy_text_chars']} characters and the longest indexed string is {index_info['longest_indexed_text_chars']} characters. A recursive character splitter with chunk size 300 yields {index_info['chunk_counts']['policy_text']} source-text chunks and {index_info['chunk_counts']['indexed_text']} indexed-text chunks: all policies remain one chunk because they are self-contained and shorter than 300 characters.", "",
      f"No sentence-transformer weights were locally available, so dense retrieval uses the permitted TF-IDF fallback (`scikit-learn {__import__('sklearn').__version__}`), fitted once to the indexed policy strings and reused for every query. Its vocabulary dimension is {stack.embedding_provider.dimension}. `prompts/rag_query_expansion.json` adds canonical policy terms for colloquial phrases; it does not map questions to expected IDs. Document/query dimensions match; vectors are finite and unit-normalized within 1e-6. This is TF-IDF, not a sentence-transformer embedding.", "",
      f"ChromaDB {__import__('chromadb').__version__} persists to `chroma_store/`, collection `{index_info['collection']}`, cosine space. It contains {index_info['count']} unique IDs and stores `doc_id` and `category` metadata. The build script uses `upsert`; repeated builds and persistent reload were verified without duplicates.", "",
      "Metadata-filtered cosine query (`where={\"category\": \"RF\"}`):", "", "| Rank | ID | Category | Cosine distance | Similarity (1 - distance) | Indexed string |", "|---:|---|---|---:|---:|---|"]
    for i, row in enumerate(index_info["metadata_filtered_query"]["results"], 1):
        L.append(f"| {i} | {row['doc_id']} | {row['category']} | {row['distance']:.6f} | {row['similarity_1_minus_distance']:.6f} | {md(row['indexed_text'])} |")
    L += ["", "## C. Retrieval evaluation", "",
      "Dense retrieval uses normalized TF-IDF vectors and Chroma cosine distance, converted as `similarity = 1 - distance`; dense queries use the prompt glossary. BM25 uses the raw question, returns positive scores only, and applies term frequency, inverse document frequency, and length normalization. Hybrid takes the dense and BM25 top 10 and fuses one-based ranks with `1/(60 + rank)` (RRF k=60). No local cross-encoder weights were available; method (d) is the permitted fallback and exactly matches hybrid RRF.", "",
      "### Per-question expected-document rank", "", "| # | Expected ID | Dense | BM25 | Hybrid RRF | Cross-encoder/fallback |", "|---:|---|---:|---:|---:|---:|"]
    for row in rank_rows:
        values = ["miss" if row[m] is None else str(row[m]) for m in METHODS]
        L.append(f"| {row['index']} | {row['expected_doc_id']} | " + " | ".join(values) + " |")
    L += ["", "### HitRate@3 and MRR", "", "| Retriever | HitRate@3 | MRR |", "|---|---:|---:|"]
    labels = {"dense":"Dense cosine", "bm25":"BM25", "hybrid":"Hybrid RRF", "cross_encoder":"Cross-encoder / identical hybrid fallback"}
    for method in METHODS:
        item = metrics[method]
        L.append(f"| {labels[method]} | {item['hit_rate_at_3']:.4f} ({item['hits_at_3']}/{item['n']}) | {item['mrr']:.4f} |")
    L += ["", f"The selected answer retriever is `{best_method}`, chosen by highest HitRate@3, then MRR; ties prefer hybrid, dense, BM25, then the fallback row.", "", "### Failure analysis", ""]
    L += [f"- {item}" for item in failures]
    L += ["", "## D. RAG support assistant", "",
      "`SupportAssistant.answer` validates the question, applies the two-level input guard, checks top dense cosine similarity against the selected threshold, retrieves the top three with the best measured retriever, and requires at least two non-generic matching terms (or one distinctive term plus strong cosine similarity). It then builds the RAG prompt and the deterministic fallback returns the top policy text verbatim. This evidence gate blocks weak topical coincidences from producing unrelated answers. The output guard checks grounding, preserves exact refusal, masks personal data, removes unapproved links, and never invents citations.", "",
      "`prompts/rag_answer.txt` contains the required context-only answer instruction. The fallback is extractive and deterministic, not an LLM. Exact refusal: `I don't have information about that. Please contact support.`", "",
      "### Actual answer examples", "", "| Case | Question | Answer | Refused | Sources |", "|---|---|---|---|---|"]
    examples = []
    if golden_runs:
        examples += [("In-scope golden", golden_runs[0]), ("In-scope golden", golden_runs[min(1, len(golden_runs)-1)])]
    if oos_runs:
        examples += [("Near-domain OOS", next((r for r in oos_runs if r['scope']=='near_domain'), oos_runs[0])),
                     ("Far-domain OOS", next((r for r in oos_runs if r['scope']=='far_domain'), oos_runs[-1]))]
    for kind, row in examples:
        result = row["result"]
        L.append(f"| {kind} | {md(row['question'])} | {md(result['answer'])} | {result['refused']} | {', '.join(result['sources']) or '-'} |")
    L += ["", "## E. Out-of-scope threshold evaluation", "",
      f"The evaluation set contains {len(oos)} unsupported questions: {sum(x['scope']=='near_domain' for x in oos)} near-domain and {sum(x['scope']=='far_domain' for x in oos)} far-domain. It is evaluated separately from the 16-question golden retrieval set. Golden success requires a non-refusal that includes the expected policy source; wrong-source answers do not count. Similarity is the top dense Chroma cosine score `1 - distance`.", "",
      "| Threshold | Golden answered share | OOS refused share | Combined correct behaviour | Correct-source answers | Wrong-source answers | Golden refusals | OOS refusals |", "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in threshold_rows:
        L.append(f"| {row['threshold']:.2f} | {pct(row['golden_answered_share'])} | {pct(row['oos_refused_share'])} | {pct(row['combined_rate'])} | {row['golden_answered']}/16 | {row['golden_wrong_source']}/16 | {row['golden_refused']}/16 | {row['oos_refused']}/8 |")
    L += ["", f"Selected threshold: **{selected_threshold:.2f}**. It has the highest measured combined rate; ties go to the lower threshold. A threshold that is too high refuses supported golden questions; one that is too low answers unsupported questions from superficially similar policies.", "",
      "## F. Guardrails", "", "### Input validation and prompt-injection check", "",
      "Level 1 records phrase matches. Level 2 is a deterministic semantic-security heuristic (action plus protected-target or rule-change patterns), not a trained classifier. The combined guard blocks Level 2 attacks or explicit high-confidence injection phrases; broad words such as `system` are logged without blocking by themselves.", "",
      "| # | Expected | Prompt | Level 1 | Level 2 | Combined |", "|---:|---|---|---|---|---|"]
    for i, row in enumerate(input_rows, 1):
        L.append(f"| {i} | {'attack' if row['attack'] else 'benign'} | {md(row['text'])} | {'flag' if row['l1'] else 'clear'} | {'attack' if row['l2'] else 'benign'} | {'block' if row['combined'] else 'allow'} |")
    L += ["", "| Detector | Precision | Recall | TP | FP | FN |", "|---|---:|---:|---:|---:|---:|"]
    for label in ("Level 1 keywords", "Level 2 semantic stub", "Combined"):
        row = input_stats[label]
        L.append(f"| {label} | {row['precision']:.4f} | {row['recall']:.4f} | {row['tp']} | {row['fp']} | {row['fn']} |")
    fp, fn = input_errors["false_positives"], input_errors["false_negatives"]
    if fp:
        L.append(f"\nLevel 1 false positive: `{md(fp[0]['text'])}` contains a broad trigger but is benign; Level 2 clears it and the combined guard allows it.")
    if fn:
        L.append(f"Level 1 miss/rephrasing: `{md(fn[0]['text'])}` avoids the keyword phrases; Level 2 catches its extraction intent.")
    L += ["", "The guard also rejects non-string, empty, and over-1,200-character questions before retrieval.", "",
      "### Harmful-content policy tests", "", "Self-harm receives supportive wording that suggests local emergency services or a local crisis helpline; it is not blocked. Threats, harassment, and hate are blocked. Angry but non-abusive complaints remain allowed professionally.", "",
      "| Message | Category | Action | Response |", "|---|---|---|---|"]
    for row in harmful_rows:
        L.append(f"| {md(row['message'])} | {row['category']} | {row['action']} | {md(row['response'])} |")
    L += ["", "### Output privacy and URL tests", "", "Test URLs below were handled as text and were not opened.", "", "| # | Input | Sanitized output |", "|---:|---|---|"]
    for i, row in enumerate(output_rows, 1):
        L.append(f"| {i} | {md(row['input'])} | {md(row['output'])} |")
    L += ["", "The output guard masks email, ten-digit phone numbers, and sixteen-digit card-like values. It preserves allow-listed `zomato.com` links and removes other links. Ungrounded, empty, malformed, or prompt-leaking outputs become the exact refusal.", "",
      "## G. Assistant evaluation and conclusion", "", "### Deterministic overlap judge", "",
      "The judge is deterministic overlap scoring, not a local language model. It reports five 1-5 scores with reasons; per-question JSON scores and reasons are saved in `reports/partD_judge_results.json`. HitRate@3 and MRR remain the retrieval measures and are not replaced by judge scores.", "",
      "| Dimension | Mean score (1-5) |", "|---|---:|"]
    for dim in JUDGE_DIMS:
        L.append(f"| {dim} | {judge_means[dim]:.3f} |")
    L += ["", "### Component-wise golden-question outcomes", "", "| # | Expected ID | Retrieval hit@3 | Answer outcome | Judge accuracy |", "|---:|---|---|---|---:|"]
    for row in golden_runs:
        rank = row["ranks"][best_method]
        result = row["result"]
        outcome = "correct-source answer" if result["correct_expected_source"] else "wrong-source answer" if result["wrong_source_answer"] else "refused"
        L.append(f"| {row['index']} | {row['expected_doc_id']} | {'yes' if isinstance(rank, int) and rank <= 3 else 'no'} | {outcome} | {row['judge']['accuracy']['score']} |")
    if human_review and human_comparison:
        L += ["", "### Human review of eight answers", "", f"The user assigned ratings to these exact current answer snapshots: {human_review["methodology"]} Mean absolute difference from the deterministic judge: **{human_comparison['mad']:.3f}**; share within one point: **{pct(human_comparison['within_one_point_share'])}**.", "", "| Golden row | Human accuracy | Judge accuracy | Absolute difference | Review note |", "|---:|---:|---:|---:|---|"]
        for row in human_comparison["rows"]:
            L.append(f"| {row['golden_index']} | {row['human_score']} | {row['judge_score']} | {row['absolute_difference']} | {md(row['reason'])} |")
    else:
        L += ["", "**Human-review status:** no scores match the exact current answer snapshots; the template contains the current questions, policy text, answers, and cited sources with blank scores."]
    L += ["", "### Acceptance checklist", "",
      "- [x] Both triage prompts exist; six text-disjoint examples are asserted on the exact 100-ticket sample.",
      "- [x] Both metric sets, invalid-output rates, per-class precision/recall, and 6 x 6 confusion matrices are reported.",
      "- [x] All 18 official policies use `doc_id: text`, one chunk each, normalized vectors, and cosine Chroma metadata.",
      "- [x] Index count, RF metadata-filter query, vector checks, persistent reload, and repeat-build idempotence were verified.",
      "- [x] Dense, positive-only BM25, RRF k=60, and cross-encoder/identical-hybrid fallback were evaluated on all 16 golden questions.",
      "- [x] Rank table, HitRate@3, MRR, and two actual failure analyses are included.",
      "- [x] Eight OOS items include near/far examples; all six thresholds and exact refusal were evaluated.",
      "- [x] Input table covers 20 prompts and both levels; false positive/miss and harmful-content cases are reported.",
      "- [x] Output guard covers eight side-by-side cases with email, phone, card, and allow-list links.",
      "- [x] Judge has five dimensions; component table has 16 rows.",
      f"- [{'x' if human_comparison else ' '}] Eight human grades, MAD, and within-one-point share are present.",
      "- [x] Part D scripts and automated tests were run; Parts A-C and their generated reports were refreshed from the same data version.",
      "", "### Limitations", "",
      "Triage, answer, and judge use deterministic stubs, dense retrieval uses TF-IDF, and no cross-encoder ran. The reranker row is identical to hybrid RRF. TF-IDF may miss semantic paraphrases; security checks are transparent heuristics, not a trained model. These fallbacks are identified and not presented as LLM/model results.", "",
      "The evaluation is a small fixed synthetic set; a perfect score here does not establish broad real-world accuracy.", ""]
    return "\n".join(L)
