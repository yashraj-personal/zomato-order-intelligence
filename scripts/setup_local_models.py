"""Download and smoke-check the three optional local support models once."""
from __future__ import annotations

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODELS = {
    "qwen2.5-0.5b-instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "all-MiniLM-L6-v2": "sentence-transformers/all-MiniLM-L6-v2",
    "cross-encoder": "cross-encoder/ms-marco-MiniLM-L-6-v2",
}
TRANSFORMERS_FILES = [
    "*.safetensors", "*.safetensors.index.json", "*.bin", "*.bin.index.json",
    "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "added_tokens.json", "vocab.json", "vocab.txt", "merges.txt",
    "tokenizer.model", "spiece.model", "*.jinja",
]


def folder_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def main() -> None:
    os.environ["HF_HOME"] = str(ROOT / "models_local" / ".hf-cache")
    os.environ["HF_HUB_ETAG_TIMEOUT"] = "5"
    os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "30"
    try:
        from huggingface_hub import snapshot_download
        import torch
        from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise SystemExit("Install pinned optional dependencies with: python -m pip install -r requirements-local-models.txt") from exc

    from src.llm.local_qwen import memory_is_sufficient
    if not memory_is_sufficient():
        raise SystemExit("At least 4 GiB of currently available physical memory is required for local CPU model setup.")

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    torch.manual_seed(42)
    targets = {name: ROOT / "models_local" / name for name in MODELS}
    for name, repository in MODELS.items():
        targets[name].mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=repository, local_dir=str(targets[name]), allow_patterns=TRANSFORMERS_FILES)
        print(f"Downloaded {repository} to {targets[name].relative_to(ROOT)}")

    qwen_dir = targets["qwen2.5-0.5b-instruct"]
    qwen_tokenizer = AutoTokenizer.from_pretrained(qwen_dir, local_files_only=True)
    qwen = AutoModelForCausalLM.from_pretrained(qwen_dir, local_files_only=True).to("cpu").eval()
    messages = [{"role": "user", "content": "Reply with the word ready."}]
    inputs = qwen_tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                  return_dict=True, return_tensors="pt")
    with torch.inference_mode():
        generated = qwen.generate(**inputs, do_sample=False, max_new_tokens=8)
    qwen_output = qwen_tokenizer.decode(generated[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
    if not qwen_output.strip():
        raise RuntimeError("Qwen local generation returned no text")
    print("Qwen local-only CPU generation: PASS")

    embed_dir = targets["all-MiniLM-L6-v2"]
    embed_tokenizer = AutoTokenizer.from_pretrained(embed_dir, local_files_only=True)
    embed_model = AutoModel.from_pretrained(embed_dir, local_files_only=True).to("cpu").eval()
    embed_inputs = embed_tokenizer(["delivery refund policy"], return_tensors="pt", padding=True, truncation=True)
    with torch.inference_mode():
        hidden = embed_model(**embed_inputs).last_hidden_state
        mask = embed_inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        vector = torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1).clamp(min=1), p=2, dim=1)
    if vector.shape != (1, 384) or abs(float(torch.linalg.vector_norm(vector[0])) - 1.0) > 1e-6:
        raise RuntimeError("MiniLM embedding failed the 384-dimension unit-norm check")
    print("MiniLM local-only embedding (384 dimensions, unit norm): PASS")

    rerank_dir = targets["cross-encoder"]
    rerank_tokenizer = AutoTokenizer.from_pretrained(rerank_dir, local_files_only=True)
    reranker = AutoModelForSequenceClassification.from_pretrained(rerank_dir, local_files_only=True).to("cpu").eval()
    rerank_inputs = rerank_tokenizer(["refund timing question"], ["Refunds are returned to the original payment method."],
                                    return_tensors="pt", truncation=True, max_length=512)
    with torch.inference_mode():
        score = reranker(**rerank_inputs).logits
    if not torch.isfinite(score).all():
        raise RuntimeError("Cross-encoder returned a non-finite score")
    print("Cross-encoder local-only rerank: PASS")
    for name, path in targets.items():
        print(f"{name}: {folder_size(path):,} bytes ({folder_size(path) / 1024**3:.2f} GiB)")

    # Force later local model reads to use the downloaded folders without Hub access.
    os.environ["ZOI_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["LOCAL_QWEN_ENABLED"] = "1"
    os.environ["LOCAL_QWEN_MODEL"] = str(qwen_dir)
    os.environ["LOCAL_EMBED_MODEL"] = str(embed_dir)
    os.environ["LOCAL_RERANK_MODEL"] = str(rerank_dir)
    existing_pythonpath = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = os.pathsep.join(value for value in (str(ROOT), existing_pythonpath) if value)

    import subprocess
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / "partD_build_index.py")],
                            cwd=ROOT, check=False)
    if result.returncode != 0:
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
