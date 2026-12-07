# Running Part D real-model evaluation on Colab or Kaggle

The local environment could not finish transferring the Qwen model weight file, so it did not run real-model Part D evaluation. The incomplete model folder is ignored and is not used as a model. Use a CPU runtime with internet enabled only for the one-time model download; the three model folders need about 1 GB of disk space. Keep all results local to the checkout.

1. Open a new CPU runtime, place the repository checkout in `/content/zomato-order-intelligence` (Colab) or `/kaggle/working/zomato-order-intelligence` (Kaggle), then change to that directory.
2. Install the pinned project and optional CPU model dependencies:

   ```bash
   python -m pip install -r requirements.txt
   python -m pip install -r requirements-local-models.txt
   ```

3. While internet is available, download and locally smoke-check Qwen, MiniLM, and the cross-encoder:

   ```bash
   PYTHONPATH=. python scripts/setup_local_models.py
   ```

   This runs Qwen greedy generation, checks a normalized 384-dimensional MiniLM embedding, checks a cross-encoder score, and builds the persistent local Chroma index. The checkpoint used by the evaluation is `Qwen/Qwen2.5-0.5B-Instruct`; the embedding model is `sentence-transformers/all-MiniLM-L6-v2`; the reranker is `cross-encoder/ms-marco-MiniLM-L-6-v2`.

4. Disable runtime internet access in the notebook environment if available, then run the Part D evaluation offline:

   ```bash
   export ZOI_OFFLINE=1
   export LOCAL_QWEN_ENABLED=1
   export LOCAL_QWEN_MODEL=models_local/qwen2.5-0.5b-instruct
   export LOCAL_EMBED_MODEL=models_local/all-MiniLM-L6-v2
   export LOCAL_RERANK_MODEL=models_local/cross-encoder
   export HF_HUB_OFFLINE=1
   export TRANSFORMERS_OFFLINE=1
   PYTHONPATH=. python scripts/partD_real_model_evaluation.py
   ```

5. The script writes `reports/partD_support_assistant_real_models.md`, updates the authorized Part D report and threshold settings after a successful real-model run, and leaves `data/partD_human_review.json` untouched. Review the rank table, model backends, threshold sweep, question-specific failures, and judge fallback count before using its results.

For an offline-only run without downloaded model folders, omit the setup command and run the ordinary Part D scripts with `ZOI_OFFLINE=1`; they select the documented TF-IDF and deterministic generation fallbacks. Do not label fallback metrics as real-model results.
