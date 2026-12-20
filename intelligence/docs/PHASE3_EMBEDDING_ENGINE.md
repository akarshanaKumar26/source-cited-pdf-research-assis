# Phase 3: Real Semantic Embedding Engine (`intelligence/embeddings/`)

## 1. Provider Design (`sentence_transformers_provider.py`)

- **Class:** `SentenceTransformersProvider` implementing `EmbeddingProvider`.
- **Execution:** Lazy model initialization, model reuse across requests, CPU-first (`device="cpu"`), configurable `batch_size` (default `16`), `local_files_only=True` by default, pinned snapshot revision.
- **Output Guarantees:** Float32 precision, exact `384` dimensions, finite numeric values (`NaN`/`inf` rejected), L2-normalized (`norm ≈ 1.0 ± 1e-3`) when `normalize_embeddings=True`, deterministic input ordering.
- **Safety:** Rejects malformed/empty inputs and overlength token sequences (never silently truncates evidence text). Never returns zero, random, or synthetic vectors on failure, and never falls back to cloud services.

## 2. Model Provenance & Checksums

- **Model ID:** `sentence-transformers/all-MiniLM-L6-v2`
- **Pinned Snapshot Revision:** `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
- **Total Required Storage Footprint:** `91,567,913` bytes (`87.33 MiB` / `91.57 MB` across 10 files; duplicate `pytorch_model.bin`, TF, ONNX, OpenVINO, and Rust artifacts excluded).
- `resolve_local_model_snapshot()` and `provision_embedding_model()` enforce SHA-256 checksum verification (`PINNED_ARTIFACT_SHA256`) before model loading so corrupted local artifacts are rejected prior to inference.
- Key SHA-256 checksums:
  - `model.safetensors`: `53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db` (`90,868,376` bytes)
  - `tokenizer.json`: `be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037` (`466,247` bytes)
  - `vocab.txt`: `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3` (`231,508` bytes)
  - `config.json`: `953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41` (`612` bytes)

## 3. Dependencies & CI Strategy

- **Declared Manifests:** `intelligence/requirements-embeddings.txt` and `intelligence/requirements-embeddings.lock.txt` (`torch==2.16.0+cpu`, `sentence-transformers==6.3.0`, `transformers==5.27.1`, `numpy==2.5.5`, `scipy==1.18.1`, `scikit-learn==1.10.0`, `safetensors==0.8.0`).
- **Lightweight CI Compatibility:** `.github/workflows/ci.yml` installs `intelligence/requirements-phase2.lock.txt` and runs `intelligence/tests`. Heavyweight embedding dependencies are isolated in `requirements-embeddings*.txt`, and the real-model suite resides in `intelligence/tests_real_model/` so ordinary CI runs cleanly without downloading PyTorch or model weights.

## 4. Explicit Provisioning & Offline Execution

```powershell
# Step 1: Install CPU-only PyTorch exclusively from the PyTorch CPU index (avoids multi-index ambiguity)
.\intelligence\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0+cpu
# Step 2: Install Sentence Transformers and NumPy from PyPI
.\intelligence\.venv\Scripts\python.exe -m pip install -r intelligence\requirements-embeddings.txt

# Initial explicit model provisioning (10 required files only, 87.33 MB)
.\intelligence\.venv\Scripts\python.exe -c "from intelligence.embeddings.provisioning import provision_embedding_model; print(provision_embedding_model()[0])"

# Explicit real-model validation (offline, local_files_only=True)
.\intelligence\.venv\Scripts\python.exe -m pytest intelligence/tests_real_model -v
```

*Note:* `local_files_only=True` and socket-interception tests confirm application-level offline execution once cached; they do not represent OS-level network isolation.

## 5. CPU Benchmark (HP Victus, Windows 11, Python `3.12.10`)

Measured with `python -m intelligence.embeddings.benchmark` (`64` synthetic chunks, `device="cpu"`, `torch==2.16.0+cpu`, `sentence-transformers==6.3.0`):

- **Model storage footprint:** `87.33 MiB` (`91.57 MB`, `91,567,913` bytes)
- **Process RSS:** `47.79 MiB` before load -> `497.78 MiB` after load (`~450 MiB` delta)
- **Cold init + first query:** `8822.6 ms` (first run: `9548.78 ms`)
- **Warm single-query avg (5 runs):** `18.35 ms` (first run: `17.74 ms`)
- **Batch encoding (64 chunks):**
  - `batch_size=1`: `839.87 ms` (`76.2 chunks/sec`)
  - `batch_size=8`: `480.83 ms` (`133.1 chunks/sec`)
  - `batch_size=16`: `419.64 ms` (`152.51 chunks/sec`)
  - `batch_size=32`: `399.30 ms` (`160.28 chunks/sec`)
- **Selected Default Batch Size:** **`16`** (retains existing `EmbeddingConfig.batch_size=16`, achieving ~95% of `batch_size=32` throughput without requiring larger batch sizes).
- Member 2's 8 GB ThinkPad was **not** benchmarked on this host.

## 6. Known Limitations

- Vector indexing/search (FAISS / `pgvector`), BM25, RRF, Ollama inference, and claim verification are not implemented in this package.
