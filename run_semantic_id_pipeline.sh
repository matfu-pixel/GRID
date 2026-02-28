#!/bin/bash
#
# Run the full semantic ID pipeline for each dataset:
#   1. Generate embeddings from LLM
#   2. Train semantic ID centroids (R-KMeans)
#   3. Generate SIDs (semantic IDs)
#
# Usage:
#   ./run_semantic_id_pipeline.sh [dataset1 dataset2 ...]
#   If no datasets are given, runs for beauty, sports, toys.
#

set -e

# Defaults (match README: flan-t5-xl → 2048 dim, 3 codebooks, 256 width)
EMBEDDING_DIM="${EMBEDDING_DIM:-2048}"
NUM_HIERARCHIES="${NUM_HIERARCHIES:-3}"
CODEBOOK_WIDTH="${CODEBOOK_WIDTH:-256}"
DATA_BASE="${DATA_BASE:-data/amazon_data}"
LOG_BASE="${LOG_BASE:-logs}"

# Default datasets if none provided
if [[ $# -eq 0 ]]; then
  DATASETS=( beauty sports toys )
else
  DATASETS=( "$@" )
fi

echo "=== GRID Semantic ID pipeline ==="
echo "Datasets: ${DATASETS[*]}"
echo "Embedding dim: ${EMBEDDING_DIM}, hierarchies: ${NUM_HIERARCHIES}, codebook width: ${CODEBOOK_WIDTH}"
echo "Data base: ${DATA_BASE}, Log base: ${LOG_BASE}"
echo ""

for dataset in "${DATASETS[@]}"; do
  DATA_DIR="${DATA_BASE}/${dataset}"
  if [[ ! -d "$DATA_DIR" ]]; then
    echo "Skipping ${dataset}: data dir not found: ${DATA_DIR}"
    continue
  fi

  echo "=============================================="
  echo "Dataset: ${dataset}"
  echo "=============================================="

  # Paths for this dataset (deterministic so we can chain steps)
  EMBED_RUN_DIR="${LOG_BASE}/${dataset}/embeddings"
  TRAIN_RUN_DIR="${LOG_BASE}/${dataset}/rkmeans_train"
  SID_RUN_DIR="${LOG_BASE}/${dataset}/sids"

  EMBEDDING_PATH="${EMBED_RUN_DIR}/pickle/merged_predictions_tensor.pt"
  CKPT_DIR="${TRAIN_RUN_DIR}/checkpoints"

  # --- Step 1: Generate embeddings from LLM ---
  echo "[${dataset}] Step 1/3: Generating LLM embeddings..."
  python -m src.inference experiment=sem_embeds_inference_flat \
    data_dir="${DATA_DIR}" \
    hydra.run.dir="${EMBED_RUN_DIR}"

  if [[ ! -f "${EMBEDDING_PATH}" ]]; then
    echo "Error: Embeddings not found at ${EMBEDDING_PATH}" >&2
    exit 1
  fi
  echo "[${dataset}] Embeddings saved to ${EMBEDDING_PATH}"

  # --- Step 2: Train semantic ID centroids (R-KMeans) ---
  echo "[${dataset}] Step 2/3: Training semantic ID centroids..."
  python -m src.train experiment=rkmeans_train_flat \
    data_dir="${DATA_DIR}" \
    embedding_path="${EMBEDDING_PATH}" \
    embedding_dim="${EMBEDDING_DIM}" \
    num_hierarchies="${NUM_HIERARCHIES}" \
    codebook_width="${CODEBOOK_WIDTH}" \
    hydra.run.dir="${TRAIN_RUN_DIR}"

  CKPT_PATH=$(find "${CKPT_DIR}" -name "*.ckpt" 2>/dev/null | head -1)
  if [[ -z "${CKPT_PATH}" ]]; then
    CKPT_PATH=$(find "${CKPT_DIR}" -type f \( -name "checkpoint_*" \) 2>/dev/null | head -1)
  fi
  if [[ -z "${CKPT_PATH}" || ! -e "${CKPT_PATH}" ]]; then
    echo "Error: No checkpoint found in ${CKPT_DIR}" >&2
    exit 1
  fi
  echo "[${dataset}] Checkpoint: ${CKPT_PATH}"

  # --- Step 3: Generate SIDs ---
  echo "[${dataset}] Step 3/3: Generating semantic IDs..."
  python -m src.inference experiment=rkmeans_inference_flat \
    data_dir="${DATA_DIR}" \
    embedding_path="${EMBEDDING_PATH}" \
    embedding_dim="${EMBEDDING_DIM}" \
    num_hierarchies="${NUM_HIERARCHIES}" \
    codebook_width="${CODEBOOK_WIDTH}" \
    ckpt_path="${CKPT_PATH}" \
    hydra.run.dir="${SID_RUN_DIR}"

  SID_PATH="${SID_RUN_DIR}/pickle/merged_predictions_tensor.pt"
  if [[ -f "${SID_PATH}" ]]; then
    echo "[${dataset}] SIDs saved to ${SID_PATH}"
  fi
  echo "[${dataset}] Done."
  echo ""
done

echo "=== Pipeline finished for all datasets ==="
