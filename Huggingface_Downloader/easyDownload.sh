#!/usr/bin/env bash
set -euo pipefail

# Run this file from Git Bash or a working WSL installation.
# On Windows PowerShell, use the same python commands directly instead of bash.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON:-python}"
MIRROR="${HF_ENDPOINT:-https://hf-mirror.com}"

# Disable HuggingFace Xet/CAS path. This is usually more stable behind
# restrictive networks and mirrors.
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export HF_ENDPOINT="${MIRROR}"

cd "${SCRIPT_DIR}"

COMMON_ARGS=(
  --repo-type model
  --method cli
  --mirror "${MIRROR}"
  --exclude "imgs/*"
  --exclude ".DS_Store"
  --exclude "*/.DS_Store"
)

echo "Project root: ${PROJECT_ROOT}"
echo "HF endpoint: ${HF_ENDPOINT}"
echo "HF_HUB_DISABLE_XET: ${HF_HUB_DISABLE_XET}"

echo "Downloading embedding model: BAAI/bge-m3"
"${PYTHON_BIN}" hfDownload.py BAAI/bge-m3 \
  --local-dir "${PROJECT_ROOT}/models/bge-m3" \
  "${COMMON_ARGS[@]}"

echo "Downloading reranker model: BAAI/bge-reranker-v2-m3"
"${PYTHON_BIN}" hfDownload.py BAAI/bge-reranker-v2-m3 \
  --local-dir "${PROJECT_ROOT}/models/bge-reranker-v2-m3" \
  "${COMMON_ARGS[@]}"

echo "Done. Set .env like this:"
echo "EMBEDDING_MODEL=./models/bge-m3"
echo "RERANK_MODEL=./models/bge-reranker-v2-m3"
