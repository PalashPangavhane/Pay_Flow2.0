#!/usr/bin/env bash
# Guard sidecars for the SGLang/Nemotron workspace profile.
set -euo pipefail

# The primary LLM is served by /workspace/serve_nemotron_nvfp4_sglang.sh.
# This script only starts non-primary sidecars.

# Embeddings: BGE-M3 via Text-Embeddings-Inference.
docker run -d --gpus all -p 8080:80 \
  ghcr.io/huggingface/text-embeddings-inference:latest --model-id BAAI/bge-m3

# Optional CoT/input guard models should expose an OpenAI-compatible endpoint on
# :8002 without changing the primary SGLang Nemotron server.
wait
