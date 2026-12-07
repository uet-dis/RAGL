#!/usr/bin/env bash
# vllm_pilot.sh — runs ON a GPU host (todo.md P0.1 revision, serving pilot).
# Same models and request shape as gpu_pilot.py serve (prompt 128, 64 new tokens), served by
# vLLM: latency at batch 1/16 (comparable to the HF rows) and offline throughput with
# continuous batching (closest offline stand-in for mu). Writes JSON to ~/ragl-pilot/vllm-out/.
set -u
IMG=vllm/vllm-openai:latest
OUT=/pilot/vllm-out
mkdir -p "$HOME/ragl-pilot/vllm-out"
run() { docker run --rm --gpus all --ipc=host -v "$HOME/ragl-pilot:/pilot" --entrypoint vllm "$IMG" "$@"; }
docker run --rm --entrypoint python3 "$IMG" -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)"
for m in qwen25-3b distilgpt2; do
  common=(--model /pilot/$m --dtype half --max-model-len 1024 --gpu-memory-utilization 0.85)
  for bs in 1 16; do
    run bench latency "${common[@]}" --input-len 128 --output-len 64 --batch-size $bs \
      --num-iters-warmup 3 --num-iters 10 --output-json $OUT/$m.latency.b$bs.json 2>&1 | tail -4
  done
  run bench throughput "${common[@]}" --input-len 128 --output-len 64 --num-prompts 256 \
    --output-json $OUT/$m.throughput.json 2>&1 | tail -3
done
