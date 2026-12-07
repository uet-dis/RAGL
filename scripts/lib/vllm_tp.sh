#!/usr/bin/env bash
# vllm_tp.sh — runs ON a GPU host. Throughput-only rerun of vllm_pilot.sh with full logs.
# Random prompts tokenize to > input-len, so max-model-len must leave headroom (3B: 2048);
# distilgpt2 is capped at 1024 positions, so its prompt range ratio is pinned to 0.
run() { docker run --rm --gpus all --ipc=host -v "$HOME/ragl-pilot:/pilot" --entrypoint vllm vllm/vllm-openai:latest "$@"; }
O=/pilot/vllm-out
run bench throughput --model /pilot/qwen25-3b --dtype half --max-model-len 2048 --gpu-memory-utilization 0.85 \
  --input-len 128 --output-len 64 --num-prompts 256 --output-json $O/qwen25-3b.throughput.json \
  > "$HOME/ragl-pilot/vllm-out/qwen25-3b.throughput.log" 2>&1
run bench throughput --model /pilot/distilgpt2 --dtype half --max-model-len 1024 --gpu-memory-utilization 0.85 \
  --dataset-name random --random-range-ratio 0.0 \
  --input-len 128 --output-len 64 --num-prompts 256 --output-json $O/distilgpt2.throughput.json \
  > "$HOME/ragl-pilot/vllm-out/distilgpt2.throughput.log" 2>&1
