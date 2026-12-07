"""gpu_pilot.py — does the GPU, not the host, set v and mu? (todo.md P0.1 revision pilot)

Runs inside ragl-train on one GPU host. Prints one JSON line per config.
  train: DistilBERT / BERT-base sequence classification on synthetic token batches
         (no dataloader, no tokenizer), AdamW, samples/s over timed steps after warm-up.
  serve: HF generate() decode with greedy, fixed prompt/output length, tokens/s at batch B.
         Models are fetched once from the RAGL SeaweedFS into $PILOT_DIR (no HF download).
The H/M ratio of each config is the result: ~1.0-1.2 = host-bound, ~1.4+ = GPU-bound.

Usage: python gpu_pilot.py train|serve
"""
import json, os, sys, time
import torch

DEV = "cuda"
PILOT_DIR = os.environ.get("PILOT_DIR", "/pilot")


def sync_time():
    torch.cuda.synchronize()
    return time.monotonic()


def train_bench():
    from transformers import AutoConfig, AutoModelForSequenceClassification
    # (model, batch, seq, amp). Row 1 = the T06 setting (DistilBERT, batch 4, seq 128, fp32).
    configs = [("distilbert-base-uncased", 4, 128, False),
               ("distilbert-base-uncased", 32, 128, False),
               ("distilbert-base-uncased", 32, 256, True),
               ("bert-base-uncased", 32, 256, True)]
    for name, bs, seq, amp in configs:
        cfg = AutoConfig.from_pretrained(name, num_labels=2)   # config only; random init
        model = AutoModelForSequenceClassification.from_config(cfg).to(DEV).train()
        opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
        scaler = torch.amp.GradScaler(enabled=amp)
        x = torch.randint(1000, 20000, (bs, seq), device=DEV)
        y = torch.randint(0, 2, (bs,), device=DEV)

        def step():
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = model(input_ids=x, labels=y).loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()

        for _ in range(10):
            step()
        n = 60
        t0 = sync_time()
        for _ in range(n):
            step()
        dt = sync_time() - t0
        print(json.dumps({"bench": "train", "model": name, "batch": bs, "seq": seq,
                          "amp_fp16": amp, "samples_per_s": round(n * bs / dt, 1),
                          "step_ms": round(dt / n * 1000, 2),
                          "peak_mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}),
              flush=True)
        del model, opt
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()


def fetch(prefix):
    from minio import Minio
    dst = os.path.join(PILOT_DIR, prefix)
    if os.path.exists(os.path.join(dst, ".done")):
        return dst
    c = Minio(os.environ["S3_ENDPOINT"], access_key=os.environ.get("MINIO_ACCESS_KEY", "minioadmin"),
              secret_key=os.environ.get("MINIO_SECRET_KEY", "minioadmin"), secure=False)
    for o in c.list_objects("ragl-models", prefix=prefix + "/", recursive=True):
        c.fget_object("ragl-models", o.object_name, os.path.join(PILOT_DIR, o.object_name))
    open(os.path.join(dst, ".done"), "w").close()
    return dst


def serve_bench():
    from transformers import AutoModelForCausalLM
    prompt, new = 128, 64
    # (model prefix in ragl-models, dtype, batch sizes). distilgpt2 fp32 = the T05 setting.
    configs = [("distilgpt2", torch.float32, [1, 16]),
               ("qwen25-3b", torch.float16, [1, 16])]
    for prefix, dtype, batches in configs:
        path = fetch(prefix)
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype).to(DEV).eval()
        for bs in batches:
            x = torch.randint(1000, 20000, (bs, prompt), device=DEV)
            kw = dict(max_new_tokens=new, min_new_tokens=new, do_sample=False,
                      pad_token_id=model.config.eos_token_id or 0)
            with torch.inference_mode():
                model.generate(x, **kw)                     # warm-up
                t0 = sync_time()
                model(x)                                    # prefill only
                t_prefill = sync_time() - t0
                reps = 3
                t0 = sync_time()
                for _ in range(reps):
                    model.generate(x, **kw)
                dt = (sync_time() - t0) / reps
            print(json.dumps({"bench": "serve", "model": prefix, "dtype": str(dtype).split(".")[-1],
                              "batch": bs, "prompt": prompt, "new_tokens": new,
                              "prefill_ms": round(t_prefill * 1000, 1),
                              "per_token_ms": round(dt / new * 1000, 2),
                              "tokens_per_s": round(bs * new / dt, 1)}), flush=True)
        del model
        torch.cuda.empty_cache()


def serve_graph_bench():
    """Same decode, but static KV cache + torch.compile(reduce-overhead) = CUDA graphs.
    Removes per-kernel CPU launch cost; tells whether a graph-capturing runtime (vLLM)
    would make decode GPU-bound on these hosts."""
    from transformers import AutoModelForCausalLM
    prompt, new = 128, 64
    path = fetch("qwen25-3b")
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float16).to(DEV).eval()
    model.generation_config.cache_implementation = "static"
    # transformers >=4.48 auto-compiles forward (reduce-overhead = CUDA graphs) with a static cache
    for bs in [1, 16]:
        x = torch.randint(1000, 20000, (bs, prompt), device=DEV)
        kw = dict(max_new_tokens=new, min_new_tokens=new, do_sample=False,
                  pad_token_id=model.config.eos_token_id or 0)
        with torch.inference_mode():
            t0 = sync_time()
            model.generate(x, **kw); model.generate(x, **kw)   # compile + capture
            t_compile = sync_time() - t0
            reps = 3
            t0 = sync_time()
            for _ in range(reps):
                model.generate(x, **kw)
            dt = (sync_time() - t0) / reps
        print(json.dumps({"bench": "serve_graph", "model": "qwen25-3b", "dtype": "float16",
                          "batch": bs, "prompt": prompt, "new_tokens": new,
                          "compile_s": round(t_compile, 1),
                          "per_token_ms": round(dt / new * 1000, 2),
                          "tokens_per_s": round(bs * new / dt, 1)}), flush=True)


if __name__ == "__main__":
    {"train": train_bench, "serve": serve_bench, "serve_graph": serve_graph_bench}[sys.argv[1]]()
