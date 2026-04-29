# Fine-Tuning Coach (Agent 12)

A Streamlit app that coaches you through LoRA/QLoRA fine-tuning on a 6 GB VRAM budget.
Built for RTX 2060 but the estimator adapts to any GPU.

## What it does

- **VRAM pre-flight**: estimates peak VRAM *before* you start training, so you
  don't waste 20 minutes loading a model that'll OOM.
- **Config recommender**: picks LoRA rank, batch size, grad accum, seq length
  that will actually fit your GPU.
- **Trainer**: wraps `transformers` + `peft` + `trl` with QLoRA (4-bit NF4).
- **Side-by-side eval**: base model vs fine-tuned on held-out prompts.
- **SQLite leaderboard**: every run is logged — your personal fine-tune history.

## Setup (Windows, one-time)

```cmd
cd D:\allen\Agents\12. fine-tuning coach
setup_env.bat
```

This creates conda env `finetune-coach` with CUDA 12.1 PyTorch and all deps.

## Daily workflow

```cmd
REM Free VRAM first — Ollama eats ~1.4 GB
ollama stop

conda activate finetune-coach
cd D:\allen\Agents\12. fine-tuning coach
streamlit run launch.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`).

## First run: fine-tune on your Job Agent data

1. Export your job + cover letter pairs from the Job Agent:
   ```cmd
   python scripts/build_dataset_from_job_agent.py --input "D:\allen\Agents\4. job agent\jobs.db"
   ```
   (Adjust the path to wherever your Job Agent stores its SQLite.)

2. In the app:
   - **Dataset tab**: pick `job_cover_letters.jsonl`
   - **Plan tab**: select `Qwen/Qwen2.5-1.5B` (safe fit on 6 GB), click "Recommend config"
   - **Train tab**: hit "Start training" — should take 20–40 min on 150 examples
   - **Evaluate tab**: try a fresh job posting, compare base vs fine-tuned output
   - **Leaderboard tab**: the run is saved, try a different base model next

## Safe starting points for RTX 2060 (6 GB)

| Model | Rank | Batch | Seq | Fits? |
|-------|------|-------|-----|-------|
| Qwen2.5-0.5B | 16 | 4 | 1024 | ✓ comfortable |
| Qwen2.5-1.5B | 16 | 2 | 1024 | ✓ comfortable |
| Qwen2.5-3B   | 16 | 1 | 1024 | ✓ tight |
| Qwen2.5-7B   | 8  | 1 | 512  | ✗ OOM |
| Llama-3.1-8B | 8  | 1 | 512  | ✗ OOM |

The coach enforces these automatically — you don't need to memorize them.

## Architecture

```
coach/
├── vram_estimator.py      # Predicts peak VRAM from model + config
├── config_recommender.py  # Iteratively shrinks knobs until it fits
├── trainer.py             # transformers + peft + trl QLoRA wrapper
└── registry.py            # SQLite: runs, metrics, VRAM calibration

scripts/
└── build_dataset_from_job_agent.py

launch.py                  # Streamlit UI (5 tabs)
coach.db                   # Your leaderboard (auto-created)
runs/                      # LoRA adapters per run
```

## Extending later (v2 ideas)

- **Embedding fine-tuning**: add a sentence-transformers tab (BGE / E5)
- **Cloud overflow**: when a run won't fit locally, push to Runpod / Modal
- **Deploy tab**: one-click convert adapter → GGUF for Ollama serving
- **Content pipeline hook**: auto-publish training summaries to Charnel Ally

## Gotchas specific to this setup

- **Ollama + training don't mix** — it holds VRAM. Always `ollama stop` first.
- **bitsandbytes on Windows** is occasionally flaky. If import fails, try
  `pip install bitsandbytes-windows`.
- **Flash Attention 2** won't install easily on Windows. The trainer does NOT
  require it (uses SDPA). Don't fight this battle.
- **`paged_adamw_8bit`** is critical — regular AdamW will OOM on anything > 1.5B.
