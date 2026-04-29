"""
Recommends a safe, working QLoRA config based on model + hardware + dataset.
Iteratively shrinks batch_size / seq_length / rank until VRAM fits.
"""
from dataclasses import dataclass, asdict
from .vram_estimator import estimate_vram, VRAMEstimate


@dataclass
class TrainingConfig:
    model_name: str
    # LoRA
    lora_rank: int
    lora_alpha: int
    lora_dropout: float
    target_modules: list[str]
    # Training
    seq_length: int
    batch_size: int
    gradient_accumulation_steps: int
    learning_rate: float
    num_epochs: int
    warmup_ratio: float
    # Memory
    quantization: str
    gradient_checkpointing: bool
    # Meta
    rationale: list[str]

    def to_dict(self):
        return asdict(self)

    @property
    def effective_batch_size(self):
        return self.batch_size * self.gradient_accumulation_steps


def recommend_config(
    model_name: str,
    dataset_size: int,
    median_seq_length: int,
    available_vram_gb: float = 6.0,
    task_type: str = "instruction",  # instruction | classification | completion
) -> tuple[TrainingConfig, VRAMEstimate]:
    """Produce a config that will actually fit and train well.

    Strategy:
    1. Start with sensible defaults for the task
    2. Estimate VRAM
    3. If OOM, shrink knobs in order of least-painful first
    """
    rationale = []

    # Seq length: don't pad beyond the data. Round up to nearest power of 2.
    seq_length = _next_pow2(min(median_seq_length + 128, 2048))
    rationale.append(f"Seq length {seq_length} based on dataset median {median_seq_length}")

    # Starting LoRA config by task
    if task_type == "classification":
        lora_rank = 8
        lora_alpha = 16
        target_modules = ["q_proj", "v_proj"]  # smaller surface
    else:
        lora_rank = 16
        lora_alpha = 32
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]

    # Effective batch 16 is a decent default for instruction tuning
    target_effective_batch = 16 if task_type == "instruction" else 8

    batch_size = 2
    grad_accum = target_effective_batch // batch_size
    quantization = "4bit"
    grad_ckpt = True

    # Try to fit
    for attempt in range(10):
        est = estimate_vram(
            model_name=model_name,
            seq_length=seq_length,
            batch_size=batch_size,
            lora_rank=lora_rank,
            quantization=quantization,
            gradient_checkpointing=grad_ckpt,
            available_vram_gb=available_vram_gb,
        )
        if est.fits_in_vram:
            break

        # Shrink in order of least-painful first
        if batch_size > 1:
            batch_size //= 2
            grad_accum = target_effective_batch // max(batch_size, 1)
            rationale.append(f"Reduced batch_size to {batch_size} due to VRAM")
        elif seq_length > 256:
            seq_length //= 2
            rationale.append(f"Reduced seq_length to {seq_length} due to VRAM")
        elif lora_rank > 4:
            lora_rank //= 2
            lora_alpha = lora_rank * 2
            rationale.append(f"Reduced lora_rank to {lora_rank} due to VRAM")
        else:
            rationale.append("Could not find fitting config — try a smaller base model")
            break

    # Learning rate: LoRA likes higher LR than full fine-tune
    lr = 2e-4 if task_type != "classification" else 1e-4

    # Epochs: small datasets need more passes, large ones need fewer
    if dataset_size < 200:
        num_epochs = 5
        rationale.append(f"5 epochs — small dataset ({dataset_size} examples)")
    elif dataset_size < 2000:
        num_epochs = 3
    else:
        num_epochs = 2

    config = TrainingConfig(
        model_name=model_name,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        target_modules=target_modules,
        seq_length=seq_length,
        batch_size=batch_size,
        gradient_accumulation_steps=max(grad_accum, 1),
        learning_rate=lr,
        num_epochs=num_epochs,
        warmup_ratio=0.03,
        quantization=quantization,
        gradient_checkpointing=grad_ckpt,
        rationale=rationale,
    )
    return config, est


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


if __name__ == "__main__":
    # Test: what would the coach suggest for your job-to-cover-letter dataset?
    # German job descriptions typically 300-600 tokens, cover letters 150-300
    # so total sequence ~500-900 tokens
    print("=== Coach recommendation for job→cover letter task ===\n")

    for model in ["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-3B"]:
        print(f"--- {model} ---")
        cfg, est = recommend_config(
            model_name=model,
            dataset_size=150,  # you probably have ~150 job+cover-letter pairs
            median_seq_length=700,
            task_type="instruction",
        )
        print(f"  batch={cfg.batch_size} × grad_accum={cfg.gradient_accumulation_steps} "
              f"(effective={cfg.effective_batch_size})")
        print(f"  seq={cfg.seq_length}  rank={cfg.lora_rank}  epochs={cfg.num_epochs}")
        print(f"  VRAM estimate: {est.total_gb:.2f} GB (headroom {est.headroom_gb:+.2f})")
        print()
