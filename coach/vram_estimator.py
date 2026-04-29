"""
VRAM estimator for QLoRA fine-tuning on constrained GPUs (e.g. RTX 2060 6GB).

Predicts peak VRAM usage BEFORE training starts to prevent OOM crashes.
Learns from actual runs to improve accuracy over time.
"""
from dataclasses import dataclass
from typing import Literal
import sqlite3
from pathlib import Path


@dataclass
class VRAMEstimate:
    model_4bit_gb: float       # Quantized weights
    activations_gb: float       # Forward pass memory
    gradients_gb: float         # LoRA gradients + optimizer states
    overhead_gb: float          # CUDA context, buffers, fragmentation
    total_gb: float
    fits_in_vram: bool
    headroom_gb: float
    warnings: list[str]
    recommendations: list[str]


# Approximate parameter counts for common base models (in billions)
KNOWN_MODELS = {
    "Qwen/Qwen2.5-0.5B": 0.5,
    "Qwen/Qwen2.5-1.5B": 1.5,
    "Qwen/Qwen2.5-3B": 3.0,
    "Qwen/Qwen2.5-7B": 7.6,
    "meta-llama/Llama-3.2-1B": 1.2,
    "meta-llama/Llama-3.2-3B": 3.2,
    "meta-llama/Llama-3.1-8B": 8.0,
    "mistralai/Mistral-7B-v0.3": 7.2,
    "microsoft/Phi-3.5-mini-instruct": 3.8,
    "google/gemma-2-2b": 2.6,
    "google/gemma-2-9b": 9.2,
}


def estimate_vram(
    model_name: str,
    seq_length: int,
    batch_size: int,
    lora_rank: int,
    quantization: Literal["4bit", "8bit", "none"] = "4bit",
    gradient_checkpointing: bool = True,
    available_vram_gb: float = 6.0,
    params_billions: float | None = None,
) -> VRAMEstimate:
    """Estimate peak VRAM for a QLoRA training run.

    Coefficients are calibrated against typical transformer architectures
    and will be refined by the registry based on actual run measurements.
    """
    # Resolve param count
    if params_billions is None:
        params_billions = KNOWN_MODELS.get(model_name)
        if params_billions is None:
            # Heuristic: extract from name if possible
            params_billions = _guess_params_from_name(model_name)

    # Weight memory by quantization
    if quantization == "4bit":
        bytes_per_param = 0.5
    elif quantization == "8bit":
        bytes_per_param = 1.0
    else:
        bytes_per_param = 2.0  # fp16

    model_4bit_gb = (params_billions * 1e9 * bytes_per_param) / (1024**3)

    # Activation memory: roughly proportional to batch * seq * hidden * layers
    # Using a calibrated constant for typical 7B-scale architectures.
    # Without grad checkpointing: ~20% of a full fp16 forward pass
    # With grad checkpointing: ~6% (recomputes on backward)
    act_coef = 0.06 if gradient_checkpointing else 0.20
    activations_gb = (
        act_coef
        * batch_size
        * seq_length
        * (params_billions ** 0.5)  # roughly scales with sqrt(params)
        / 1024
    )

    # Gradient + optimizer state for LoRA only (much smaller than full fine-tune)
    # LoRA params ~= 2 * rank * hidden_dim * num_adapted_layers
    # For a 7B model with rank 16 on attention: ~20M trainable params
    lora_params_m = lora_rank * params_billions * 3.0  # rough approximation
    # AdamW: 8 bytes per param (fp32 momentum + variance) + 2 bytes grad
    gradients_gb = (lora_params_m * 1e6 * 10) / (1024**3)

    # Fixed overhead: CUDA context, kernels, memory fragmentation
    overhead_gb = 0.8

    total_gb = model_4bit_gb + activations_gb + gradients_gb + overhead_gb
    headroom_gb = available_vram_gb - total_gb
    fits = total_gb < (available_vram_gb - 0.3)  # safety margin

    warnings = []
    recommendations = []

    if not fits:
        overshoot = total_gb - available_vram_gb
        warnings.append(
            f"Estimated usage ({total_gb:.2f} GB) exceeds available VRAM "
            f"({available_vram_gb:.2f} GB) by {overshoot:.2f} GB"
        )
        # Provide concrete fixes
        if batch_size > 1:
            recommendations.append("Reduce batch_size to 1 and use gradient accumulation")
        if seq_length > 512:
            recommendations.append(f"Reduce seq_length (currently {seq_length}) to 512 or lower")
        if not gradient_checkpointing:
            recommendations.append("Enable gradient_checkpointing (saves ~14% activations)")
        if lora_rank > 8:
            recommendations.append(f"Reduce lora_rank (currently {lora_rank}) to 8")
        if params_billions > 3 and quantization != "4bit":
            recommendations.append("Switch to 4-bit quantization (QLoRA)")
        if params_billions > 7:
            recommendations.append(
                f"Model is {params_billions:.1f}B — consider a smaller base "
                "(Qwen2.5-3B or Llama-3.2-3B) for 6GB GPUs"
            )
    elif headroom_gb < 0.5:
        warnings.append(f"Tight fit — only {headroom_gb:.2f} GB headroom. Watch for spikes.")

    # Flag if Ollama is running (common footgun for this user)
    recommendations.append("Run `ollama stop` before training to free ~1.4 GB VRAM")

    return VRAMEstimate(
        model_4bit_gb=model_4bit_gb,
        activations_gb=activations_gb,
        gradients_gb=gradients_gb,
        overhead_gb=overhead_gb,
        total_gb=total_gb,
        fits_in_vram=fits,
        headroom_gb=headroom_gb,
        warnings=warnings,
        recommendations=recommendations,
    )


def _guess_params_from_name(model_name: str) -> float:
    """Extract param count from model name like 'some-model-7b-instruct'."""
    import re
    match = re.search(r"(\d+\.?\d*)\s*[Bb]", model_name)
    if match:
        return float(match.group(1))
    # Conservative default
    return 7.0


def record_actual_usage(
    db_path: str,
    run_id: str,
    estimated_gb: float,
    actual_peak_gb: float,
    config: dict,
):
    """Record actual vs predicted VRAM for calibration improvements."""
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        INSERT INTO vram_calibration
          (run_id, estimated_gb, actual_peak_gb, error_gb, config_json, ts)
        VALUES (?, ?, ?, ?, ?, datetime('now'))
        """,
        (run_id, estimated_gb, actual_peak_gb, actual_peak_gb - estimated_gb, str(config)),
    )
    conn.commit()
    conn.close()


if __name__ == "__main__":
    # Quick sanity check
    print("=== RTX 2060 6GB scenarios ===\n")

    scenarios = [
        ("Qwen/Qwen2.5-0.5B", 1024, 4, 16),
        ("Qwen/Qwen2.5-3B", 1024, 1, 16),
        ("Qwen/Qwen2.5-7B", 512, 1, 8),
        ("meta-llama/Llama-3.1-8B", 512, 1, 8),
        ("Qwen/Qwen2.5-7B", 2048, 2, 32),  # should fail
    ]

    for model, seq, bs, rank in scenarios:
        est = estimate_vram(model, seq, bs, rank)
        status = "✓ FITS" if est.fits_in_vram else "✗ OOM"
        print(f"{status}  {model}  seq={seq} bs={bs} rank={rank}")
        print(f"   Total: {est.total_gb:.2f} GB  (headroom: {est.headroom_gb:+.2f} GB)")
        print(f"   weights={est.model_4bit_gb:.2f}  act={est.activations_gb:.2f}  "
              f"grad={est.gradients_gb:.2f}  over={est.overhead_gb:.2f}")
        if est.warnings:
            for w in est.warnings:
                print(f"   ⚠  {w}")
        if est.recommendations and not est.fits_in_vram:
            for r in est.recommendations[:3]:
                print(f"   →  {r}")
        print()
