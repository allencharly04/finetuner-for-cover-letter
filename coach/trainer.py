"""
QLoRA trainer wrapping transformers + peft + trl.

Designed for 6GB VRAM constraint: 4-bit NF4 quantization, LoRA adapters,
gradient checkpointing, and a custom callback that streams metrics to the registry.
"""
from pathlib import Path
from typing import Callable
import json
import time

# NOTE: heavy imports are lazy inside functions so the Streamlit app can
# import this module without paying the cost until a run actually starts.


def train_qlora(
    config: dict,
    dataset_path: str,
    output_dir: str,
    run_id: str,
    registry,
    progress_callback: Callable | None = None,
):
    """
    Train a LoRA adapter with 4-bit quantization.

    config keys required:
        model_name, lora_rank, lora_alpha, lora_dropout, target_modules,
        seq_length, batch_size, gradient_accumulation_steps, learning_rate,
        num_epochs, warmup_ratio, gradient_checkpointing
    """
    import torch
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        BitsAndBytesConfig,
        TrainingArguments,
        TrainerCallback,
    )
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from datasets import load_dataset
    from trl import SFTTrainer, SFTConfig

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # --- 4-bit quantization config (NF4, the QLoRA default) ---
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    # --- Tokenizer ---
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # --- Model ---
    model = AutoModelForCausalLM.from_pretrained(
        config["model_name"],
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=config["gradient_checkpointing"]
    )

    # --- LoRA ---
    peft_config = LoraConfig(
        r=config["lora_rank"],
        lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"],
        target_modules=config["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    trainable, total = _count_params(model)
    print(f"Trainable: {trainable:,} / {total:,}  ({100*trainable/total:.2f}%)")

    # --- Data ---
    # Expects JSONL with fields "prompt" and "response", or "text" for completion
    dataset = load_dataset("json", data_files=dataset_path, split="train")
    split = dataset.train_test_split(test_size=0.1, seed=42)

    def format_example(ex):
        if "prompt" in ex and "response" in ex:
            return {"text": f"### Instruction:\n{ex['prompt']}\n\n### Response:\n{ex['response']}"}
        return {"text": ex["text"]}

    split = split.map(format_example)

    # --- Training args ---
    training_args = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=config["num_epochs"],
        per_device_train_batch_size=config["batch_size"],
        per_device_eval_batch_size=config["batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=config["learning_rate"],
        warmup_ratio=config["warmup_ratio"],
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=25,
        save_strategy="epoch",
        save_total_limit=2,
        fp16=True,
        gradient_checkpointing=config["gradient_checkpointing"],
        report_to="none",
        max_length=config["seq_length"],
        dataset_text_field="text",
        optim="paged_adamw_8bit",  # critical for 6GB
    )

    # --- Callback to stream metrics to registry + UI ---
    class StreamCallback(TrainerCallback):
        def __init__(self):
            self.peak_vram = 0.0
            self.start_time = time.time()

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs:
                return
            vram_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0
            self.peak_vram = max(self.peak_vram, vram_gb)
            registry.log_metric(
                run_id,
                step=state.global_step,
                train_loss=logs.get("loss"),
                eval_loss=logs.get("eval_loss"),
                learning_rate=logs.get("learning_rate"),
                vram_gb=vram_gb,
            )
            if progress_callback:
                progress_callback({
                    "step": state.global_step,
                    "max_steps": state.max_steps,
                    "loss": logs.get("loss"),
                    "eval_loss": logs.get("eval_loss"),
                    "vram_gb": vram_gb,
                    "elapsed_sec": time.time() - self.start_time,
                })

    callback = StreamCallback()

    # --- Train ---
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=split["train"],
        eval_dataset=split["test"],
        callbacks=[callback],
    )

    # Baseline eval before training
    baseline_metrics = trainer.evaluate()
    baseline_loss = baseline_metrics.get("eval_loss", float("nan"))

    train_result = trainer.train()
    final_metrics = trainer.evaluate()

    # Save adapter
    adapter_path = str(Path(output_dir) / "adapter")
    trainer.save_model(adapter_path)

    # Finalize in registry
    final_loss = final_metrics.get("eval_loss", float("nan"))
    improvement_pct = (
        100 * (baseline_loss - final_loss) / baseline_loss
        if baseline_loss and not (baseline_loss != baseline_loss) else 0.0
    )
    registry.finalize_run(
        run_id,
        status="completed",
        train_loss_final=train_result.training_loss,
        eval_loss_final=final_loss,
        eval_loss_baseline=baseline_loss,
        improvement_pct=improvement_pct,
        vram_peak_gb=callback.peak_vram,
        training_time_sec=time.time() - callback.start_time,
        adapter_path=adapter_path,
    )

    return {
        "run_id": run_id,
        "adapter_path": adapter_path,
        "baseline_loss": baseline_loss,
        "final_loss": final_loss,
        "improvement_pct": improvement_pct,
        "peak_vram_gb": callback.peak_vram,
    }


def _count_params(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def generate_comparison(
    base_model_name: str,
    adapter_path: str,
    prompts: list[str],
    max_new_tokens: int = 256,
) -> list[dict]:
    """Generate outputs from both base and fine-tuned model for comparison."""
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name, quantization_config=bnb_config, device_map="auto"
    )

    results = []
    for prompt in prompts:
        formatted = f"### Instruction:\n{prompt}\n\n### Response:\n"
        inputs = tokenizer(formatted, return_tensors="pt").to(base_model.device)
        with torch.no_grad():
            base_out = base_model.generate(
                **inputs, max_new_tokens=max_new_tokens,
                do_sample=False, pad_token_id=tokenizer.eos_token_id,
            )
        base_text = tokenizer.decode(base_out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        results.append({"prompt": prompt, "base": base_text, "tuned": None})

    # Load adapter on top
    tuned_model = PeftModel.from_pretrained(base_model, adapter_path)
    for i, prompt in enumerate(prompts):
        formatted = f"### Instruction:\n{prompt}\n\n### Response:\n"
        inputs = tokenizer(formatted, return_tensors="pt").to(tuned_model.device)
        with torch.no_grad():
            out = tuned_model.generate(
                **inputs, max_new_tokens=max_new_tokens,
                do_sample=False, pad_token_id=tokenizer.eos_token_id,
            )
        results[i]["tuned"] = tokenizer.decode(
            out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True
        )

    return results
