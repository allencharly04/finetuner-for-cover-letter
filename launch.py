"""
Fine-Tuning Coach — Streamlit UI

Run: streamlit run launch.py
"""
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import json
import subprocess
from pathlib import Path

from coach.vram_estimator import estimate_vram, KNOWN_MODELS
from coach.config_recommender import recommend_config, TrainingConfig
from coach.registry import Registry
from coach.collector import Collector, JOB_DESCRIPTION_TEMPLATE

st.set_page_config(page_title="Fine-Tuning Coach", page_icon="🎯", layout="wide")

# --- Sidebar: hardware check ---
st.sidebar.header("Hardware")

def check_gpu():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free",
             "--format=csv,noheader,nounits"],
            text=True, timeout=3,
        ).strip()
        name, total, used, free = [x.strip() for x in out.split(",")]
        return {
            "name": name,
            "total_gb": int(total) / 1024,
            "used_gb": int(used) / 1024,
            "free_gb": int(free) / 1024,
        }
    except Exception as e:
        return {"error": str(e)}

gpu = check_gpu()
if "error" in gpu:
    st.sidebar.error(f"GPU check failed: {gpu['error']}")
    available_vram = 6.0
else:
    st.sidebar.markdown(f"**{gpu['name']}**")
    st.sidebar.metric("VRAM free", f"{gpu['free_gb']:.2f} GB", f"of {gpu['total_gb']:.1f} GB")
    available_vram = gpu["free_gb"]
    if gpu["used_gb"] > 1.0:
        st.sidebar.warning(
            f"⚠ {gpu['used_gb']:.1f} GB already in use. "
            f"Run `ollama stop` if Ollama is running."
        )

# --- Registry ---
DB_PATH = Path(__file__).parent / "coach.db"
registry = Registry(str(DB_PATH))

# --- Tabs ---
tab_collect, tab_data, tab_plan, tab_train, tab_eval, tab_board = st.tabs(
    ["📝 Collect", "📂 Dataset", "🧭 Plan", "🏃 Train", "📊 Evaluate", "🏆 Leaderboard"]
)

# Shared collector instance — points at the default cover-letter dataset
dataset_dir = Path(__file__).parent / "datasets"
dataset_dir.mkdir(exist_ok=True)
COLLECTOR_PATH = dataset_dir / "job_cover_letters.jsonl"
collector = Collector(COLLECTOR_PATH)

# ===========================================================
# TAB 0: COLLECT
# ===========================================================
with tab_collect:
    st.header("Collect Training Pairs")
    st.caption(
        "Paste a job description and the cover letter that goes with it. "
        "Edit the cover letter before saving — your edits are what the AI learns from."
    )

    # Stats strip across the top
    stats = collector.stats()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pairs collected", stats["count"])
    c2.metric("Unique companies", stats["unique_companies"])
    c3.metric("Avg cover letter", f"{stats['avg_cover_chars']} chars")
    c4.metric("Readiness", stats["readiness"])

    # Progress toward training minimum
    progress = min(stats["count"] / 50, 1.0)
    st.progress(progress, text=f"{stats['count']}/50 minimum pairs for a first training run")

    st.divider()

    # --- Entry form ---
    # session_state-driven text boxes so the Template button can populate them
    if "collect_job" not in st.session_state:
        st.session_state.collect_job = ""
    if "collect_cover" not in st.session_state:
        st.session_state.collect_cover = ""
    if "collect_company" not in st.session_state:
        st.session_state.collect_company = ""
    if "collect_role" not in st.session_state:
        st.session_state.collect_role = ""

    cc1, cc2 = st.columns(2)
    with cc1:
        st.text_input("Company", key="collect_company", placeholder="e.g. BMW, TechCorp")
    with cc2:
        st.text_input("Role", key="collect_role", placeholder="e.g. ML Engineer (Werkstudent)")

    col_job, col_cover = st.columns(2)

    with col_job:
        st.markdown("**Job description**")
        tb1, tb2 = st.columns([1, 1])
        if tb1.button("📋 Paste template", help="Load the section structure into the box"):
            st.session_state.collect_job = JOB_DESCRIPTION_TEMPLATE
            st.rerun()
        if tb2.button("🧹 Clear", key="clear_job"):
            st.session_state.collect_job = ""
            st.rerun()
        st.text_area(
            "Job description text",
            key="collect_job",
            height=400,
            label_visibility="collapsed",
            placeholder="Paste the posting here. Keep: responsibilities, requirements, what they offer. Skip: legal boilerplate, application instructions, generic company history.",
        )

    with col_cover:
        st.markdown("**Cover letter**")
        cb1, cb2 = st.columns([1, 1])
        cb1.button("📋 Paste", key="paste_cover_hint", disabled=True,
                   help="Use Ctrl+V in the text box below")
        if cb2.button("🧹 Clear", key="clear_cover"):
            st.session_state.collect_cover = ""
            st.rerun()
        st.text_area(
            "Cover letter text",
            key="collect_cover",
            height=400,
            label_visibility="collapsed",
            placeholder="Paste Groq's version, then EDIT it. Your edited version is what trains the AI.",
        )

    # --- Save controls ---
    st.divider()
    sc1, sc2, sc3 = st.columns([1, 1, 2])

    save_clicked = sc1.button("💾 Save pair", type="primary", use_container_width=True)
    clear_all = sc2.button("Clear all fields", use_container_width=True)

    if clear_all:
        st.session_state.collect_job = ""
        st.session_state.collect_cover = ""
        st.session_state.collect_company = ""
        st.session_state.collect_role = ""
        st.rerun()

    if save_clicked:
        job = st.session_state.collect_job.strip()
        cover = st.session_state.collect_cover.strip()
        company = st.session_state.collect_company.strip()
        role = st.session_state.collect_role.strip()

        # Validation
        errors = []
        if len(job) < 80:
            errors.append("Job description is too short — need at least a few sentences.")
        if len(cover) < 80:
            errors.append("Cover letter is too short — need at least a few sentences.")
        if "[" in job and "]" in job:
            errors.append("Looks like unfilled template placeholders (`[...]`) are still in the job description.")
        if not company:
            errors.append("Company name is required.")
        if not role:
            errors.append("Role is required.")

        if errors:
            for e in errors:
                st.error(e)
        else:
            dup = collector.is_duplicate(job)
            if dup:
                st.warning(
                    f"⚠ Duplicate: this job description matches a pair already saved "
                    f"for **{dup.company}** ({dup.role}). Not saved."
                )
            else:
                pair = collector.add(job, cover, company, role)
                st.success(f"✓ Saved pair #{collector.stats()['count']} — {company} / {role}")
                # Clear the boxes for the next entry
                st.session_state.collect_job = ""
                st.session_state.collect_cover = ""
                st.session_state.collect_company = ""
                st.session_state.collect_role = ""
                st.rerun()

    # --- Recent pairs (edit/delete) ---
    st.divider()
    st.subheader("Recent pairs")
    pairs = collector.load_all()
    if not pairs:
        st.info("No pairs yet. Add your first one above.")
    else:
        recent = list(reversed(pairs))[:10]
        for p in recent:
            with st.expander(f"{p.company} — {p.role}  ·  {p.created_at[:10]}"):
                ec1, ec2 = st.columns(2)
                with ec1:
                    st.markdown("**Job description**")
                    st.text(p.job_description[:600] + ("..." if len(p.job_description) > 600 else ""))
                with ec2:
                    st.markdown("**Cover letter**")
                    st.text(p.cover_letter[:600] + ("..." if len(p.cover_letter) > 600 else ""))
                if st.button("🗑 Delete this pair", key=f"del_{p.pair_id}"):
                    collector.delete(p.pair_id)
                    st.rerun()

    # --- Export ---
    if pairs:
        with open(COLLECTOR_PATH, "rb") as f:
            st.download_button(
                "⬇ Download dataset (JSONL)",
                data=f.read(),
                file_name="job_cover_letters.jsonl",
                mime="application/jsonl",
            )

# ===========================================================
# TAB 1: DATASET
# ===========================================================
with tab_data:
    st.header("Dataset Inspector")
    st.caption("Drop a JSONL file with `prompt` and `response` fields, or `text` for completion.")

    uploaded = st.file_uploader("Upload JSONL", type=["jsonl", "json"])

    # Also allow picking existing datasets
    existing = list(dataset_dir.glob("*.jsonl"))
    existing_choice = st.selectbox(
        "Or pick an existing dataset",
        options=["(none)"] + [p.name for p in existing],
    )

    dataset_path = None
    if uploaded:
        dataset_path = dataset_dir / uploaded.name
        dataset_path.write_bytes(uploaded.getvalue())
        st.success(f"Saved to {dataset_path}")
    elif existing_choice != "(none)":
        dataset_path = dataset_dir / existing_choice

    if dataset_path and dataset_path.exists():
        rows = []
        with open(dataset_path) as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))

        st.metric("Examples", len(rows))
        if rows:
            # Infer schema
            sample = rows[0]
            if "prompt" in sample and "response" in sample:
                task = "instruction"
                lengths = [len(r["prompt"]) + len(r["response"]) for r in rows]
            elif "text" in sample:
                task = "completion"
                lengths = [len(r["text"]) for r in rows]
            elif "label" in sample:
                task = "classification"
                lengths = [len(r.get("text", "")) for r in rows]
            else:
                task = "unknown"
                lengths = [0]

            import statistics
            median_chars = int(statistics.median(lengths))
            # Rough: chars → tokens ≈ 4:1 for English, 3:1 for German
            median_tokens = median_chars // 3

            c1, c2, c3 = st.columns(3)
            c1.metric("Task type", task)
            c2.metric("Median length", f"{median_chars} chars")
            c3.metric("~tokens", median_tokens)

            st.session_state["dataset_path"] = str(dataset_path)
            st.session_state["dataset_name"] = dataset_path.stem
            st.session_state["dataset_size"] = len(rows)
            st.session_state["median_tokens"] = median_tokens
            st.session_state["task_type"] = task

            st.subheader("Preview")
            st.dataframe(pd.DataFrame(rows[:5]))

# ===========================================================
# TAB 2: PLAN
# ===========================================================
with tab_plan:
    st.header("Training Plan")

    if "dataset_path" not in st.session_state:
        st.info("Load a dataset in the Dataset tab first.")
    else:
        model_name = st.selectbox(
            "Base model",
            options=list(KNOWN_MODELS.keys()),
            index=2,  # Qwen2.5-1.5B by default — safe for 6GB
        )

        st.caption(
            "Coach will auto-shrink batch_size / seq_length / rank until VRAM fits. "
            "You can override below after seeing the recommendation."
        )

        if st.button("Recommend config", type="primary"):
            cfg, est = recommend_config(
                model_name=model_name,
                dataset_size=st.session_state["dataset_size"],
                median_seq_length=st.session_state["median_tokens"],
                available_vram_gb=available_vram,
                task_type=st.session_state["task_type"],
            )
            st.session_state["recommended_config"] = cfg.to_dict()
            st.session_state["vram_estimate"] = est

        if "recommended_config" in st.session_state:
            cfg = st.session_state["recommended_config"]
            est = st.session_state["vram_estimate"]

            # VRAM gauge
            col1, col2 = st.columns([1, 2])
            with col1:
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=est.total_gb,
                    title={"text": "VRAM estimate (GB)"},
                    gauge={
                        "axis": {"range": [0, available_vram]},
                        "bar": {"color": "#22c55e" if est.fits_in_vram else "#ef4444"},
                        "steps": [
                            {"range": [0, available_vram * 0.7], "color": "#dcfce7"},
                            {"range": [available_vram * 0.7, available_vram * 0.9], "color": "#fef3c7"},
                            {"range": [available_vram * 0.9, available_vram], "color": "#fee2e2"},
                        ],
                        "threshold": {
                            "line": {"color": "red", "width": 3},
                            "value": available_vram,
                        },
                    },
                ))
                fig.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=20))
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                st.subheader("Breakdown")
                breakdown = pd.DataFrame({
                    "Component": ["Weights (4-bit)", "Activations", "Gradients+Optim", "Overhead"],
                    "GB": [est.model_4bit_gb, est.activations_gb,
                           est.gradients_gb, est.overhead_gb],
                })
                st.dataframe(breakdown, hide_index=True)

                if est.warnings:
                    for w in est.warnings:
                        st.warning(w)

            with st.expander("Why these settings?"):
                for r in cfg["rationale"]:
                    st.write(f"• {r}")

            # Editable config
            st.subheader("Config (editable)")
            c1, c2, c3 = st.columns(3)
            cfg["batch_size"] = c1.number_input("Batch size", 1, 32, cfg["batch_size"])
            cfg["gradient_accumulation_steps"] = c2.number_input(
                "Grad accum", 1, 64, cfg["gradient_accumulation_steps"]
            )
            cfg["seq_length"] = c3.select_slider(
                "Seq length", [256, 512, 1024, 2048, 4096], cfg["seq_length"]
            )
            c1, c2, c3 = st.columns(3)
            cfg["lora_rank"] = c1.select_slider("LoRA rank", [4, 8, 16, 32, 64], cfg["lora_rank"])
            cfg["num_epochs"] = c2.number_input("Epochs", 1, 20, cfg["num_epochs"])
            cfg["learning_rate"] = c3.number_input(
                "Learning rate", 1e-5, 1e-3, cfg["learning_rate"], format="%.5f"
            )

            st.session_state["final_config"] = cfg
            st.success("Config ready — head to the Train tab.")

# ===========================================================
# TAB 3: TRAIN
# ===========================================================
with tab_train:
    st.header("Training Run")
    if "final_config" not in st.session_state:
        st.info("Finalize a config in the Plan tab first.")
    else:
        cfg = st.session_state["final_config"]
        st.json(cfg, expanded=False)

        if st.button("🚀 Start training", type="primary"):
            run_id = registry.create_run(
                model_name=cfg["model_name"],
                dataset_name=st.session_state["dataset_name"],
                dataset_size=st.session_state["dataset_size"],
                task_type=st.session_state["task_type"],
                config=cfg,
                vram_estimated_gb=st.session_state["vram_estimate"].total_gb,
            )
            st.session_state["active_run_id"] = run_id

            progress_bar = st.progress(0.0)
            status = st.empty()
            loss_chart = st.empty()
            vram_chart = st.empty()

            losses = []
            vrams = []

            def on_progress(info):
                pct = info["step"] / max(info["max_steps"], 1)
                progress_bar.progress(min(pct, 1.0))
                status.markdown(
                    f"**Step {info['step']}/{info['max_steps']}** · "
                    f"loss={info['loss']:.4f if info['loss'] else 0} · "
                    f"vram={info['vram_gb']:.2f} GB · "
                    f"elapsed={info['elapsed_sec']:.0f}s"
                )
                if info["loss"] is not None:
                    losses.append({"step": info["step"], "loss": info["loss"]})
                    vrams.append({"step": info["step"], "vram_gb": info["vram_gb"]})
                    if len(losses) > 1:
                        loss_chart.line_chart(pd.DataFrame(losses).set_index("step"))
                        vram_chart.line_chart(pd.DataFrame(vrams).set_index("step"))

            try:
                from coach.trainer import train_qlora
                result = train_qlora(
                    config=cfg,
                    dataset_path=st.session_state["dataset_path"],
                    output_dir=f"runs/{run_id}",
                    run_id=run_id,
                    registry=registry,
                    progress_callback=on_progress,
                )
                st.success(
                    f"Done! Improvement: {result['improvement_pct']:.1f}% · "
                    f"Peak VRAM: {result['peak_vram_gb']:.2f} GB"
                )
                st.session_state["last_result"] = result
            except Exception as e:
                st.error(f"Training failed: {e}")
                registry.finalize_run(run_id, status="failed", notes=str(e)[:500])

# ===========================================================
# TAB 4: EVALUATE
# ===========================================================
with tab_eval:
    st.header("Before vs After")
    runs = registry.list_runs(limit=20)
    completed = [r for r in runs if r["status"] == "completed"]

    if not completed:
        st.info("No completed runs yet.")
    else:
        run_choice = st.selectbox(
            "Pick a run",
            options=[r["run_id"] for r in completed],
            format_func=lambda x: next(
                f"{r['run_id']} — {r['model_name']} on {r['dataset_name']}"
                for r in completed if r["run_id"] == x
            ),
        )
        run = registry.get_run(run_choice)

        c1, c2, c3 = st.columns(3)
        c1.metric("Baseline eval loss", f"{run['eval_loss_baseline']:.4f}")
        c2.metric("Final eval loss", f"{run['eval_loss_final']:.4f}",
                  f"{-run['improvement_pct']:.1f}%")
        c3.metric("Peak VRAM", f"{run['vram_peak_gb']:.2f} GB")

        metrics = registry.get_metrics(run_choice)
        if metrics:
            df = pd.DataFrame(metrics)
            st.line_chart(df.set_index("step")[["train_loss", "eval_loss"]])

        st.subheader("Generation comparison")
        prompt = st.text_area("Test prompt", "Write a cover letter for a Data Scientist role at BMW.")
        if st.button("Generate from both"):
            with st.spinner("Loading models..."):
                from coach.trainer import generate_comparison
                results = generate_comparison(
                    run["model_name"], run["adapter_path"], [prompt]
                )
            for r in results:
                ca, cb = st.columns(2)
                with ca:
                    st.markdown("**Base model**")
                    st.text(r["base"])
                with cb:
                    st.markdown("**Fine-tuned**")
                    st.text(r["tuned"])

# ===========================================================
# TAB 5: LEADERBOARD
# ===========================================================
with tab_board:
    st.header("Your Fine-Tune Leaderboard")
    board = registry.leaderboard()
    if not board:
        st.info("No completed runs yet.")
    else:
        df = pd.DataFrame(board)
        df = df[["run_id", "model_name", "dataset_name", "improvement_pct",
                 "eval_loss_final", "vram_peak_gb", "training_time_sec", "created_at"]]
        df.columns = ["Run", "Model", "Dataset", "Improvement %",
                      "Final loss", "Peak VRAM", "Time (s)", "When"]
        st.dataframe(df, hide_index=True, use_container_width=True)
