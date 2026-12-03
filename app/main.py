"""NeuroRun local lab. Start with streamlit run app/main.py."""

from __future__ import annotations

import copy
import json
import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pygame
import streamlit as st
from scipy.signal import sosfreqz, welch

from neurorun.common import ROOT, load_config
from neurorun.control.replay import ReplaySession
from neurorun.control.worker import ReplayWorker
from neurorun.data.dataset import read_run, trial_windows
from neurorun.features.extract import wavelet_analysis
from neurorun.game.engine import GameEngine
from neurorun.game.render import draw_game
from neurorun.models.bundle import ModelBundle
from neurorun.signal.processing import CausalProcessor

st.set_page_config(page_title="NeuroRun • EEG Lab", page_icon="🧠", layout="wide")
st.markdown(
    """<style>
.stApp {background:#090f1d; color:#e5eff8}
[data-testid="stSidebar"] {background:#121c2d}
h1,h2,h3 {letter-spacing:-.025em}
[data-testid="stMetric"] {background:#142034; border:1px solid #283950;
border-radius:14px; padding:16px}
.eyebrow {color:#42e0d5; letter-spacing:3px; font-size:12px; margin-top:8px}
.hero {background:linear-gradient(115deg,#162b40,#182039);border:1px solid #2d425d;
border-radius:20px;padding:26px 32px;margin:14px 0 26px}
.hero h1 {margin:0;font-size:48px}.hero p {color:#a7bdd2;font-size:18px}
</style>""",
    unsafe_allow_html=True,
)

CFG = load_config()
COLORS = ["#42e0d5", "#a38bfa", "#ffaf78"]
NAV = ["Overview", "Signal Lab", "Model Evaluation", "BCI Game", "Manual Game", "Experiments"]


def json_file(relative):
    path = ROOT / relative
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def style(fig, height=320):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#090f1d",
        plot_bgcolor="#121c2d",
        height=height,
        margin=dict(l=20, r=20, t=38, b=30),
        colorway=COLORS,
        font=dict(family="Segoe UI"),
    )
    return fig


def signals_plot(signal, fs=160, name="EEG", unit="µV"):
    fig = go.Figure()
    for i, ch in enumerate(CFG["data"]["channels"]):
        fig.add_trace(go.Scatter(x=np.arange(signal.shape[-1]) / fs, y=signal[i] * 1e6, name=ch))
    fig.update_layout(title=name, xaxis_title="Recorded time in window (s)", yaxis_title=unit)
    return style(fig)


@st.cache_data(show_spinner=False)
def recording(subject, run):
    return read_run(subject, run, CFG)


def download_button(label, relative, mime=None):
    path = ROOT / relative
    if path.exists():
        st.download_button(
            label, path.read_bytes(), file_name=path.name, mime=mime, key=f"download_{relative}"
        )


training = json_file("reports/training_summary.json")
manifest = json_file("reports/dataset_manifest.json")
evaluation = json_file("reports/final_evaluation.json")
bundles = [b["name"] for b in training["bundles"]] if training else []
with st.sidebar:
    st.markdown("<p class='eyebrow'>NEURORUN / RESEARCH LAB</p>", unsafe_allow_html=True)
    st.title("Signal → Action")
    page = st.radio("Workspace", NAV, label_visibility="collapsed")
    st.divider()
    st.caption("Recorded EEG • PhysioNet 1.0.0\n\n160 Hz · C3 / Cz / C4 · CPU inference")
    st.info("Playback of real recordings. No headset required.")
    st.caption("واجهة معمل ولعبة على تسجيلات حقيقية؛ مش قراءة مخ الشخص اللي قدام الجهاز.")

st.markdown(f"<p class='eyebrow'>NEURORUN / {page.upper()}</p>", unsafe_allow_html=True)

if page == "Overview":
    st.markdown(
        """<div class='hero'><h1>A brain signal. A moving world.</h1>
    <p>Explore motor imagery, inspect wavelet features, and replay EEG through a 2D runner.</p>
    <span style='color:#42e0d5'>Real recordings · causal DSP · held-out evaluation</span></div>""",
        unsafe_allow_html=True,
    )
    cols = st.columns(4)
    stats = manifest["summary"] if manifest else {}
    cols[0].metric("Source subjects", stats.get("downloaded_subjects", "—"))
    cols[1].metric("Valid subjects", stats.get("valid_subjects", "—"))
    cols[2].metric("Eligible EEG trials", stats.get("eligible_trials", "—"))
    cols[3].metric("Frozen bundles", len(bundles))
    st.subheader("How the system works")
    st.markdown(
        "**EDF recording → causal 8–30 Hz filters → 3-second window → "
        "wavelet / band features → class probability → accept or abstain → lane command**"
    )
    a, b = st.columns(2)
    with a:
        st.subheader("Personal models")
        st.write("Subjects 1–10. Runs 4 and 8 develop each personal model; run 12 is held out.")
        if evaluation:
            scores = [
                r["balanced_accuracy"]
                for r in evaluation["models"]
                if r["protocol"] == "personal" and r["balanced_accuracy"] is not None
            ]
            st.metric("Mean personal test balanced accuracy", f"{np.mean(scores):.1%}")
    with b:
        st.subheader("New-subject experiment")
        cross = CFG["split"]["cross_subject_extension"]
        st.write(
            f"{len(cross['train_subjects'])} subjects allocated to training, "
            f"{len(cross['validation_subjects'])} to validation, "
            f"{len(cross['test_subjects'])} to final test. QC exclusions are published."
        )
        if evaluation:
            population = next(r for r in evaluation["models"] if r["bundle"] == "population")
            st.metric(
                "Equal-subject test balanced accuracy",
                f"{population['equal_subject_balanced_accuracy']:.1%}",
            )
    st.caption(
        "Game score counts random obstacles avoided. It is a separate measure from EEG accuracy."
    )
    download_button("Download academic report", "reports/ACADEMIC_REPORT_AR.md")
    download_button("Download report PDF", "reports/ACADEMIC_REPORT_AR.pdf", "application/pdf")
    if (ROOT / "reports/demo.mp4").exists():
        with st.expander("Watch the recorded demo"):
            st.video(str(ROOT / "reports/demo.mp4"))

elif page == "Signal Lab":
    st.title("Inside the signal")
    st.caption("Educational exploration. These controls do not alter any frozen inference bundle.")
    c1, c2, c3, c4 = st.columns(4)
    sid = c1.number_input("Subject", 1, 109, 1)
    run = c2.selectbox("Imagery run", [4, 8, 12], index=0)
    family = c3.selectbox("Exploration wavelet", ["db4", "sym5", "haar"])
    level = c4.slider("Exploration level", 1, 5, 4)
    try:
        rec = recording(int(sid), run)
        windows = [w for w in trial_windows(rec, CFG) if w["exclusion_reason"] is None]
        trial = st.slider("Trial window (cue labels hidden)", 1, len(windows), 1)
        chosen = windows[trial - 1]
        start, end = chosen["start_sample"], chosen["end_sample"]
        processor = CausalProcessor(CFG)
        main, bank = processor.process(rec.raw[:, :end])
        raw, signal = rec.raw[:, start:end], main[:, start:end]
        tabs = st.tabs(["Time & spectrum", "DWT analysis", "Explicit filter bank"])
        with tabs[0]:
            left, right = st.columns(2)
            left.plotly_chart(signals_plot(raw, name="Raw EEG • source reference"), width="stretch")
            right.plotly_chart(
                signals_plot(signal, name="Causal Butterworth • 8–30 Hz"), width="stretch"
            )
            f, raw_psd = welch(raw * 1e6, fs=rec.fs, nperseg=256)
            _, filtered_psd = welch(signal * 1e6, fs=rec.fs, nperseg=256)
            fig = go.Figure()
            for i, ch in enumerate(CFG["data"]["channels"]):
                fig.add_trace(
                    go.Scatter(
                        x=f,
                        y=10 * np.log10(raw_psd[i] + 1e-20),
                        name=f"{ch} raw",
                        line=dict(dash="dot"),
                    )
                )
                fig.add_trace(
                    go.Scatter(x=f, y=10 * np.log10(filtered_psd[i] + 1e-20), name=f"{ch} filtered")
                )
            fig.update_layout(
                title="Welch PSD",
                xaxis_title="Hz",
                yaxis_title="dB relative to 1 µV²/Hz",
                xaxis_range=[0, 80],
            )
            st.plotly_chart(style(fig), width="stretch")
        with tabs[1]:
            exploration = copy.deepcopy(CFG)
            exploration["signal"]["wavelet"].update(family=family, level=level)
            analysis = wavelet_analysis(signal, exploration)
            names = [f"A{level}", *[f"D{i}" for i in range(level, 0, -1)]]
            st.metric(
                "Relative reconstruction error", f"{analysis['relative_reconstruction_error']:.2e}"
            )
            st.markdown(
                "At every level: **approximation → low-pass ↓2 and high-pass ↓2**. "
                "Only the approximation branches again in DWT."
            )
            band_rows = [
                {
                    "coefficient": f"D{i}",
                    "ideal approximate Hz": f"{rec.fs / 2 ** (i + 1):g}–{rec.fs / 2**i:g}",
                }
                for i in range(1, level + 1)
            ]
            band_rows.append(
                {
                    "coefficient": f"A{level}",
                    "ideal approximate Hz": f"0–{rec.fs / 2 ** (level + 1):g}",
                }
            )
            st.dataframe(pd.DataFrame(band_rows), hide_index=True)
            st.caption(
                "Approximate overlapping frequency bands; D3 is not pure Mu. "
                "Displayed energies also reflect the preceding 8–30 Hz filter."
            )
            energies = pd.DataFrame(
                analysis["energies"].T, index=names, columns=CFG["data"]["channels"]
            )
            st.plotly_chart(
                style(px.bar(energies, barmode="group", title="Coefficient energy (V²)")),
                width="stretch",
            )
            channel = st.selectbox("Coefficient channel", CFG["data"]["channels"])
            coefficients = analysis["coefficients"][CFG["data"]["channels"].index(channel)]
            fig = go.Figure()
            for name, values in zip(names, coefficients, strict=True):
                fig.add_trace(go.Scatter(x=np.arange(len(values)), y=values * 1e6, name=name))
            fig.update_layout(
                title="DWT coefficients", xaxis_title="Coefficient index", yaxis_title="µV"
            )
            st.plotly_chart(style(fig), width="stretch")
            taps = pd.DataFrame(
                {"low-pass": analysis["lowpass_taps"], "high-pass": analysis["highpass_taps"]}
            )
            st.dataframe(taps, width="stretch")
            reconstructed = go.Figure()
            reconstructed.add_trace(go.Scatter(y=signal[0] * 1e6, name="Filtered C3"))
            reconstructed.add_trace(
                go.Scatter(
                    y=analysis["reconstructed"][0] * 1e6, name="Inverse DWT", line=dict(dash="dot")
                )
            )
            st.plotly_chart(style(reconstructed), width="stretch")
            if family != "db4" or level != 4:
                st.warning(
                    "Exploration settings differ from trained bundles. "
                    "Inference uses the frozen db4/level-4 contract."
                )
        with tabs[2]:
            fig = go.Figure()
            for i, (lo, hi) in enumerate(CFG["signal"]["filter_bank_hz"]):
                fig.add_trace(
                    go.Scatter(
                        x=np.arange(480) / rec.fs,
                        y=bank[i, 0, start:end] * 1e6,
                        name=f"C3 {lo}–{hi} Hz",
                    )
                )
            fig.update_layout(
                title="Five causal filter branches", yaxis_title="µV", xaxis_title="s"
            )
            st.plotly_chart(style(fig), width="stretch")
            response = go.Figure()
            for sos, band in zip(
                processor.filters,
                [CFG["signal"]["filter"]["passband_hz"], *CFG["signal"]["filter_bank_hz"]],
                strict=True,
            ):
                f, h = sosfreqz(sos, worN=1024, fs=rec.fs)
                response.add_trace(
                    go.Scatter(
                        x=f,
                        y=20 * np.log10(np.maximum(abs(h), 1e-8)),
                        name=f"{band[0]}–{band[1]} Hz",
                    )
                )
            response.update_layout(
                title="Actual SOS responses • order parameter 4",
                xaxis_title="Hz",
                yaxis_title="dB",
                yaxis_range=[-70, 5],
            )
            st.plotly_chart(style(response), width="stretch")
            st.write(
                "Each band contributes channel log-variance. "
                "Internal units are volts; plots explicitly convert to microvolts."
            )
    except (ValueError, FileNotFoundError) as exc:
        st.error(str(exc))

elif page == "Model Evaluation":
    st.title("Results with the test kept separate")
    if not evaluation:
        st.info("Final results are not yet published. Training and validation run offline.")
    else:
        name = st.selectbox("Frozen bundle", [m["bundle"] for m in evaluation["models"]])
        result = next(m for m in evaluation["models"] if m["bundle"] == name)
        cols = st.columns(4)
        cols[0].metric("Test balanced accuracy", f"{result['balanced_accuracy']:.1%}")
        cols[1].metric("Test macro F1", f"{result['macro_f1']:.3f}")
        cols[2].metric(
            "Command coverage incl. QC", f"{result['coverage_including_quality_rejections']:.1%}"
        )
        accepted = result["accepted_accuracy"]
        cols[3].metric(
            "Accepted accuracy", "No commands" if accepted is None else f"{accepted:.1%}"
        )
        st.caption(
            f"{result['n_trials']} eligible test trials · "
            f"{result['quality_rejected']} QC rejections · {result['experiment']} · "
            f"validation-selected confidence threshold {result['threshold']:.2f}"
        )
        left, right = st.columns(2)
        with left:
            fig = px.imshow(
                result["confusion_matrix"],
                x=["Predicted left", "Predicted right"],
                y=["True left", "True right"],
                text_auto=True,
                color_continuous_scale="Teal",
            )
            st.plotly_chart(style(fig), width="stretch")
        with right:
            subject_rows = result["per_subject"]
            st.plotly_chart(
                style(
                    px.bar(
                        pd.DataFrame(subject_rows),
                        x="subject_id",
                        y="balanced_accuracy",
                        title="Every eligible test subject",
                    )
                ),
                width="stretch",
            )
        st.subheader("Ablation: the same held-out trials")
        ablations = pd.DataFrame(
            [row for row in evaluation["ablations"] if row["bundle_protocol"] == name]
        )
        st.dataframe(
            ablations[
                [
                    "experiment",
                    "C_selected_on_validation",
                    "n_trials",
                    "balanced_accuracy",
                    "macro_f1",
                ]
            ],
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "E0 prior dummy · E1 Mu/Beta + LR · E2 DWT + LR · "
            "E3 explicit filter bank + LR · E4 DWT + calibrated SVM. "
            "No test result is used to select or retrain a model."
        )
        st.subheader("Error inspection • evaluation only")
        predictions = pd.read_csv(ROOT / "reports/test_predictions_evaluation_only.csv")
        predictions = predictions[predictions.bundle == name]
        st.dataframe(predictions, hide_index=True, width="stretch")
        download_button("Export metrics CSV", "reports/test_metrics.csv", "text/csv")
        download_button(
            "Export complete evaluation JSON", "reports/final_evaluation.json", "application/json"
        )
        download_button(
            "Export prediction audit CSV",
            "reports/test_predictions_evaluation_only.csv",
            "text/csv",
        )

elif page == "BCI Game":
    st.title("EEG runner")
    st.caption(
        "Cue-gated recorded replay • labels do not reach the controller • one decision per trial"
    )
    if not bundles:
        st.info("Train the local bundles before starting playback.")
    else:
        c1, c2, c3 = st.columns(3)
        selected = c1.selectbox("Model bundle", bundles)
        personal = selected.startswith("personal_")
        default_subject = int(selected.split("_")[1]) if personal else 25
        sid = c2.number_input(
            "Recorded subject",
            1,
            109,
            default_subject,
            disabled=personal,
            key=f"game_subject_{selected}",
        )
        run = c3.selectbox("Recorded run", [12, 4, 8])
        game_over = st.checkbox("End round on collision (Game Over)", value=False)
        key = (selected, sid, run, game_over)
        worker = st.session_state.get("worker")
        if worker and (st.session_state.get("worker_key") != key or worker.closed.is_set()):
            worker.close()
            del st.session_state["worker"]
            worker = None
        if worker is None:
            try:
                cfg_game = copy.deepcopy(CFG)
                if game_over:
                    cfg_game["game"]["collision_mode_initial"] = "game_over"
                session = ReplaySession(
                    recording(int(sid), run), ModelBundle(selected, CFG), cfg_game
                )
                worker = ReplayWorker(session)
                st.session_state["worker"] = worker
                st.session_state["worker_key"] = key
            except (ValueError, FileNotFoundError) as exc:
                st.error(str(exc))
        if worker:
            speed = st.select_slider("Playback speed", [0.5, 1.0, 2.0, 4.0, 8.0], value=1.0)
            worker.command("heartbeat", speed=speed)
            controls = st.columns(4)
            for column, action, label in zip(
                controls,
                ["start", "pause", "stop", "reset"],
                ["▶ Start / Resume", "⏸ Pause", "■ Stop", "↺ Reset"],
                strict=True,
            ):
                if column.button(label, width="stretch"):
                    worker.command(action)

            @st.fragment(run_every=0.1)
            def playback():
                snapshot = worker.snapshot()
                if worker.error:
                    st.error(worker.error)
                left, right = st.columns([1.05, 1])
                with left:
                    frame = np.transpose(
                        pygame.surfarray.array3d(draw_game(snapshot["game"])), (1, 0, 2)
                    )
                    st.image(frame, width="stretch")
                with right:
                    st.subheader(f"{snapshot['state'].upper()} · {speed:g}× recorded time")
                    st.progress(
                        min(snapshot["seconds"] / snapshot["duration"], 1.0),
                        text=(
                            f"{snapshot['seconds']:.1f} / "
                            f"{snapshot['duration']:.1f} recorded seconds"
                        ),
                    )
                    latest = snapshot["latest"]
                    p = latest.get("probabilities")
                    values = p if p is not None else [0.0, 0.0]
                    fig = px.bar(
                        x=["Left imagery", "Right imagery"],
                        y=values,
                        range_y=[0, 1],
                        color=["Left imagery", "Right imagery"],
                        color_discrete_sequence=COLORS,
                    )
                    fig.update_layout(
                        showlegend=False,
                        title="Latest model probabilities",
                        yaxis_title="Probability",
                    )
                    st.plotly_chart(style(fig, height=230), width="stretch", key="replay_probs")
                    st.write(
                        f"**Decision:** {latest.get('status', 'waiting')} · "
                        f"**Quality:** {latest.get('quality', 'waiting')} · "
                        f"**Frozen threshold:** {worker.session.bundle.threshold:.2f}"
                    )
                    if latest.get("reason"):
                        st.warning(latest["reason"])
                    st.plotly_chart(
                        signals_plot(snapshot["signal"], name="Past 3 seconds • filtered EEG"),
                        width="stretch",
                        key="replay_signal",
                    )
                    st.caption(
                        "3-second signal window; decision at cue +3.5 s. "
                        "Low confidence keeps the current lane; it does not detect rest."
                    )
                if snapshot["trace"]:
                    columns = [
                        "trial_id",
                        "recorded_seconds",
                        "status",
                        "target_lane",
                        "lane",
                        "score",
                        "collisions",
                        "feature_inference_command_ms",
                    ]
                    st.dataframe(
                        pd.DataFrame(snapshot["trace"])[columns], hide_index=True, width="stretch"
                    )
                payload = {k: v for k, v in snapshot.items() if k not in ("signal", "raw")}
                st.download_button(
                    "Export this session trace",
                    json.dumps(payload, indent=2),
                    file_name=f"{snapshot['session_id']}.json",
                    mime="application/json",
                )

            playback()

elif page == "Manual Game":
    st.title("Manual game test")
    st.warning("MANUAL MODE. Lane buttons control the player. No EEG or AI command is used.")
    manual = st.session_state.get("manual")
    if manual is None:
        cfg_manual = copy.deepcopy(CFG)
        cfg_manual["game"]["collision_mode_initial"] = "game_over"
        manual = GameEngine(cfg_manual)
        manual.running = False
        st.session_state["manual"] = manual
        st.session_state["manual_previous"] = time.monotonic()
    buttons = st.columns(5)
    if buttons[0].button("Start manual"):
        manual.running = not manual.game_over
        st.session_state["manual_previous"] = time.monotonic()
    if buttons[1].button("← Left") and manual.running:
        manual.lane = 0
    if buttons[2].button("Right →") and manual.running:
        manual.lane = 1
    if buttons[3].button("Stop manual"):
        manual.running = False
    if buttons[4].button("Reset manual"):
        manual.reset()
        manual.running = False

    @st.fragment(run_every=0.1)
    def manual_view():
        now = time.monotonic()
        elapsed = min(now - st.session_state["manual_previous"], 0.2)
        st.session_state["manual_previous"] = now
        for _ in range(int(elapsed * 60)):
            manual.step(1 / 60)
        frame = np.transpose(
            pygame.surfarray.array3d(draw_game(manual.snapshot(), "MANUAL TEST • NO EEG")),
            (1, 0, 2),
        )
        st.image(frame, width=520)
        if manual.game_over:
            st.error("Game Over. Reset to start a new manual round.")

    manual_view()
    st.caption("Keyboard controls at 60 FPS: .venv\\Scripts\\python.exe -m neurorun manual")

elif page == "Experiments":
    st.title("Reproducible experiments")
    st.write(
        "Model selection uses validation only. Training is a separate offline command; "
        "playback loads immutable bundles and never fits a model."
    )
    if training:
        rows = [
            {
                "protocol": r["protocol"],
                "subject_id": r["subject_id"],
                "experiment": r["experiment"],
                "C": r["C"],
                **r["validation"],
            }
            for r in training["experiments"]
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        name = st.selectbox("Inspect frozen model metadata", bundles)
        metadata = json_file(f"artifacts/models/{name}.json")
        st.json(
            {k: v for k, v in metadata.items() if k not in ("train_trial_ids", "folds")},
            expanded=False,
        )
        curve = pd.DataFrame(metadata["coverage_curve"])
        st.plotly_chart(
            style(
                px.line(
                    curve,
                    x="threshold",
                    y=["coverage", "accepted_accuracy"],
                    title="Validation threshold trade-off",
                )
            ),
            width="stretch",
        )
        st.caption("Game thresholds are frozen. Config changes require a new compatible bundle.")
    st.code(
        ".venv\\Scripts\\python.exe -m neurorun download --workers 8\n"
        ".venv\\Scripts\\python.exe -m neurorun build\n"
        ".venv\\Scripts\\python.exe -m neurorun train\n"
        ".venv\\Scripts\\python.exe -m neurorun evaluate --final",
        language="powershell",
    )
    st.warning(
        "Once final test is opened, this release refuses retraining. "
        "Further tuning needs a new development/test protocol."
    )
    download_button(
        "Download split and QC manifest", "reports/dataset_manifest.json", "application/json"
    )
    download_button("Download validation table", "reports/validation_experiments.csv", "text/csv")

if page != "BCI Game" and st.session_state.get("worker"):
    # Changing pages pauses playback, preserving buffers and command IDs.
    st.session_state["worker"].command("pause")
