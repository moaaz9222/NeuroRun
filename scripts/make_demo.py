"""Render an honest 60–90 s demo from real held-out replay and published results."""

from __future__ import annotations

import json
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import imageio.v2 as imageio
import numpy as np
import pandas as pd
import pygame

from neurorun.common import ROOT, load_config, write_json
from neurorun.control.replay import ReplaySession
from neurorun.data.dataset import read_run
from neurorun.game.engine import GameEngine
from neurorun.game.render import draw_game
from neurorun.models.bundle import ModelBundle

FPS = 20


def main():
    cfg = load_config()
    pygame.init()
    frame = pygame.Surface((1280, 720))
    font = pygame.font.SysFont("segoeui", 20)
    heading = pygame.font.SysFont("segoeui", 30, bold=True)
    tiny = pygame.font.SysFont("segoeui", 16)
    predictions = pd.read_csv(ROOT / "reports/test_predictions_evaluation_only.csv")
    stats = json.loads((ROOT / "reports/statistical_summary.json").read_text())
    eval_ = json.loads((ROOT / "reports/final_evaluation.json").read_text())
    population = next(row for row in eval_["models"] if row["bundle"] == "population")
    counts = {"frames": 0, "correct": 0, "wrong": 0, "uncertain": 0, "invalid": 0}
    output = ROOT / "reports/demo.mp4"
    writer = imageio.get_writer(
        output, fps=FPS, codec="libx264", quality=8, macro_block_size=16, ffmpeg_log_level="error"
    )

    def text(value, x, y, color=(221, 234, 246), f=font):
        frame.blit(f.render(str(value), True, color), (x, y))

    def emit():
        writer.append_data(np.transpose(pygame.surfarray.array3d(frame), (1, 0, 2)))
        counts["frames"] += 1

    def card(title, lines, seconds):
        frame.fill((9, 15, 29))
        text("NEURORUN / RECORDED EEG RESEARCH", 65, 55, (66, 224, 213), heading)
        text(title, 65, 130, f=heading)
        for i, line in enumerate(lines):
            text(line, 65, 205 + i * 43)
        for _ in range(round(seconds * FPS)):
            emit()

    def render(session, label):
        frame.fill((9, 15, 29))
        frame.blit(draw_game(session.game.snapshot(), label), (0, 0))
        text("SIGNAL -> PROBABILITY -> DECISION", 675, 30, (66, 224, 213), heading)
        text(
            f"Subject {session.recording.subject:03d} / imagery run {session.recording.run:02d}",
            675,
            90,
        )
        text(f"Recorded time: {session.cursor / 160:6.1f}s   |   playback 2x", 675, 125)
        latest = session.latest
        p = latest.get("probabilities")
        if p is not None:
            for i, (name, probability) in enumerate(zip(("LEFT", "RIGHT"), p, strict=True)):
                y = 200 + i * 68
                text(f"{name}  {probability:.3f}", 675, y)
                pygame.draw.rect(frame, (26, 42, 63), (825, y + 4, 380, 22), border_radius=7)
                pygame.draw.rect(
                    frame,
                    (66, 224, 213) if i == 0 else (163, 139, 250),
                    (825, y + 4, max(1, int(probability * 380)), 22),
                    border_radius=7,
                )
        text(f"Decision: {latest.get('status', 'waiting')}", 675, 345, (255, 175, 120), heading)
        text(f"Frozen confidence threshold: {session.bundle.threshold:.2f}", 675, 395)
        signal = session.snapshot()["signal"]
        pygame.draw.rect(frame, (18, 28, 46), (675, 445, 545, 100), border_radius=10)
        if signal.shape[-1] > 1:
            values = signal[0] * 1e6
            scale = max(float(np.max(abs(values))), 1)
            points = [
                (675 + int(i / (len(values) - 1) * 544), 495 - int(value / scale * 42))
                for i, value in enumerate(values)
            ]
            pygame.draw.lines(frame, (66, 224, 213), False, points, 2)
        text("C3, past signal only / filtered 8-30 Hz", 675, 551, f=tiny)
        if latest.get("trial_id"):
            row = predictions[
                (predictions.bundle == session.bundle.name)
                & (predictions.trial_id == latest["trial_id"])
            ]
            if len(row) and latest.get("predicted_class") is not None:
                truth = int(row.iloc[0].ground_truth)
                correct = latest["predicted_class"] == truth
                text("Evaluation-only audit (never controller input):", 675, 599, f=tiny)
                text(
                    f"True class: {('LEFT', 'RIGHT')[truth]} | "
                    f"Prediction: {'CORRECT' if correct else 'WRONG'}",
                    675,
                    626,
                    (66, 224, 213) if correct else (255, 112, 115),
                )
        text("3s window | cue-to-decision 3.5s | no headset", 675, 680, (142, 167, 193), tiny)

    try:
        card(
            "Software only. Real recordings. Honest evaluation.",
            [
                "109 subjects downloaded / 327 EDF files / every source SHA-256 checked",
                "C3, Cz, C4 at 160 Hz / causal filtering / db4 level-4 features",
                "This demo uses S001 run 12, fixed in advance, without selecting a best subject.",
                "Errors and game collisions remain visible. Obstacle schedule ignores labels.",
            ],
            4,
        )
        session = ReplaySession(read_run(1, 12, cfg), ModelBundle("personal_001", cfg), cfg)
        session.start()
        step = 1 / 60
        while session.state == "running":
            for _ in range(6):  # 0.1 recorded s per 0.05 video s = 2x
                session.advance(step)
            render(session, "REAL EEG / 2x RECORDED REPLAY")
            emit()
        session.export()
        for row in session.trace:
            if row["status"] in ("uncertain", "invalid"):
                counts[row["status"]] += 1
            elif row.get("predicted_class") is not None:
                truth = (
                    predictions[
                        (predictions.bundle == "personal_001")
                        & (predictions.trial_id == row["trial_id"])
                    ]
                    .iloc[0]
                    .ground_truth
                )
                counts["correct" if row["predicted_class"] == truth else "wrong"] += 1
        uncertain = ReplaySession(read_run(3, 12, cfg), ModelBundle("personal_003", cfg), cfg)
        uncertain.start()
        # Fixed first 16 recorded seconds, chosen to demonstrate confidence abstention.
        for _ in range(8 * FPS):
            for _ in range(6):
                uncertain.advance(step)
            render(uncertain, "REAL EEG / SUBJECT 003 / FIRST 16s")
            emit()
        counts["uncertain"] += sum(row["status"] == "uncertain" for row in uncertain.trace)
        uncertain.stop()
        uncertain.export()
        game = GameEngine(cfg)
        for i in range(5 * FPS):
            for _ in range(3):
                game.step(step)
            game.lane = (i // 30) % 2  # explicitly manual demonstration
            frame.fill((9, 15, 29))
            frame.blit(draw_game(game.snapshot(), "MANUAL DEMONSTRATION / NO EEG"), (0, 0))
            text("MANUAL GAME TEST", 675, 130, (255, 175, 120), heading)
            text("This section controls lanes directly.", 675, 215)
            text("It does not run an EEG model or log an AI command.", 675, 258)
            text("Use arrows in the desktop Manual mode.", 675, 340)
            emit()
        card(
            "Final test: limited accuracy, complete engineering pipeline.",
            [
                f"Personal mean BA: {stats['personal']['mean']:.2%} (all 10 subjects)",
                f"New-subject BA: {stats['population']['mean']:.2%} (17 eligible subjects)",
                "Population coverage incl. QC: "
                f"{population['coverage_including_quality_rejections']:.2%}",
                "Held-out test was not used to select a model or confidence threshold.",
                "Full tables and limitations are in the app and academic report.",
            ],
            6,
        )
    finally:
        writer.close()
        pygame.quit()
    write_json(
        ROOT / "reports/demo_manifest.json",
        {
            "file": str(output.relative_to(ROOT)),
            "fps": FPS,
            "duration_seconds": counts["frames"] / FPS,
            **counts,
            "main_recording": "S001R12",
            "main_playback_speed": 2,
            "main_segment_selection": "Full run of initial fixed subject, not best test performer",
            "abstention_segment": "First 16 seconds of S003R12; chosen for abstention",
            "manual_seconds": 5,
            "ground_truth_overlay": "Evaluation-only, never passed to controller",
            "silent_video": True,
        },
    )
    print(f"Demo written: {counts['frames'] / FPS:.1f}s; {counts}")


if __name__ == "__main__":
    main()
