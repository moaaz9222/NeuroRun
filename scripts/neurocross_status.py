"""Read training progress without loading TensorFlow or touching model artifacts."""

import json
from datetime import datetime, timezone

from neurorun.common import ROOT


def status():
    experiment = ROOT / "artifacts/experiments/neurocross_mi/run_v1"
    state_file = experiment / "job_status.json"
    if not state_file.exists():
        raise SystemExit("The campaign has not written its status yet.")
    state = json.loads(state_file.read_text())
    pause_file = ROOT / "reports/neurocross_mi/pause.json"
    pause = json.loads(pause_file.read_text(encoding="utf-8-sig")) if pause_file.exists() else {}
    paused = pause.get("paused", False)
    final = experiment / "completion.json"
    completion = json.loads(final.read_text()) if final.exists() else None
    display_state = (
        "paused by user" if paused else completion["state"] if completion else state["state"]
    )
    display_stage = "post-evaluation" if completion else state["stage"]
    job = state.get("current_job")
    current = experiment / job if job else None
    lines = [
        "# NeuroRun-MI training status",
        "",
        f"Snapshot: {datetime.now(timezone.utc).isoformat()}",
        "",
        f"State: **{display_state}**. Stage: **{display_stage}**.",
        "",
        "This is a progress snapshot. A running worker continues independently of this document.",
    ]
    if paused:
        lines += [
            "",
            "Training and its automatic follow-up were paused at the user's request.",
            "Resume only after an explicit user instruction. Saved checkpoints remain available.",
        ]
    if not completion and current and (current / "progress.json").exists():
        progress = json.loads((current / "progress.json").read_text())
        lines += ["", f"Current job: `{job}`.", f"Completed epochs: **{progress['epoch']}**."]
        if progress["best_ba"] >= 0 and not job.startswith("release/"):
            lines += [
                f"Best T-validation balanced accuracy for this job: **{progress['best_ba']:.2%}**.",
                "This is a development score for the current job, not final E accuracy.",
            ]
        recent = [r["seconds"] for r in progress["history"][-10:]]
        if recent:
            lines.append(
                f"Recent mean epoch duration: **{sum(recent) / len(recent):.2f} seconds**."
            )
    completed = list((experiment / "jobs").glob("*/*/seed*/run*/*/result.json"))
    lines += [
        "",
        f"Completed development jobs: **{len(completed)}**.",
        "",
        "Stages: pilot -> cohort screening -> recipe pilot -> pooled adaptation comparison -> "
        "three-seed confirmation -> T-only refit -> all-model freeze -> E evaluation -> reports.",
    ]
    selection_file = experiment / "release/selection.json"
    if selection_file.exists():
        selection = json.loads(selection_file.read_text())
        participants = list((experiment / "release").glob("seed*/A*/bundle.json"))
        shared = list((experiment / "release").glob("seed*/shared/bundle.json"))
        expected_participants = 9 * len(selection["seeds"])
        expected_shared = len(selection["seeds"]) if selection["recipe"] == "pooled" else 0
        lines += [
            "",
            f"Completed final fits: **{len(participants) + len(shared)}/"
            f"{expected_participants + expected_shared}**.",
            f"Participant bundles: **{len(participants)}/{expected_participants}**. "
            f"Shared source fits: **{len(shared)}/{expected_shared}**.",
            "Complete-cohort freeze: **"
            + ("recorded" if (experiment / "release/freeze.json").exists() else "pending")
            + "**. Artifact integrity is checked separately before E evaluation.",
        ]
    if completion:
        lines += ["", f"Final evaluation state: **{completion['state']}**."]
        evaluation = json.loads((experiment / "evaluation.json").read_text())
        lines += [
            "Mean participant E balanced accuracy across all predefined seeds: "
            f"**{evaluation['mean_participant_ba_across_seeds']:.2%}**.",
            "Retrospective benchmark; all 2,592 E trials per seed retained. "
            "Training is complete; remaining integration/report checks are tracked separately.",
        ]
    else:
        lines += ["", "No final accuracy has been established for this experiment yet."]
    text = "\n".join(lines) + "\n"
    (ROOT / "reports/neurocross_mi/STATUS.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    status()
