"""Local command-line workflow. Commands run independently of the UI."""

from __future__ import annotations

import argparse
import json

from neurorun.common import load_config


def main():
    parser = argparse.ArgumentParser(prog="neurorun")
    parser.add_argument("--config", default="configs/full.yaml")
    sub = parser.add_subparsers(dest="command", required=True)
    download = sub.add_parser("download")
    download.add_argument("--subjects", type=int, nargs="+")
    download.add_argument("--workers", type=int, default=4)
    sub.add_parser("build")
    sub.add_parser("train")
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--final", action="store_true", required=True)
    replay = sub.add_parser("replay")
    replay.add_argument("--subject", type=int, default=1)
    replay.add_argument("--run", type=int, default=12)
    replay.add_argument("--bundle", default="personal_001")
    replay.add_argument("--headless", action="store_true")
    replay.add_argument("--speed", type=float, default=1)
    sub.add_parser("report")
    sub.add_parser("manual")
    sub.add_parser("serve")
    args = parser.parse_args()
    if args.command == "serve":
        from neurorun.web import main as serve

        serve()
        return
    cfg = load_config(args.config)
    if args.command == "download":
        from neurorun.data.download import download_data

        result = download_data(cfg, args.subjects, args.workers)
        print(json.dumps({k: v for k, v in result.items() if k != "files"}, indent=2))
        if result["failed"]:
            raise SystemExit(1)
    elif args.command == "build":
        from neurorun.data.dataset import build_dataset

        build_dataset(cfg)
    elif args.command == "train":
        from neurorun.models.training import train_all

        train_all(cfg)
    elif args.command == "evaluate":
        from neurorun.models.training import evaluate_final

        evaluate_final(cfg)
    elif args.command == "replay":
        from neurorun.game.runner import run_game

        run_game(cfg, args.subject, args.run, args.bundle, args.headless, args.speed)
    elif args.command == "report":
        from neurorun.reporting import generate_report

        generate_report(cfg)
    elif args.command == "manual":
        from neurorun.game.runner import run_manual

        run_manual(cfg)
