"""Deterministic two-lane runner. Obstacles never inspect EEG or labels."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass


@dataclass
class Obstacle:
    id: int
    lane: int
    progress: float = 0.0
    kind: str = "block"


class GameEngine:
    def __init__(self, cfg: dict):
        self.cfg = cfg["game"]
        self.reset()

    def reset(self):
        self.rng = random.Random(self.cfg["obstacle_seed"])
        self.lane = self.cfg["starting_lane"]
        self.obstacles: list[Obstacle] = []
        self.elapsed = 0.0
        self.next_spawn = 3.0
        self.spawn_count = 0
        self.score = 0
        self.collisions = 0
        self.running = True
        self.commands: set[str] = set()
        self.flash = 0.0
        self.game_over = False
        self.action = "run"
        self.action_remaining = 0.0
        self.action_duration = 2.0
        self.action_counts = {name: 0 for name in ("left", "right", "jump", "duck")}

    def apply_command(self, command: dict) -> bool:
        trial_id = command["trial_id"]
        if not self.running or command["status"] != "accepted" or trial_id in self.commands:
            return False
        action = command.get("action")
        target = command.get("target_lane")
        if action is None:
            action = "left" if target == 0 else "right" if target == 1 else None
        if action not in self.action_counts:
            raise ValueError("Unknown runner action")
        if action in ("jump", "duck") and self.cfg.get("actions", 2) != 4:
            raise ValueError("Vertical actions require the four-action game")
        self.commands.add(trial_id)
        self.action_counts[action] += 1
        if action in ("left", "right"):
            self.lane = 0 if action == "left" else 1
        else:
            self.action = action
            self.action_remaining = self.action_duration
        return True

    def step(self, dt: float):
        if dt < 0 or dt > 0.1:
            raise ValueError("Game must advance with a bounded fixed step")
        if not self.running:
            return
        self.elapsed += dt
        self.flash = max(0.0, self.flash - dt)
        self.action_remaining = max(0.0, self.action_remaining - dt)
        if self.action_remaining == 0:
            self.action = "run"
        if self.elapsed >= self.next_spawn:
            lane = self.rng.randrange(2)
            kind = (
                self.rng.choice(("block", "hurdle", "beam"))
                if self.cfg.get("actions", 2) == 4
                else "block"
            )
            self.obstacles.append(Obstacle(self.spawn_count, lane, kind=kind))
            self.spawn_count += 1
            self.next_spawn += self.cfg["obstacle_spawn_seconds_initial"]
        remaining = []
        for obstacle in self.obstacles:
            obstacle.progress += dt / self.cfg["obstacle_travel_seconds_initial"]
            if obstacle.progress >= 1:
                avoided = (
                    obstacle.lane != self.lane
                    or (obstacle.kind == "hurdle" and self.action == "jump")
                    or (obstacle.kind == "beam" and self.action == "duck")
                )
                if not avoided:
                    self.collisions += 1
                    self.flash = 0.6
                    if self.cfg["collision_mode_initial"] == "game_over":
                        self.game_over = True
                        self.running = False
                else:
                    self.score += 1
            else:
                remaining.append(obstacle)
        self.obstacles = remaining

    def snapshot(self) -> dict:
        return {
            "lane": self.lane,
            "elapsed": self.elapsed,
            "score": self.score,
            "collisions": self.collisions,
            "running": self.running,
            "game_over": self.game_over,
            "flash": self.flash,
            "action": self.action,
            "action_remaining": self.action_remaining,
            "action_duration": self.action_duration,
            "action_counts": dict(self.action_counts),
            "obstacles": [asdict(obstacle) for obstacle in self.obstacles],
        }
