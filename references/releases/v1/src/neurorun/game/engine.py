"""Deterministic two-lane runner. Obstacles never inspect EEG or labels."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass


@dataclass
class Obstacle:
    id: int
    lane: int
    progress: float = 0.0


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

    def apply_command(self, command: dict) -> bool:
        trial_id = command["trial_id"]
        if not self.running or command["status"] != "accepted" or trial_id in self.commands:
            return False
        target = command["target_lane"]
        if target not in (0, 1):
            raise ValueError("Two-lane game accepts only lane 0 or 1")
        self.commands.add(trial_id)
        self.lane = target
        return True

    def step(self, dt: float):
        if dt < 0 or dt > 0.1:
            raise ValueError("Game must advance with a bounded fixed step")
        if not self.running:
            return
        self.elapsed += dt
        self.flash = max(0.0, self.flash - dt)
        if self.elapsed >= self.next_spawn:
            self.obstacles.append(Obstacle(self.spawn_count, self.rng.randrange(2)))
            self.spawn_count += 1
            self.next_spawn += self.cfg["obstacle_spawn_seconds_initial"]
        remaining = []
        for obstacle in self.obstacles:
            obstacle.progress += dt / self.cfg["obstacle_travel_seconds_initial"]
            if obstacle.progress >= 1:
                if obstacle.lane == self.lane:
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
            "obstacles": [asdict(obstacle) for obstacle in self.obstacles],
        }
