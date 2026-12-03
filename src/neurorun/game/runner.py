"""Interactive desktop runner and accelerated headless integration path."""

from __future__ import annotations

import os

from neurorun.control.replay import ReplaySession
from neurorun.data.dataset import read_run
from neurorun.models.bundle import ModelBundle


def run_game(cfg, subject=1, run=12, bundle="personal_001", headless=False, speed=1.0):
    if not 0.25 <= speed <= 16:
        raise ValueError("Playback speed must be between 0.25 and 16")
    if headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        os.environ["SDL_AUDIODRIVER"] = "dummy"
    import pygame

    from neurorun.game.render import HEIGHT, WIDTH, draw_game

    pygame.init()
    window = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("NeuroRun — recorded EEG")
    session = ReplaySession(read_run(subject, run, cfg), ModelBundle(bundle, cfg), cfg)
    session.start()
    clock = pygame.time.Clock()
    keep_running, accumulator = True, 0.0
    step = 1 / cfg["game"]["tick_hz"]
    try:
        while keep_running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (
                    event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                ):
                    keep_running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE:
                        session.pause() if session.state == "running" else session.start()
                    elif event.key == pygame.K_r:
                        session.reset()
                        session.start()
                    elif event.key == pygame.K_s:
                        session.stop()
            if headless:
                session.advance(step)
            else:
                accumulator += min(clock.tick(60) / 1000, 0.1) * speed
                while accumulator >= step:
                    session.advance(step)
                    accumulator -= step
            window.blit(draw_game(session.game.snapshot()), (0, 0))
            pygame.display.flip()
            if session.state in ("finished", "game_over"):
                keep_running = False
        if session.state not in ("finished", "game_over"):
            session.stop()
        path = session.export()
        pygame.image.save(window, str(path.with_suffix(".png")))
        print(f"Replay {session.state}: {len(session.trace)} decisions; log {path}")
        return session
    finally:
        pygame.quit()


def run_manual(cfg):
    import copy

    import pygame

    from neurorun.game.engine import GameEngine
    from neurorun.game.render import HEIGHT, WIDTH, draw_game

    cfg = copy.deepcopy(cfg)
    cfg["game"]["collision_mode_initial"] = "game_over"
    game = GameEngine(cfg)
    pygame.init()
    window = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("NeuroRun — MANUAL TEST, no EEG")
    clock, accumulator, running = pygame.time.Clock(), 0.0, True
    try:
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_LEFT and game.running:
                        game.lane = 0
                    elif event.key == pygame.K_RIGHT and game.running:
                        game.lane = 1
                    elif event.key == pygame.K_SPACE and not game.game_over:
                        game.running = not game.running
                    elif event.key == pygame.K_r:
                        game.reset()
                    elif event.key == pygame.K_s:
                        game.running = False
            accumulator += min(clock.tick(60) / 1000, 0.1)
            while accumulator >= 1 / 60:
                game.step(1 / 60)
                accumulator -= 1 / 60
            window.blit(draw_game(game.snapshot(), "MANUAL TEST • KEYBOARD / NO EEG"), (0, 0))
            pygame.display.flip()
    finally:
        pygame.quit()
