"""Original Pygame artwork: two-lane neon runner, no external asset dependency."""

from __future__ import annotations

import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame

WIDTH, HEIGHT = 640, 720
BACKGROUND = (9, 15, 29)
CYAN = (66, 224, 213)


def draw_game(state: dict, label="RECORDED EEG REPLAY") -> pygame.Surface:
    if not pygame.font.get_init():
        pygame.font.init()
    surface = pygame.Surface((WIDTH, HEIGHT))
    surface.fill(BACKGROUND)
    small = pygame.font.SysFont("segoeui", 17)
    medium = pygame.font.SysFont("segoeui", 27, bold=True)
    title = pygame.font.SysFont("segoeui", 35, bold=True)

    def text(value, position, color=(229, 239, 248), font=small):
        surface.blit(font.render(str(value), True, color), position)

    text("NEURORUN", (30, 20), CYAN, title)
    text(label, (30, 65), (144, 167, 193))
    text(f"SCORE  {state['score']:02d}", (410, 24), font=medium)
    text(f"Collisions  {state['collisions']}", (410, 63), (255, 167, 139))
    road = pygame.Rect(84, 116, 472, 550)
    pygame.draw.rect(surface, (18, 28, 46), road, border_radius=25)
    for x in (98, 542):
        pygame.draw.line(surface, CYAN, (x, 137), (x, 646), 3)
    offset = int(state["elapsed"] * 85) % 65
    for y in range(125 + offset, 650, 65):
        pygame.draw.line(surface, (66, 80, 103), (320, y), (320, min(y + 27, 650)), 3)
    for lane, x in enumerate((202, 438)):
        text("LEFT" if lane == 0 else "RIGHT", (x - 25, 130), (116, 143, 173))
    for obstacle in state["obstacles"]:
        x = (202, 438)[obstacle["lane"]]
        y = int(187 + obstacle["progress"] * 412)
        rect = pygame.Rect(x - 51, y - 28, 102, 56)
        pygame.draw.rect(surface, (255, 112, 115), rect, border_radius=9)
        pygame.draw.rect(surface, (255, 182, 157), rect.inflate(-12, -12), 2, border_radius=6)
        text("BLOCK", (x - 29, y - 12), (34, 19, 36))
    x, y = (202, 438)[state["lane"]], 601
    player_color = (255, 171, 76) if state["flash"] > 0 else CYAN
    pygame.draw.circle(surface, (23, 71, 84), (x, y), 42)
    pygame.draw.rect(surface, player_color, (x - 23, y - 27, 46, 54), border_radius=12)
    pygame.draw.circle(surface, BACKGROUND, (x - 8, y - 9), 4)
    pygame.draw.circle(surface, BACKGROUND, (x + 8, y - 9), 4)
    pygame.draw.line(surface, BACKGROUND, (x - 9, y + 11), (x + 9, y + 11), 3)
    if not state["running"]:
        banner = pygame.Surface((440, 56), pygame.SRCALPHA)
        banner.fill((9, 15, 29, 220))
        surface.blit(banner, (100, 330))
        text("PLAYBACK PAUSED / STOPPED", (139, 343), CYAN, medium)
    text(f"Lane: {'LEFT' if state['lane'] == 0 else 'RIGHT'}", (30, 681), CYAN)
    text("Obstacles follow an independent seeded schedule", (165, 681), (131, 150, 172))
    return surface
