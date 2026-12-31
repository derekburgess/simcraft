"""Inspect actual neighbors on the last committed Simcraft frame."""

import numpy as np
import pygame

from sim import render
from .diagnostics import CYAN, GOLD, MUTED, TEXT
from .overlay import Overlay, draw_readout
from .geometry import compact_bodies
from .relations import MatterGraph, name


def identity(u, i):
    # Same row fingerprint as display_worker.reuse_sprites, including after transfer.
    if i < u.clouds.n:
        return u.clouds.offsets[i].tobytes()
    return compact_bodies(u)[i - u.clouds.n].id


def locate(u, key):
    if isinstance(key, bytes):
        offsets = u.clouds.offsets[: u.clouds.n]
        tag = np.frombuffer(key, dtype=offsets.dtype)
        for i in np.flatnonzero(offsets[:, 0, 0] == tag[0]):
            if offsets[i].tobytes() == key:
                return int(i)
    else:
        for i, body in enumerate(compact_bodies(u)):
            if body.id == key:
                return u.clouds.n + i
    return None


class MatterOverlay(Overlay):
    keys = [
        *render._HOTKEY_ROWS[:-2],
        ('E', 'Toggle matter links'),
        ('LMB', 'Select matter'),
        ('RMB', 'Largest mass'),
        *render._HOTKEY_ROWS[-2:],
    ]

    def __init__(self):
        super().__init__()
        self.enabled = True
        self.markers = []
        self.pick = self.follow = None
        self.lines = []

    def handle(self, event):
        super().handle(event)
        if event.type == pygame.KEYDOWN and event.key == pygame.K_e:
            self.enabled = not self.enabled
        if self.enabled and not self.visible and event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                self.pick = event.pos
            elif event.button == 3:
                self.pick = self.follow = None

    def draw_links(self, screen, visible, offset, rect, size):
        self.lines = []
        self.markers = []
        if not self.enabled:
            return
        worlds = [(u, MatterGraph(u)) for u in visible if u.has_matter() and u.timeline]
        if not worlds:
            self.pick = None
            return
        if self.pick is not None:
            point = np.asarray(self.pick) * rect.size / size + rect.topleft - offset
            closest = None
            for u, g in worlds:
                d = ((g.xy - point) ** 2).sum(axis=1)
                i = int(d.argmin())
                if closest is None or d[i] < closest:
                    self.follow = identity(u, i)
                    closest = d[i]
            self.pick = None

        # The selected object may move to a child world. Never follow a reused row.
        focus = None
        for u, g in worlds:
            index = locate(u, self.follow) if self.follow is not None else None
            root = int(g.mass.argmax()) if index is None else index
            shares = g.overlap(root)
            ids = np.flatnonzero(shares > 0)
            origin = g.xy[root] + offset
            for i in ids:
                tint = render.interpolate_color((17, 41, 56), (64, 152, 170), float(shares[i]))
                pygame.draw.aaline(screen, tint, origin, g.xy[i] + offset)
            self.markers.append((g.xy[root], GOLD if index is not None else CYAN))
            if focus is None or index is not None:
                focus = u, g, root, ids
        u, g, i, ids = focus
        t = u.timeline
        self.lines = [
            (f'Universe {t.record["id"]}    {name(u, i)}', TEXT),
            (f'Mass {g.mass[i]:.2f}    Clock {t.at(t.rate,*g.xy[i]):.3f}x', GOLD),
            (f"{len(ids)} neighbor{'' if len(ids) == 1 else 's'}    mass {g.mass[ids].sum():.2f}", CYAN),
            (f'Matter coupling    {t.run.matter_coupling:g}', MUTED),
        ]

    def draw(self, screen, state, offset, scale):
        for point, color in self.markers:
            pygame.draw.circle(screen, color, (point + offset) * scale, 13, 1)
        clocks = super().draw(screen, state, offset, scale)
        if self.enabled and self.lines:
            top = clocks.bottom + render.UI_HOTKEYS_ROW_SPACING if clocks else render.UI_HOTKEYS_MARGIN
            return draw_readout(screen, self.lines, None, top=top)
