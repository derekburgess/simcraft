"""Interactive drawing of EMG-001. Only the model owns the proposal streams."""

from collections import deque
from math import cos, sin, tau

import numpy as np
import pygame as pg

from sim import render
from sim.config import BACKGROUND_COLOR, SCREEN_WIDTH, SCREEN_HEIGHT, UI_HOTKEYS_MARGIN
from sim.hyperspace.diagnostics import CYAN, GOLD, TEXT, MUTED
from sim.hyperspace.overlay import draw_readout
from sim.emergence.measure import growth
from sim.emergence.model import Dynamics, edges, initialize, stream

N = 256
BETAS = (0, 0.5, 1, 1.5, 2, 3, 4)
SPEEDS = (0.125, 0.25, 0.5, 1, 2, 4, 8, 16)
STATES = (CYAN, GOLD)
KEYS = [
    ('H', 'Toggle this help'),
    ('Q', 'Quit the simulation'),
    ('R', 'Restart this seed'),
    ('SPACE', 'Pause or resume'),
    ('T', 'Toggle graph measurements'),
    ('P / N', 'Previous / next seed'),
    ('← / →', 'Change coupling'),
    ('↓ / ↑', 'Change sweeps per second'),
    ('SCROLL', 'Zoom in and out'),
    ('CLICK', 'Copy seed from readout'),
]
ENTITIES = [
    ('zero', 'Unexcited node'),
    ('one', 'Excited node'),
    ('edge', 'New link'),
    ('swap', 'State exchange'),
]


def miniature(panel, tag, x, y, alpha):
    if tag == 'edge':
        pg.draw.line(panel, (*CYAN, alpha), (x - 7, y), (x + 7, y), 2)
    elif tag == 'swap':
        pg.draw.circle(panel, (*TEXT, alpha), (x, y), 7, 1)
    else:
        pg.draw.circle(panel, (*STATES[tag == 'one'], alpha), (x, y), 4)


class Layout:
    """Sample repulsion in rotating batches. Screen positions never enter Dynamics."""

    def __init__(self, seed, graph):
        rng = stream(N, seed, 7)
        self.xy = np.array([(cos(i * tau / N), sin(i * tau / N)) for i in rng.sample(range(N), N)])
        self.velocity = np.zeros_like(self.xy)
        self.phase = 0
        for _ in range(80):
            self.relax(graph)

    def relax(self, graph):
        p = self.xy
        # Offset pairs apply opposite forces and exclude the node itself.
        offsets = 1 + self.phase + np.arange(16) * 8
        self.phase = (self.phase + 1) % 8
        other = (np.arange(N)[:, None] + np.r_[offsets, -offsets]) % N
        gap = p[:, None, :] - p[other]
        dist2 = np.einsum('ijk,ijk->ij', gap, gap)
        repel = np.einsum('ijk,ij->ik', gap, 1 / (0.0007 + dist2))
        pull = p[np.asarray(graph)].mean(axis=1) - p
        self.velocity = 0.72 * self.velocity + 0.024 * pull + 0.00049 * repel - 0.007 * p
        p += self.velocity
        p -= p.mean(axis=0)
        p /= np.maximum(1, np.linalg.norm(p, axis=1, keepdims=True))


class Session:
    def __init__(self):
        self.seed = 13001
        self.beta = BETAS.index(2)
        self.speed = SPEEDS.index(1)
        self.paused = False
        self.visible = False
        self.reset()

    def reset(self):
        initial, _ = initialize(N, self.seed)
        self.model = Dynamics(initial, self.seed, BETAS[self.beta])
        self.layout = Layout(self.seed, initial.g)
        self.roots = stream(N, self.seed, 5).sample(range(N), 32)
        self.credit = self.elapsed = self.layout_time = 0.0
        self.attempts = 0
        self.flashes = {}
        self.history = deque(maxlen=121)
        self.measure()

    def measure(self):
        s = self.model.snapshot()
        self.profile = growth(s.g, self.roots)
        self.history.append(s.h / (2 * N))

    def advance(self, dt):
        if self.paused:
            return
        self.elapsed += dt
        self.credit += dt * N * SPEEDS[self.speed]
        count = int(self.credit + 1e-9)
        self.credit -= count
        self.flashes = {k: v for k, v in self.flashes.items() if v > self.elapsed}
        m = self.model
        for _ in range(count):
            if m.attempt(m.rng.randrange(N)):
                path, _ = m.last
                if len(path) == 2:
                    for i in path:
                        self.flashes[i] = self.elapsed + 0.24
                else:
                    a, b, c, d = path
                    for x, y in ((a, c), (b, d)):
                        self.flashes[min(x, y), max(x, y)] = self.elapsed + 0.20
            self.attempts += 1
            if self.attempts % N == 0:
                m.sweeps += 1
                self.measure()
        self.layout_time += dt
        while self.layout_time >= 1 / 30:
            self.layout.relax(m.g)
            self.layout_time -= 1 / 30

    def control(self, key):
        if key == pg.K_SPACE:
            self.paused = not self.paused
        elif key in (pg.K_r, pg.K_n, pg.K_p):
            self.seed = max(0, self.seed + (key == pg.K_n) - (key == pg.K_p))
            self.reset()
        elif key in (pg.K_LEFT, pg.K_RIGHT):
            self.beta = min(len(BETAS) - 1, max(0, self.beta + (1 if key == pg.K_RIGHT else -1)))
            self.model.beta = BETAS[self.beta]
        elif key in (pg.K_UP, pg.K_DOWN):
            self.speed = min(len(SPEEDS) - 1, max(0, self.speed + (1 if key == pg.K_UP else -1)))

    def handle(self, event):
        if event.type == pg.KEYDOWN:
            if event.key == pg.K_t:
                self.visible = not self.visible
            elif event.key != pg.K_r:  # The shared loop resets the camera and model together.
                self.control(event.key)

    def draw_world(self, target, offset, view, size):
        """Use the same world surface, camera and scale as the universe renderer."""
        radius = max(1, min(size[0] * 0.41, (size[1] - 100) * 0.47))
        center = np.array([SCREEN_WIDTH / 2, SCREEN_HEIGHT / 2 - 30]) + offset
        points = np.rint(self.layout.xy * radius + center).astype(int)
        cursor = np.asarray(pg.mouse.get_pos()) * view.size / size + view.topleft
        distance = ((points - cursor) ** 2).sum(axis=1)
        node = int(distance.argmin())
        self.focus = node if distance[node] < (14 * view.width / size[0]) ** 2 else None
        q = self.model.q
        for a, b in edges(self.model.g):
            color = (
                (29, 62, 80)
                if q[a] != q[b]
                else render.interpolate_color(BACKGROUND_COLOR, STATES[q[a]], 0.32)
            )
            left = self.flashes.get((a, b), 0) - self.elapsed
            if left > 0:
                color = render.interpolate_color(color, CYAN, min(1, left * 5))
            pg.draw.aaline(target, color, points[a], points[b])
        if self.focus is not None:
            for b in self.model.g[self.focus]:
                pg.draw.line(target, TEXT, points[self.focus], points[b], 2)
        for i, point in enumerate(points):
            pg.draw.circle(target, BACKGROUND_COLOR, point, 6)
            pg.draw.circle(target, STATES[q[i]], point, 4)
            left = self.flashes.get(i, 0) - self.elapsed
            if left > 0:
                pg.draw.circle(
                    target,
                    render.interpolate_color(BACKGROUND_COLOR, TEXT, left * 4),
                    point,
                    int(14 - 20 * left),
                    1,
                )
            if i == self.focus:
                pg.draw.circle(target, TEXT, point, 8, 1)

    def draw(self, screen, state, offset, scale):
        """Screen-space details use the same inspector as the clock probes."""
        m = self.model
        if self.visible:
            profile = self.profile
            fit = profile['fits']['20']
            growth = 'Usable' if fit['usable'] else 'Unresolved'
            counts = m.counts
            rates = [f'{counts[i+2]/counts[i]:.1%}' if counts[i] else '–' for i in (0, 3)]
            lines = [
                (f'EMG-001    {N} nodes    {2*N} links', TEXT),
                (f'Excitation    {sum(m.q)} / {N//2}', CYAN),
                (f'Accepted    exchange {rates[0]}    rewire {rates[1]}', TEXT),
                (f'Sweep {m.sweeps}    32 roots    median {profile["distances"][2]} hops', TEXT),
                (f'Within 3 hops    {profile["ball"][3]:.1f} nodes', TEXT),
                (f'Growth    {growth}    {len(fit["r"])} eligible radii', MUTED),
                (f'Mismatch    {m.h} / {2*N} links', GOLD),
            ]
            draw_readout(screen, lines, self.history)
        if self.focus is not None:
            i = self.focus
            text = f'Node {i}    q = {m.q[i]}    Links   ' + ', '.join(map(str, m.g[i]))
            label = render._get_hotkeys_font().render(text, True, TEXT, BACKGROUND_COLOR)
            screen.blit(label, (UI_HOTKEYS_MARGIN, screen.get_height() - 100))

    def draw_stats(self, screen, fps, flash):
        cells = [
            f'FPS: {fps:.0f}',
            f'SWEEPS: {self.attempts/N:.2f}',
            f'COUPLING: {self.model.beta:g}',
            f'SPEED: {SPEEDS[self.speed]:g}/s',
            f'MISMATCH: {self.model.h/(2*N):.1%}',
        ]
        render.draw_stat_row(screen, cells, f'SEED: {self.seed}', flash, compact=True)

    @staticmethod
    def draw_help(screen, alpha):
        render.draw_hotkeys(screen, alpha, rows=KEYS, entities=ENTITIES, mini=miniature)
