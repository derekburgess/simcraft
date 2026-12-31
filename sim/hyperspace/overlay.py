"""Local clock readout and background grids."""
import numpy as np
import pygame

from sim.render import _get_hotkeys_font, format_years, UI_HOTKEYS_MARGIN, BACKGROUND_COLOR
from .diagnostics import CYAN, GOLD, TEXT, MUTED, Probes


class Overlay:
    def __init__(self):
        self.pause = None
        self.visible = False
        self.probes = Probes()
        self.target = None
        self.pending = None

    @staticmethod
    def advance_years(state, year_rate):
        # Use the same changing years/second as the HUD, even while hidden.
        # A newly spawned timeline has zero elapsed time on its birth tick.
        for universe in state.universes:
            t = universe.timeline
            t.years += t.dt * year_rate

    def handle(self, event):
        if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE and self.pause:
            self.pause()
        if event.type == pygame.KEYDOWN and event.key == pygame.K_t:
            self.visible = not self.visible
        if self.visible and event.type == pygame.MOUSEBUTTONDOWN and event.button in (1, 3):
            self.pending = event.button, event.pos

    @staticmethod
    def draw_grid(screen, t, center):
        """Draw one visible universe in world coordinates before the entity pass."""
        radius = t.model.radius
        grad = np.stack(t.gradient, axis=-1)
        peak = np.hypot(*t.gradient).max()
        mesh = np.stack(t.model.points, axis=-1)
        if peak > 1e-12:
            mesh = mesh + .09*grad/peak
        x, y = mesh[..., 0], mesh[..., 1]
        inside = np.hypot(x, y)*radius <= t.ring.radius_at(np.arctan2(y, x))
        coords = mesh*radius + center
        stride = max(1, len(mesh)//12)
        for lines, mask in ((coords, inside), (coords.swapaxes(0, 1), inside.T)):
            # Find every contiguous run inside the ring in a single pass per axis.
            valid = np.pad(mask[::stride], ((0, 0), (1, 1)))
            rows, edges = np.nonzero(valid[:, 1:] != valid[:, :-1])
            for row, start, end in zip(rows[::2], edges[::2], edges[1::2]):
                if end - start >= 2:
                    segment = lines[row * stride, start:end]
                    pygame.draw.aalines(screen, (40, 85, 112), False, segment.tolist())

    def draw(self, screen, state, offset, scale):
        if not self.visible or not state.universes:
            return
        if self.target not in state.universes:
            self.target = state.universes[0]
        if self.pending:
            button, pos = self.pending
            self.pending = None
            world = np.asarray(pos)/scale - offset
            self.target = min(state.universes, key=lambda u: np.linalg.norm(world-u.barrier.center))
            rel = (world-self.target.barrier.center)/self.target.timeline.model.radius
            self.probes.points[button == 3] = np.clip(rel, -1, 1)
            self.probes.history.clear()

        t = self.target.timeline
        self.probes.read(t, years=True)
        center = (np.asarray(t.ring.center) + offset)*scale
        radius = t.model.radius * np.asarray(scale)
        a, b = self.probes.ages
        lines = []
        for i, color in enumerate((CYAN, GOLD)):
            point = center + radius*self.probes.points[i]
            pygame.draw.circle(screen, color, point, 5, 2)
            lines.append((f'{"AB"[i]}   {self.probes.rates[i]:.3f}x    {format_years(self.probes.ages[i])} years', color))
        difference = a - b
        sign = '-' if difference < 0 else '+' if difference > 0 else ''
        magnitude = abs(difference)
        gap = f'{magnitude:.2f}' if 0 < magnitude < 1 else format_years(magnitude)
        lines.append((f'Difference (A - B)    {sign}{gap} years', TEXT))
        lines.append((f'Mean    {format_years(t.years.mean())} years', TEXT))
        return draw_readout(screen, lines, [d for _, d in self.probes.history])


def draw_readout(screen, lines, history, *, top=UI_HOTKEYS_MARGIN):
    """Draw a readout and return its bounds so the next panel can stack below it."""
    font = _get_hotkeys_font()
    x, y = UI_HOTKEYS_MARGIN, top
    h = font.get_linesize()+1
    w = max(font.size(line)[0] for line, _ in lines)+20
    bounds = pygame.Rect(x, y, w, h*len(lines) + (42 if history is not None else 12))
    pygame.draw.rect(screen, BACKGROUND_COLOR, bounds)
    for i, (line, color) in enumerate(lines):
        screen.blit(font.render(line, True, color), (x+10, y+6+i*h))
    if history is not None and len(history) > 1:
        delta = np.asarray(history)
        mid = y+h*len(lines)+23
        pygame.draw.line(screen, MUTED, (x+10, mid), (x+w-10, mid))
        values = mid - delta*12/max(1e-12, abs(delta).max())
        pygame.draw.aalines(screen, GOLD, False, list(zip(np.linspace(x+10, x+w-10, len(delta)), values)))
    return bounds
