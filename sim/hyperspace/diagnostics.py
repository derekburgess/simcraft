"""Display a sampled field and its downhill gradient without changing the world."""
from collections import deque

import numpy as np
import pygame

from sim.resources import CapacityStop
from .geometry import MODES
from .temporal import interpolate

SIDE = 680
ORIGIN = (32, 76)
BG = (3, 12, 24)
TEXT = (220, 235, 255)
MUTED = (146, 174, 208)
CYAN = (92, 224, 231)
GOLD = (255, 197, 101)


def pixels(x, y):
    return np.stack((x+1, y+1), axis=-1) * ((SIDE-1)/2)


class Probes:
    def __init__(self):
        self.points = [(-.5, 0.), (.5, 0.)]
        self.history = deque(maxlen=300)
        self.timeline = None

    def move(self, button, pos):
        x, y = ((a-b)*2/(SIDE-1)-1 for a, b in zip(pos, ORIGIN))
        if button in (1, 3) and max(abs(x), abs(y)) <= 1:
            self.points[button == 3] = (x, y)
            self.history.clear()

    def read(self, timeline, *, years=False):
        if timeline is not self.timeline:
            self.history.clear()
            self.timeline = timeline
        coords = np.asarray(self.points).T
        self.ages = interpolate(timeline.years if years else timeline.age, *coords)
        self.rates = interpolate(timeline.rate, *coords)
        difference = self.ages[0] - self.ages[1]
        if not self.history or self.history[-1][0] != timeline.time:
            self.history.append((timeline.time, difference))

    def draw(self, screen, font):
        for i, (point, color) in enumerate(zip(self.points, (CYAN, GOLD))):
            center = np.asarray(ORIGIN) + pixels(*point)
            pygame.draw.circle(screen, BG, center, 9)
            pygame.draw.circle(screen, color, center, 9, 2)
            letter = 'AB'[i]
            screen.blit(font.render(letter, True, color), center + (12, -12))
            text = f'{letter}   {self.rates[i]:.3f}×    {self.ages[i]:.4f} s'
            screen.blit(font.render(text, True, color), (744, 416 + i*26))
        diff = self.history[-1][1]
        screen.blit(font.render(f'A - B    {diff:+.5f} s', True, TEXT), (744, 470))
        pygame.draw.line(screen, MUTED, (744, 543), (998, 543))
        if len(self.history) > 1:
            y = np.array([d for t, d in self.history])
            y = 543 - 34*y/max(1e-12, abs(y).max())
            pygame.draw.aalines(screen, GOLD, False, list(zip(np.linspace(744, 998, len(y)), y)))


def clock_field(timeline, points, field):
    values = {'rate': timeline.rate, 'age': timeline.age, 'depth': timeline.previous}[field]
    sampled = interpolate(values, *points)
    dy, dx = np.gradient(sampled, 2*timeline.model.radius/(len(sampled)-1))
    return sampled, dx, dy


def draw(screen, font, title, model, mode, field, count, index, paused, show_sites, gain, probes):
    screen.fill(BG)
    timeline = probes.timeline
    if field in model.controls:
        f, dx, dy = model.sample(field)
    else:
        f, dx, dy = clock_field(timeline, model.points, field)
    lo, hi = f.min(), f.max()
    # Constant fields may differ in the last bit across samples.
    span = hi - lo
    scale = max(abs(lo), abs(hi))
    z = (f - lo) / span if span > 1e-12 * scale else np.zeros_like(f)
    if field == 'potential':
        z = 1 - z if span > 1e-12 * scale else z
    colors = np.array([[5, 17, 37], [18, 52, 101], [13, 130, 150], [123, 207, 193], [255, 197, 101]])
    image = np.stack([np.interp(z, np.linspace(0, 1, len(colors)), c) for c in colors.T], axis=-1)
    heat = pygame.surfarray.make_surface(image.transpose(1, 0, 2).astype(np.uint8))
    layer = pygame.transform.smoothscale(heat, (SIDE, SIDE))
    x, y = model.points
    # Display displacement only. Suppress roundoff amplification on flat data.
    grad = np.hypot(dx, dy).max()
    factor = gain / grad if grad and span > 1e-12 * scale else 0.
    mesh = pixels(x - factor*dx, y - factor*dy)
    stride = max(1, (len(x)-1)//16)
    for lines in (mesh, mesh.transpose(1, 0, 2)):
        for line in lines[::stride]:
            pygame.draw.aalines(layer, (62, 137, 173), False, line.tolist())
    if show_sites:
        for point in pixels(*model.sites).reshape(-1, 2):
            pygame.draw.circle(layer, GOLD, point, 2)
    for point in pixels(*model.xy):
        pygame.draw.circle(layer, TEXT, point, 1)
    screen.blit(layer, ORIGIN)
    screen.blit(title.render('Hyperspace   /   ' + field.capitalize(), True, TEXT), (32, 24))
    screen.blit(font.render('PAUSED' if paused else 'LIVE', True, GOLD if paused else CYAN), (640, 36))
    features = timeline.flags
    law = 'relational' if 'relational' in features else 'local' if 'local' in features else 'global'
    rows = [
        (f'UNIVERSE   {index+1} / {count}    ·    {law}', CYAN),
        (f'Tick time    {timeline.time:.3f} s', TEXT),
        (f'Mean age    {timeline.age.mean():.3f} s', TEXT),
        (f'Descendants    {timeline.record["descendants"]}', MUTED),
        (f'Spatial preview    {mode}', TEXT),
        (f'Min    {lo:.5g}     Max    {hi:.5g}', MUTED),
        (f'Peak slope    {grad:.4g} / px', MUTED),
        ('', TEXT), ('CLOCKS    /    rate and age', CYAN),
        ('Left click A    ·    Right click B', MUTED)]
    probes.draw(screen, font)
    for i, line in enumerate(['Space    pause / resume', 'Tab    next universe',
                             'M    preview basis    F    field', 'C    controls    Q    quit']):
        screen.blit(font.render(line, True, TEXT), (744, 620+32*i))
    for i, (label, color) in enumerate(rows):
        screen.blit(font.render(label, True, color), (744, 76 + 32*i))


def view(state, model, mode, alpha, hz, gain, run, dt):
    probes = Probes()

    pygame.init()
    screen = pygame.display.set_mode((1030, 790))
    pygame.display.set_caption('Simcraft  /  Hyperspace')
    font = pygame.font.SysFont('notosans', 17)
    title = pygame.font.SysFont('notosans', 26, bold=True)
    clock = pygame.time.Clock()
    ticker = []
    paused = sites = False
    index = field = 0
    fields = ('rate', 'age', 'depth', 'potential', 'mass', 'vacuum', 'weight')
    modes = list(MODES)
    if alpha is not None:
        mode = f'alpha = {alpha:g}'
        modes.append(mode)
    dirty = True
    elapsed = 0.
    try:
        while state.universes:
            elapsed += clock.tick(max(1, round(1/dt))) / 1000
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                if event.type == pygame.MOUSEBUTTONDOWN:
                    probes.move(event.button, event.pos)
                    dirty = True
                if event.type != pygame.KEYDOWN:
                    continue
                dirty = True
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    return
                if event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_c:
                    sites = not sites
                elif event.key == pygame.K_TAB:
                    index += 1
                elif event.key == pygame.K_m:
                    mode = modes[(modes.index(mode) + 1) % len(modes)]
                elif event.key == pygame.K_f:
                    field = (field + 1) % len(fields)
            if not paused:
                try:
                    run.step(state, ticker, dt)
                except CapacityStop as error:
                    paused = True
                    pygame.display.set_caption(f'Paused: {error} — restart with higher limits')
            if not state.universes:
                break
            index %= len(state.universes)
            probes.read(state.universes[index].timeline)
            if dirty or (not paused and elapsed >= 1/hz):
                model.update(state.universes[index], mode, alpha if mode not in MODES else None)
                draw(screen, font, title, model, mode, fields[field], len(state.universes),
                     index, paused, sites, gain, probes)
                pygame.display.flip()
                dirty = False
                elapsed = 0.
    finally:
        pygame.quit()
