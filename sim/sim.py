"""Simcraft main loop: input, timing, heat death. All physics lives in
sim.physics (stepping), sim.entities / sim.barrier / sim.fields (state), sim.gravity
(cloud gravity backends); all drawing in sim.render.
"""
import math
import subprocess
from time import perf_counter

import pygame

from sim.config import *
from sim import physics, resources
from sim import render
from sim.render import WorldRenderer, draw_stats, draw_ticker, draw_elements, draw_hotkeys, hotkeys_alpha
from sim.rng import generate, MIN as RNG_MIN, MAX as RNG_MAX


def copy_to_clipboard(text):
    """Best-effort clipboard copy: SDL's clipboard first (works on X11/Wayland/etc. when a
    window exists), then the common CLI tools."""
    try:
        pygame.scrap.init()
        pygame.scrap.put_text(text)
        return True
    except Exception:
        pass
    for cmd in (["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "-ib"]):
        try:
            subprocess.run(cmd, input=text.encode(), check=True, timeout=2,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        except Exception:
            continue
    return False


def screen_to_world(screen_x, screen_y, zoom, view_center_x, view_center_y):
    screen_w, screen_h = pygame.display.get_surface().get_size()
    view_w = screen_w / zoom
    view_h = screen_h / zoom
    view_left = view_center_x - view_w / 2
    view_top = view_center_y - view_h / 2
    world_x = view_left + screen_x / zoom
    world_y = view_top + screen_y / zoom
    return world_x, world_y


def handle_input(zoom, view_center_x, view_center_y, target_zoom, target_center_x, target_center_y, overlay=None):
    """Wheel input adjusts the zoom/center TARGETS; the loop eases the displayed view toward
    them each frame, so rapid ticks accumulate into one continuous glide instead of hard
    cuts. The cursor's world point is computed against the CURRENT (displayed) view — the
    thing the user is actually pointing at."""
    running = True
    toggle_ticker = False
    toggle_barrier = False
    toggle_hotkeys = False
    toggle_gravity_waves = False
    reset_requested = False
    copy_rng = False

    for event in pygame.event.get():
        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_q):
            running = False
        if event.type == pygame.KEYDOWN and event.key == pygame.K_l:
            toggle_ticker = True
        if event.type == pygame.KEYDOWN and event.key == pygame.K_b:
            toggle_barrier = True
        if event.type == pygame.KEYDOWN and event.key == pygame.K_h:
            toggle_hotkeys = True
        if event.type == pygame.KEYDOWN and event.key == pygame.K_g:
            toggle_gravity_waves = True
        if event.type == pygame.KEYDOWN and event.key == pygame.K_r:
            reset_requested = True
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if render.RNG_CELL_RECT is not None and render.RNG_CELL_RECT.collidepoint(event.pos):
                copy_rng = True
        if overlay is not None and not copy_rng:
            overlay.handle(event)
        if event.type == pygame.MOUSEWHEEL:
            mouse_sx, mouse_sy = pygame.mouse.get_pos()
            world_x, world_y = screen_to_world(mouse_sx, mouse_sy, zoom, view_center_x, view_center_y)
            old_target = target_zoom
            target_zoom = max(ZOOM_MIN, min(ZOOM_MAX, target_zoom * ZOOM_STEP_FACTOR ** event.y))
            if target_zoom != old_target:
                # The world point under the cursor becomes the new view center, zooming in
                # OR out — no forced recentering (the renderer clamps the view at the wide
                # end, so zoomed way out you see the whole scene regardless of center).
                target_center_x = world_x
                target_center_y = world_y

    return (running, target_zoom, target_center_x, target_center_y,
            toggle_ticker, toggle_barrier, toggle_hotkeys, toggle_gravity_waves,
            reset_requested, copy_rng)


def physics_ticks(elapsed_ms, remainder):
    """Convert SDL milliseconds to whole ticks, carrying thousandths of a tick."""
    ticks, remainder = divmod(remainder + elapsed_ms * PHYSICS_HZ, 1000)
    return min(ticks, MAX_CATCHUP_STEPS), remainder


def ticks_within_frame(ticks):
    """Allow a due tick, then catch up only while another tick fits the frame budget."""
    tick_start = perf_counter()
    deadline = tick_start + 1.0 / TARGET_FPS
    for i in range(ticks):
        yield i
        now = perf_counter()
        tick_cost = now - tick_start
        if now + tick_cost > deadline:
            break
        tick_start = now


def step_multiverse(state, ticker, delta_time, *, experiment=None):
    """Route attached states through their clock owner, including lineage updates."""
    owner = state.experiment if experiment is None else experiment
    if owner is not None:
        return owner.step(state, ticker, delta_time)
    if any(u.timeline is not None for u in state.universes):
        raise ValueError('Attach the experiment before stepping a clocked multiverse')
    _step_multiverse(state, ticker, delta_time)


def _step_multiverse(state, ticker, delta_time, *, experiment=None):
    from sim.hyperspace.temporal import advance_lifetimes
    drafts = None
    if experiment is not None:
        drafts = [u.timeline.prepare(u, delta_time) for u in state.universes]
    if state.ledger is not None:
        state.ledger.begin(state)
    try:
        advance_lifetimes(state.universes, delta_time, timelines=drafts)
    except Exception:
        if state.ledger is not None:
            state.ledger.abort()
        raise
    if experiment is not None:
        for u, draft in zip(state.universes, drafts):
            u.timeline.commit(draft)
        experiment.elapsed += delta_time
    for universe in state.universes:
        if universe.vacuum.escape is None:
            universe.barrier.update_deformation(universe, delta_time)
        try:
            physics.step(universe, universe.barrier, delta_time, clocks_advanced=True)
        except resources.CapacityStop as exc:
            if exc.details['world'] is None:
                exc.details['world'] = resources.world_id(universe)
            raise

    # A sufficiently massive black hole opens a new universe (capped) outside the existing ones.
    physics.process_universe_spawns(state)
    if experiment:
        worlds = state.universes
        experiment.peak_rows = max(experiment.peak_rows, sum(u.clouds.n for u in worlds))
        for u in worlds:
            stats = resources.metrics(u)
            stats['peak_rows'] = max(stats['peak_rows'], u.clouds.n)
    if experiment and experiment.policy.bounded:
        resources.enforce(worlds, experiment.policy)
    else:
        physics.enforce_total_cloud_cap(state)

    # Dark flow: the whole cluster drifts toward its mass-weighted centroid; then
    # keep universes from overlapping (larger shoves smaller aside).
    physics.apply_dark_flow(state, delta_time)
    physics.resolve_barrier_overlaps(state, delta_time)

    # A universe that runs out of matter is removed (its final events and an epitaph
    # pass to the ticker), freeing a slot for a future spawn.
    final_events = physics.reap_dead_universes(state)
    physics.prune_child_links(state)
    history = experiment.history if experiment else None
    if history is not None:
        draft = history.prepare(state.universes, experiment.ticks+1)
    if state.ledger is not None:
        state.ledger.finish(state, delta_time, experiment=experiment)

    if history is not None:
        history.commit(draft)

    # Drain each universe's astrophysical events into the HUD ticker; identical
    # events landing within a beat coalesce into one line (shown without a count).
    # Entries are dropped once they've fully faded — no scrollback to preserve them for.
    logs = [u.event_log for u in state.universes]
    if final_events:
        logs.append(final_events)
    for log in logs:
        for text in log:
            if ticker and ticker[-1][0] == text and ticker[-1][1] < 1.0:
                ticker[-1][2] += 1
            else:
                ticker.append([text, 0.0, 1])
        log.clear()
    for entry in ticker:
        entry[1] += delta_time
    ticker[:] = [e for e in ticker if e[1] < UI_TICKER_LIFETIME]


def run_simulation(screen, state, experiment=None, *, worker=False, graph=None):
    from sim.display_worker import DisplayWorker, advance, reuse_sprites
    owner = None
    try:
        from sim.hyperspace.evolution import Experiment
        from sim.hyperspace.overlay import Overlay
        if graph is None:
            if experiment is None:
                experiment = Experiment('coupled')
            if experiment.emergence:
                from sim.hyperspace.matter_overlay import MatterOverlay
                overlay = MatterOverlay()
            else:
                overlay = Overlay()
            experiment.attach(state)
        else:
            overlay = graph
        if worker and graph is None:
            try:
                owner = DisplayWorker(state)
                overlay.pause = owner.pause
            except (OSError, RuntimeError) as exc:
                print(f"Worker unavailable, running inline ({exc})")
        running = True
        clock = pygame.time.Clock()
        current_year = 0.0
        last_frame_time = pygame.time.get_ticks()
        tick_remainder = 0
        heat_death_timer = 0.0
        zoom = 1.0
        view_center_x = SCREEN_WIDTH / 2.0
        view_center_y = SCREEN_HEIGHT / 2.0
        target_zoom = zoom
        target_center_x = view_center_x
        target_center_y = view_center_y
        renderer = WorldRenderer()
        pacing = resources.Pacing(TARGET_FPS)
        if graph is None:
            experiment.pacing = pacing
        title = pygame.display.get_caption()[0]
        if graph is None and experiment.policy.bounded:
            p = experiment.policy
            title = f'Simcraft | rows {p.local}/{p.total} worlds {p.universes} holes {p.holes}'
        warning = None
        show_ticker = False  # start quiet; [L] brings the event log up
        show_barrier = True
        show_gravity_waves = True
        show_hotkeys = True
        hotkeys_age = 0.0  # seconds since last shown; drives the fade in hotkeys_alpha()
        ticker = []  # [text, age, count] event lines, newest last; dropped once faded (no scrollback)
        rng_number = None
        rng_flash = 0.0  # copied-to-clipboard flash on the RNG cell, 1 → 0

        while running:
            current_time = pygame.time.get_ticks()
            elapsed_ms = max(0, current_time - last_frame_time)
            delta_time = min(elapsed_ms / 1000.0, MAX_DELTA_TIME)
            last_frame_time = current_time

            (running, target_zoom, target_center_x, target_center_y,
             toggle_ticker, toggle_barrier, toggle_hotkeys, toggle_gravity_waves,
             reset_requested, copy_rng) = handle_input(
                zoom, view_center_x, view_center_y, target_zoom, target_center_x, target_center_y, overlay)
            if not running:
                break

            # Ease the displayed view toward its targets (zoom in log space so the glide is
            # perceptually uniform), snapping when close so the zoom==1.0 fast path re-engages.
            blend = 1.0 - math.exp(-ZOOM_SMOOTH_RATE * delta_time)
            zoom = math.exp(math.log(zoom) + (math.log(target_zoom) - math.log(zoom)) * blend)
            view_center_x += (target_center_x - view_center_x) * blend
            view_center_y += (target_center_y - view_center_y) * blend
            if abs(zoom - target_zoom) < 0.001:
                zoom = target_zoom
            if abs(view_center_x - target_center_x) < 0.1 and abs(view_center_y - target_center_y) < 0.1:
                view_center_x, view_center_y = target_center_x, target_center_y
            if toggle_ticker:
                show_ticker = not show_ticker
            if toggle_barrier:
                show_barrier = not show_barrier
            if toggle_gravity_waves:
                show_gravity_waves = not show_gravity_waves
            if toggle_hotkeys:
                show_hotkeys = not show_hotkeys
                if show_hotkeys:
                    hotkeys_age = 0.0
            if copy_rng and rng_number is not None:
                if copy_to_clipboard(str(rng_number)):
                    rng_flash = 1.0

            rng_flash = max(0.0, rng_flash - 2.0 * delta_time)

            due = (elapsed_ms * PHYSICS_HZ + tick_remainder) // 1000
            computed = 0
            started = perf_counter()
            ticks, tick_remainder = physics_ticks(elapsed_ms, tick_remainder)
            reset_reason = None
            if graph is not None:
                if reset_requested:
                    graph.reset()
                graph.advance(delta_time)
                computed = due = int(not graph.paused)
            elif owner:
                if reset_requested:
                    reset_reason = ("Manual reset", b'manual-reset')
                packet = owner.poll(0 if reset_requested else due,
                                    bool(experiment.stop_reason or reset_requested))
                cost = 0.
                if packet:
                    new, ticker, computed, cost, current_year, automatic = packet
                    reset_reason = reset_reason or automatic
                    new.entropy_pool = state.entropy_pool
                    reuse_sprites(state, new)
                    state, experiment = new, new.experiment
                    if overlay.target is not None:
                        key = overlay.target.timeline.record['id']
                        overlay.target = next((u for u in state.universes if u.timeline.record['id'] == key), None)
                    if experiment.stop_reason:
                        reason = f'Paused: {experiment.stop_reason}   R restart or relaunch with higher limits'
                        warning = render._get_hotkeys_font().render(reason, True, (255, 216, 156), BACKGROUND_COLOR)
                due = computed + owner.dropped
            elif reset_requested:
                reset_reason = ("Manual reset", b'manual-reset')
            elif not experiment.stop_reason:
                for _ in ticks_within_frame(ticks):
                    try:
                        current_year, heat_death_timer, reset_reason = advance(
                            state, ticker, current_year, heat_death_timer)
                    except resources.CapacityStop as exc:
                        reason = f'Paused: {exc}   R restart or relaunch with higher limits'
                        print(reason)
                        warning = render._get_hotkeys_font().render(reason, True, (255, 216, 156), BACKGROUND_COLOR)
                        break
                    computed += 1
                    if reset_reason:
                        break

            if graph is None and (experiment.stop_reason or reset_reason):
                due = computed
            if not owner:
                cost = perf_counter() - started
            if graph is None:
                state.entropy_pool.fold_frame(state, current_time, clock.get_rawtime())
            if reset_reason:
                reason, fold_tag = reset_reason
                print(f"{reason} at year {current_year}")
                entropy_pool = state.entropy_pool
                entropy_pool.fold(fold_tag)
                if experiment.emergence:
                    overlay.pick = overlay.follow = None
                if owner:
                    owner.restart()
                    overlay.target = None
                    overlay.probes.history.clear()
                else:
                    state = physics.initialize_state()
                    experiment.attach(state)
                pacing = experiment.pacing = resources.Pacing(TARGET_FPS)
                warning = None
                state.entropy_pool = entropy_pool  # the pool remembers past universes
            if reset_reason or (graph is not None and reset_requested):
                tick_remainder = 0
                current_year = 0.0
                zoom = target_zoom = 1.0
                view_center_x = target_center_x = SCREEN_WIDTH / 2.0
                view_center_y = target_center_y = SCREEN_HEIGHT / 2.0
                heat_death_timer = 0.0

            hotkeys_age += delta_time
            now = perf_counter()
            if not pacing.due(now):
                pacing.sample(elapsed_ms/1000, cost, computed, None, due-computed)
                clock.tick(TARGET_FPS)
                continue
            renderer.render(screen, state, zoom, view_center_x, view_center_y, show_barrier,
                            show_gravity_waves, overlay=overlay, scene=graph)
            fps = pacing.report.get("fps", clock.get_fps())
            if graph is not None:
                rng_number = graph.seed
                graph.draw_stats(screen, fps, rng_flash)
            else:
                # Fresh RNG output every frame, drawn from the running entropy pool.
                try:
                    rng_number = generate(state.entropy_pool, RNG_MIN, RNG_MAX)['random_number']
                except Exception as rng_err:
                    print(f"HUD RNG failed: {rng_err}")
                    rng_number = None
                if show_ticker:
                    draw_ticker(screen, ticker)
                draw_stats(screen, fps, current_year, len(state.universes), state.entity_count(),
                           rng_number, state.mean_metallicity(), rng_flash)

            # Help overlay: hotkeys + entity key (top right) and the element inventory row
            # (above the stats table) show and fade together.
            if show_hotkeys:
                alpha = hotkeys_alpha(hotkeys_age)
                if alpha <= 0:
                    show_hotkeys = False
                elif graph is not None:
                    graph.draw_help(screen, alpha)
                else:
                    if experiment.emergence:
                        draw_hotkeys(screen, alpha, rows=overlay.keys)
                    else:
                        draw_hotkeys(screen, alpha)
                    draw_elements(screen, state.present_elements(), alpha)

            if (owner and owner.paused) or (graph is not None and graph.paused):
                screen.blit(render._get_hotkeys_font().render("Paused", True, (255, 216, 156)), (10, 10))
            if warning is not None:
                screen.blit(warning, (10, screen.get_height()//2))
            pygame.display.flip()
            previous = pacing.report
            pacing.sample(elapsed_ms/1000, cost, computed, perf_counter()-now, due-computed)
            if pacing.report is not previous and graph is None:
                m = pacing.report
                backend = owner.backend if owner else physics.gravity.backend_name()
                detail = ''
                if owner:
                    detail = (f" | snapshot {(perf_counter()-owner.stamp)*1000:.0f} ms"
                              f" transfer {owner.transfer*1000:.1f} ms ack {owner.latency*1000:.1f} ms")
                pygame.display.set_caption(
                    f"{title} | {experiment.policy.mode} {backend} | {m['ticks_s']:.1f} ticks/s "
                    f"{m['speed']:.2f}x | physics {m['physics_ms']:.1f} ms draw {m['draw_ms']:.1f} ms "
                    f"{m['fps']:.0f} fps | {m['discarded']} dropped{detail}")
            clock.tick(TARGET_FPS)

        print("Exited simulation")
        if graph is not None:
            return

        try:
            state.entropy_pool.fold_state(state)
            result = generate(state.entropy_pool, RNG_MIN, RNG_MAX)
            print(f"RANDOM: {result['random_number']}")
        except Exception as rng_err:
            print(f"RNG FAILED: {rng_err}")

    except Exception as e:
        import traceback
        print(f"Error occurred in simulation loop: {e}")
        traceback.print_exc()
    finally:
        if owner:
            owner.close()
        pygame.quit()


def main(initial_state=None, experiment=None):
    worker = False
    graph = None
    if initial_state is None and experiment is None:
        import argparse
        from sim.hyperspace.evolution import Experiment
        parser = argparse.ArgumentParser(description='Simcraft')
        modes = parser.add_mutually_exclusive_group()
        modes.add_argument('--emergence', action=argparse.BooleanOptionalAction, default=True,
                           help='Show matter links and measurements (default)')
        modes.add_argument('--emg-001', action='store_true', help='Open the isolated EMG-001 reference graph')
        parser.add_argument('--matter-coupling', type=float, default=0., metavar='WEIGHT',
                            help='Blend matter-mediated field relaxation into --emergence (0 to 1)')
        resources.options(parser)
        parser.add_argument('--worker', action=argparse.BooleanOptionalAction, default=True,
                            help='Run physics separately (default). Space pauses the worker.')
        args = parser.parse_args()
        if args.matter_coupling and (args.emg_001 or not args.emergence):
            parser.error('--matter-coupling requires --emergence')
        if args.emg_001:
            from sim.emergence_ui import Session
            graph = Session()
        else:
            worker = args.worker
            try:
                experiment = Experiment('coupled', policy=resources.policy_from(args),
                                        emergence=args.emergence, matter_coupling=args.matter_coupling)
            except ValueError as exc:
                parser.error(str(exc))
    pygame.init()
    pygame.display.set_caption("Simcraft | EMG-001" if graph else "A long time ago in a universe far, far away...")
    # RESIZABLE puts the maximize button in the title bar. Rendering happens at the window's
    # actual size (the display surface auto-resizes with the window), so maximizing or
    # fullscreening any aspect ratio fills the window edge-to-edge — no letterbox bars.
    # SCREEN_WIDTH x SCREEN_HEIGHT is only the initial window size.
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.RESIZABLE)
    if graph is not None:
        return run_simulation(screen, None, graph=graph)
    print("Populating space with molecular clouds")
    state = initial_state if initial_state is not None else physics.initialize_state()

    print("Starting simulation")
    run_simulation(screen, state, experiment, worker=worker)


if __name__ == "__main__":
    main()
