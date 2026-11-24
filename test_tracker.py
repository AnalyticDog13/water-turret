"""
test_tracker.py - Hardware-free tests for tracker.py using synthetic frames.

Runs anywhere with OpenCV + numpy (no camera, no display, no servos):

    python test_tracker.py

Every scene contains camera-like noise, a large static red "chair" and a
static red ball-sized decoy (the hardest static distractor: right color,
right shape, right size, but never moves). Timestamps are jittered so
velocity has to come from the real elapsed time.
"""

import math
import sys
import time

import cv2
import numpy as np

from tracker import (ACQUIRING, LEARNING, LOST, SEARCHING, TRACKING,
                     RedObjectTracker, TrackerConfig)

W, H = 640, 480
BALL_BGR = (30, 30, 210)      # saturated red (HSV hue ~0)
CHAIR_BGR = (40, 35, 165)     # darker red furniture
DECOY_XY, DECOY_R = (560, 90), 16
FPS = 60.0


def make_background(seed=0):
    rng = np.random.default_rng(seed)
    low = rng.integers(70, 170, size=(12, 16, 3)).astype(np.uint8)
    bg = cv2.resize(low, (W, H), interpolation=cv2.INTER_CUBIC)
    bg = cv2.addWeighted(bg, 0.5, np.full_like(bg, 120), 0.5, 0)   # muted texture
    bg = cv2.cvtColor(cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)  # no accidental red
    cv2.rectangle(bg, (30, 260), (210, 470), CHAIR_BGR, -1)          # "chair" seat/back
    cv2.rectangle(bg, (40, 140), (70, 260), CHAIR_BGR, -1)
    cv2.circle(bg, DECOY_XY, DECOY_R, BALL_BGR, -1)                  # static red ball decoy
    return bg


class Scene:
    def __init__(self, seed=0, noise=3.0):
        self.bg = make_background(seed)
        self.rng = np.random.default_rng(seed + 1)
        self.noise = noise
        self.t = 0.0

    def frame(self, balls=(), gain=1.0):
        img = self.bg.copy()
        for (x, y, r) in balls:
            cv2.circle(img, (int(round(x)), int(round(y))), int(r), BALL_BGR, -1, lineType=cv2.LINE_AA)
        f = img.astype(np.float32) * gain + self.rng.normal(0, self.noise, img.shape)
        return np.clip(f, 0, 255).astype(np.uint8)

    def tick(self):
        self.t += (1.0 / FPS) * self.rng.uniform(0.8, 1.2)   # jittered frame timing
        return self.t


def learn(tracker, scene, seconds=1.2):
    for _ in range(int(seconds * FPS)):
        r = tracker.update(scene.frame(), scene.tick())
    assert r.status == SEARCHING, f"expected SEARCHING after learning, got {r.status}"


def near_decoy(r):
    pts = [(r.x, r.y), (r.predicted_x, r.predicted_y)]
    return any(px is not None and math.hypot(px - DECOY_XY[0], py - DECOY_XY[1]) < 40 for px, py in pts)


def near_chair(r):
    return r.x is not None and r.x < 220 and r.y > 130


# ---------------------------------------------------------------------------
def test_static_red_objects_ignored():
    sc, tr = Scene(1), RedObjectTracker()
    learn(tr, sc)
    for _ in range(int(3 * FPS)):
        r = tr.update(sc.frame(), sc.tick())
        assert r.status == SEARCHING, f"static scene produced {r.status} at ({r.x}, {r.y})"


def test_moving_ball_acquired_and_tracked():
    sc, tr = Scene(2), RedObjectTracker()
    learn(tr, sc)
    t0, first_track, errs, verrs = sc.t, None, [], []
    vx_true = 300.0
    for i in range(int(1.2 * FPS)):
        t = sc.tick()
        x = 260 + vx_true * (t - t0)
        y = 240 + 60 * math.sin(2.0 * (t - t0))
        vy_true = 120 * math.cos(2.0 * (t - t0))
        r = tr.update(sc.frame([(x, y, 14)]), t)
        assert not near_decoy(r) and not near_chair(r)
        if r.status == TRACKING:
            first_track = i if first_track is None else first_track
            errs.append(math.hypot(r.x - x, r.y - y))
            if i - first_track > 10:
                verrs.append(math.hypot(r.vx - vx_true, r.vy - vy_true))
    assert first_track is not None and first_track <= 4, f"acquired at frame {first_track}"
    med = float(np.median(errs))
    assert med < 2.0, f"median position error {med:.2f} px"
    vmed = float(np.median(verrs))
    assert vmed < 0.1 * vx_true, f"median velocity error {vmed:.1f} px/s"
    return f"acquired after {first_track + 1} frames, median pos err {med:.2f}px, median vel err {vmed:.1f}px/s"


def _track_then(tr, sc, seconds, path):
    t0, r = sc.t, None
    for _ in range(int(seconds * FPS)):
        t = sc.tick()
        r = tr.update(sc.frame([path(t - t0)]), t)
    return r


def test_brief_dropout_keeps_identity():
    sc, tr = Scene(3), RedObjectTracker()
    learn(tr, sc)
    path = lambda s: (250 + 250 * s, 200 + 100 * s, 14)
    r = _track_then(tr, sc, 0.5, path)
    assert r.status == TRACKING
    tid, t0 = r.track_id, sc.t - 0.5
    statuses = []
    for k in range(8):                                  # ~0.13 s with no detection
        r = tr.update(sc.frame(), sc.tick())
        statuses.append(r.status)
        assert r.x is None and r.predicted_x is not None, "missing target must not report a measured position"
        assert not near_decoy(r)
    assert set(statuses) == {LOST}, statuses
    for _ in range(10):
        t = sc.tick()
        r = tr.update(sc.frame([path(t - t0)]), t)
    assert r.status == TRACKING and r.track_id == tid, f"{r.status}, id {r.track_id} vs {tid}"
    return "LOST for 8 frames, resumed with the same track id"


def test_removal_then_reacquisition():
    sc, tr = Scene(4), RedObjectTracker()
    learn(tr, sc)
    r = _track_then(tr, sc, 0.5, lambda s: (300 + 200 * s, 240, 14))
    assert r.status == TRACKING
    tid = r.track_id
    seen, t_removed = [], sc.t
    for _ in range(int(2 * FPS)):
        r = tr.update(sc.frame(), sc.tick())
        seen.append((round(sc.t - t_removed, 2), r.status))
        assert not near_decoy(r) and not near_chair(r)
    assert r.status == SEARCHING
    lost_for = max(dt for dt, s in seen if s == LOST)
    r = _track_then(tr, sc, 0.3, lambda s: (400 - 250 * s, 300, 14))
    assert r.status == TRACKING and r.track_id != tid
    return f"LOST for {lost_for:.2f}s then SEARCHING; reacquired as new track {r.track_id}"


def test_brief_pause_keeps_target():
    sc, tr = Scene(5), RedObjectTracker()
    learn(tr, sc)
    r = _track_then(tr, sc, 0.5, lambda s: (250 + 200 * s, 240, 14))
    assert r.status == TRACKING
    tid, xs, ys = r.track_id, r.x, r.y
    for _ in range(int(1.0 * FPS)):                     # pause 1.0 s (< 1.5 s timeout)
        r = tr.update(sc.frame([(xs, ys, 14)]), sc.tick())
        assert r.status == TRACKING, f"dropped briefly paused target: {r.status}"
    r = _track_then(tr, sc, 0.3, lambda s: (xs + 200 * s, ys, 14))
    assert r.status == TRACKING and r.track_id == tid
    return "kept same target through a 1.0 s pause"


def test_stationary_target_released_and_not_reacquired():
    sc, tr = Scene(10), RedObjectTracker()
    learn(tr, sc)
    r = _track_then(tr, sc, 0.5, lambda s: (250 + 200 * s, 240, 14))
    assert r.status == TRACKING
    tid, xs, ys = r.track_id, r.x, r.y
    t_stop, released_at = sc.t, None
    for _ in range(int(5 * FPS)):                       # stays still for 5 s
        r = tr.update(sc.frame([(xs, ys, 14)]), sc.tick())
        if released_at is None and r.status == SEARCHING:
            released_at = sc.t - t_stop
        if released_at is not None:
            assert r.status == SEARCHING, f"re-acquired the static object: {r.status}"
    assert released_at is not None and 1.4 < released_at < 1.8, f"released at {released_at}"
    r = _track_then(tr, sc, 0.3, lambda s: (xs + 200 * s, ys - 100 * s, 14))   # it moves again
    assert r.status == TRACKING and r.track_id != tid
    return f"released after {released_at:.2f}s still, stayed SEARCHING, re-acquired when moved"


def test_new_static_object_does_not_hold_lock():
    sc, tr = Scene(11), RedObjectTracker()
    learn(tr, sc)
    statuses = []
    for _ in range(int(4 * FPS)):                       # red object placed in the scene and left there
        r = tr.update(sc.frame([(420, 330, 16)]), sc.tick())
        statuses.append(r.status)
    assert statuses[-1] == SEARCHING and all(s == SEARCHING for s in statuses[-int(2 * FPS):]), \
        "new static object still locked"
    return f"locked for {sum(s != SEARCHING for s in statuses) / FPS:.2f}s, then released for good"


def test_second_moving_object_does_not_steal_track():
    sc, tr = Scene(6), RedObjectTracker()
    learn(tr, sc)
    pa = lambda s: (260 + 150 * s, 380 - 50 * s, 14)
    r = _track_then(tr, sc, 0.4, pa)
    tid, t0 = r.track_id, sc.t - 0.4
    for _ in range(int(1.0 * FPS)):
        t = sc.tick()
        s = t - t0
        ax, ay, _ = pa(s)
        bx, by = 620 - 200 * (s - 0.4), 120 + 30 * (s - 0.4)   # second red object, ~250 px away
        r = tr.update(sc.frame([pa(s), (bx, by, 18)]), t)
        assert r.status == TRACKING and r.track_id == tid
        assert math.hypot(r.x - ax, r.y - ay) < 6, "track jumped to the other object"


def test_ball_passing_near_static_decoy():
    sc, tr = Scene(7), RedObjectTracker()
    learn(tr, sc)
    t0 = sc.t
    for _ in range(int(1.0 * FPS)):
        t = sc.tick()
        x, y = 380 + 250 * (t - t0), 135                 # passes ~45 px below the decoy centre
        r = tr.update(sc.frame([(x, y, 14)]), t)
        if r.status == TRACKING:
            assert math.hypot(r.x - x, r.y - y) < 6, "track pulled onto decoy"


def test_lighting_change_relearns_without_false_target():
    sc, tr = Scene(8), RedObjectTracker()
    learn(tr, sc)
    statuses = []
    for _ in range(int(3 * FPS)):
        r = tr.update(sc.frame(gain=0.65), sc.tick())   # lights dim suddenly
        statuses.append(r.status)
        assert r.status in (SEARCHING, LEARNING), f"false {r.status} after lighting change"
    assert LEARNING in statuses and statuses[-1] == SEARCHING
    return f"relearned after {statuses.index(LEARNING) / FPS:.2f}s"


def test_config_roundtrip(tmp="_cfg_test.json"):
    import os
    c = TrackerConfig(sat_min=99, min_area=77)
    c.to_json(tmp)
    try:
        c2 = TrackerConfig.from_json(tmp)
    finally:
        os.remove(tmp)
    assert c2 == c


def test_performance():
    sc, tr = Scene(9), RedObjectTracker()
    learn(tr, sc)
    frames = [sc.frame([(200 + 3 * i, 240, 14)]) for i in range(120)]
    times = []
    for f in frames:
        t = sc.tick()
        t1 = time.perf_counter()
        tr.update(f, t)
        times.append((time.perf_counter() - t1) * 1000)
    return f"tracker.update(): mean {np.mean(times):.2f} ms, p95 {np.percentile(times, 95):.2f} ms per 640x480 frame"


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    print(f"OpenCV {cv2.__version__}, numpy {np.__version__}")
    for fn in tests:
        try:
            info = fn()
            print(f"PASS  {fn.__name__}" + (f"  ({info})" if info else ""))
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {fn.__name__}: {e}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"ERROR {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
