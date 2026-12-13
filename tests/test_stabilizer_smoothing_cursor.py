import math

import pytest

from gesture_controller.config import CursorConfig
from gesture_controller.cursor import CursorMapper, Region
from gesture_controller.gestures import Gesture
from gesture_controller.smoothing import ExponentialFilter, OneEuroFilter, make_point_filter
from gesture_controller.stabilizer import GestureStabilizer


class TestStabilizer:
    def test_needs_consecutive_frames(self):
        s = GestureStabilizer(3)
        assert s.update(Gesture.FIST) is Gesture.NONE
        assert s.update(Gesture.FIST) is Gesture.NONE
        assert s.update(Gesture.FIST) is Gesture.FIST

    def test_single_glitch_frame_is_ignored(self):
        s = GestureStabilizer(3)
        for _ in range(3):
            s.update(Gesture.POINT)
        assert s.update(Gesture.FIST) is Gesture.POINT
        assert s.update(Gesture.POINT) is Gesture.POINT

    def test_hand_lost_resets_immediately(self):
        s = GestureStabilizer(2)
        s.update(Gesture.POINT)
        s.update(Gesture.POINT)
        assert s.update(Gesture.POINT, hand_visible=False) is Gesture.NONE

    def test_one_frame_is_passthrough(self):
        assert GestureStabilizer(1).update(Gesture.ROCK) is Gesture.ROCK

    def test_invalid(self):
        with pytest.raises(ValueError):
            GestureStabilizer(0)


class TestFilters:
    def test_one_euro_first_sample_passes_through(self):
        assert OneEuroFilter()(5.0, 0.0) == 5.0

    def test_one_euro_converges_on_constant_signal(self):
        f = OneEuroFilter(min_cutoff=1.0, beta=0.0)
        f(0.0, 0.0)
        value = 0.0
        for i in range(1, 200):
            value = f(100.0, i / 30)
        assert value == pytest.approx(100.0, abs=0.01)

    def test_one_euro_reduces_jitter(self):
        f = OneEuroFilter(min_cutoff=1.0, beta=0.0)
        outputs = [f(100.0 + (5 if i % 2 else -5), i / 30) for i in range(300)]
        tail = outputs[100:]
        assert max(tail) - min(tail) < 4  # raw signal swings by 10

    def test_higher_beta_lags_less_on_fast_motion(self):
        slow, fast = OneEuroFilter(1.0, 0.0), OneEuroFilter(1.0, 0.05)
        for i in range(30):
            x = i * 40.0  # 1200 px/s
            a, b = slow(x, i / 30), fast(x, i / 30)
        assert abs(1160 - b) < abs(1160 - a)

    def test_non_increasing_time_returns_previous(self):
        f = OneEuroFilter()
        f(1.0, 1.0)
        assert f(50.0, 1.0) == 1.0

    def test_reset(self):
        f = OneEuroFilter()
        f(1.0, 0.0)
        f.reset()
        assert f(9.0, 1.0) == 9.0

    def test_ema(self):
        f = ExponentialFilter(0.5)
        assert f(0.0, 0) == 0.0
        assert f(10.0, 1) == 5.0

    def test_invalid_parameters(self):
        with pytest.raises(ValueError):
            OneEuroFilter(min_cutoff=0)
        with pytest.raises(ValueError):
            ExponentialFilter(0)

    @pytest.mark.parametrize("name", ["one_euro", "ema", "none"])
    def test_make_point_filter(self, name):
        pf = make_point_filter(CursorConfig(filter=name))
        x, y = pf(10.0, 20.0, 0.0)
        assert (x, y) == (10.0, 20.0)
        pf.reset()


class TestCursor:
    def test_region_corners_map_to_screen_corners(self):
        m = CursorMapper(Region(0.2, 0.2, 0.8, 0.8), (1001, 501), edge_margin_px=0)
        assert m.to_screen(0.2, 0.2) == pytest.approx((0, 0), abs=1e-9)
        assert m.to_screen(0.8, 0.8) == pytest.approx((1000, 500))
        assert m.to_screen(0.5, 0.5) == pytest.approx((500, 250))

    def test_outside_region_is_clamped_and_kept_off_edges(self):
        m = CursorMapper(Region(0.2, 0.2, 0.8, 0.8), (1920, 1080), edge_margin_px=2)
        assert m.to_screen(0.0, 0.0) == pytest.approx((2, 2))
        assert m.to_screen(1.0, 1.0) == pytest.approx((1917, 1077))

    def test_sensitivity_shrinks_region(self):
        r = Region(0.2, 0.2, 0.8, 0.8).scaled(2.0)
        assert (r.x_min, r.x_max) == pytest.approx((0.35, 0.65))

    def test_low_sensitivity_is_clipped_to_frame(self):
        r = Region(0.1, 0.1, 0.9, 0.9).scaled(0.5)
        assert (r.x_min, r.y_max) == (0.0, 1.0)

    def test_invalid(self):
        with pytest.raises(ValueError):
            Region(0.5, 0.0, 0.4, 1.0)
        with pytest.raises(ValueError):
            Region().scaled(0)
        with pytest.raises(ValueError):
            CursorMapper(Region(), (0, 100))

    def test_monotonic(self):
        m = CursorMapper(Region(0.1, 0.1, 0.9, 0.9), (800, 600))
        xs = [m.to_screen(x / 10, 0.5)[0] for x in range(11)]
        assert xs == sorted(xs)
        assert not math.isnan(xs[0])
