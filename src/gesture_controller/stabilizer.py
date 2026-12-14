"""Temporal debouncing: a gesture must hold for N frames before it is reported."""

from __future__ import annotations

from gesture_controller.gestures import Gesture


class GestureStabilizer:
    def __init__(self, stable_frames: int = 3) -> None:
        if stable_frames < 1:
            raise ValueError("stable_frames must be >= 1")
        self.stable_frames = stable_frames
        self.current = Gesture.NONE
        self._candidate = Gesture.NONE
        self._count = 0

    def reset(self) -> None:
        self.current = Gesture.NONE
        self._candidate = Gesture.NONE
        self._count = 0

    def update(self, raw: Gesture, hand_visible: bool = True) -> Gesture:
        """Feed one frame's raw label and get the stable label back."""
        if not hand_visible:
            self.reset()
            return self.current
        if raw == self._candidate:
            self._count += 1
        else:
            self._candidate = raw
            self._count = 1
        if self._count >= self.stable_frames:
            self.current = self._candidate
        return self.current
