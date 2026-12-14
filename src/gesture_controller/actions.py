"""Action registry and operating-system backends."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ActionSpec:
    kind: str  # cursor | click | scroll | trigger | repeat | none
    key: str | None = None
    button: str | None = None
    description: str = ""


#: Every action a gesture can be bound to. Key names follow pyautogui.KEY_NAMES.
ACTIONS: dict[str, ActionSpec] = {
    "none": ActionSpec("none", description="Do nothing (rest pose)"),
    "move_cursor": ActionSpec("cursor", description="Move the mouse cursor with the index fingertip"),
    "left_click": ActionSpec("click", description="Left click on release; hold to drag"),
    "right_click": ActionSpec("trigger", button="right", description="Right click"),
    "double_click": ActionSpec("trigger", button="double", description="Double click"),
    "scroll": ActionSpec("scroll", description="Scroll by moving the hand up or down"),
    "volume_up": ActionSpec("repeat", key="volumeup", description="Volume up (repeats while held)"),
    "volume_down": ActionSpec("repeat", key="volumedown", description="Volume down (repeats while held)"),
    "mute": ActionSpec("trigger", key="volumemute", description="Mute / unmute"),
    "play_pause": ActionSpec("trigger", key="playpause", description="Play / pause media"),
    "next_track": ActionSpec("trigger", key="nexttrack", description="Next track"),
    "previous_track": ActionSpec("trigger", key="prevtrack", description="Previous track"),
    "browser_back": ActionSpec("trigger", key="browserback", description="Browser back"),
    "browser_forward": ActionSpec("trigger", key="browserforward", description="Browser forward"),
}


class ActionBackend(Protocol):
    def screen_size(self) -> tuple[int, int]: ...

    def move_to(self, x: int, y: int) -> None: ...

    def mouse_down(self) -> None: ...

    def mouse_up(self) -> None: ...

    def click(self, button: str = "left") -> None: ...

    def scroll(self, clicks: int) -> None: ...

    def press(self, key: str) -> None: ...


class PyAutoGUIBackend:
    """Sends real mouse and keyboard events through pyautogui."""

    def __init__(self) -> None:
        import pyautogui  # imported lazily: needs a display

        pyautogui.PAUSE = 0  # no artificial delay after each call
        pyautogui.FAILSAFE = True  # moving the mouse into a corner still aborts
        self._gui = pyautogui

    def screen_size(self) -> tuple[int, int]:
        width, height = self._gui.size()
        return int(width), int(height)

    def move_to(self, x: int, y: int) -> None:
        self._gui.moveTo(x, y, _pause=False)

    def mouse_down(self) -> None:
        self._gui.mouseDown(_pause=False)

    def mouse_up(self) -> None:
        self._gui.mouseUp(_pause=False)

    def click(self, button: str = "left") -> None:
        if button == "double":
            self._gui.doubleClick(_pause=False)
        else:
            self._gui.click(button=button, _pause=False)

    def scroll(self, clicks: int) -> None:
        self._gui.scroll(clicks, _pause=False)

    def press(self, key: str) -> None:
        self._gui.press(key, _pause=False)


class DryRunBackend:
    """Logs actions instead of performing them (safe for testing gestures)."""

    def __init__(self, screen: tuple[int, int] = (1920, 1080), log_moves: bool = False) -> None:
        self._screen = screen
        self._log_moves = log_moves

    def screen_size(self) -> tuple[int, int]:
        return self._screen

    def move_to(self, x: int, y: int) -> None:
        if self._log_moves:
            log.info("move_to %d,%d", x, y)

    def mouse_down(self) -> None:
        log.info("mouse_down")

    def mouse_up(self) -> None:
        log.info("mouse_up")

    def click(self, button: str = "left") -> None:
        log.info("click %s", button)

    def scroll(self, clicks: int) -> None:
        log.info("scroll %d", clicks)

    def press(self, key: str) -> None:
        log.info("press %s", key)
