"""Windows XInput adapter for the GameSir Nova Lite basic controller path.

The arm controller historically consumes two Joy-Con-shaped status dictionaries.
This adapter keeps that safety-tested contract while sourcing both halves from one
XInput gamepad.  It intentionally does not invent IMU samples: XInput does not
expose the controller gyroscope.
"""

from __future__ import annotations

import ctypes
import os
import threading
import time
from ctypes import wintypes
from typing import Any, Callable, Dict, Optional, Tuple


ERROR_SUCCESS = 0
ERROR_DEVICE_NOT_CONNECTED = 1167


class _XInputGamepad(ctypes.Structure):
    _fields_ = (
        ("wButtons", wintypes.WORD),
        ("bLeftTrigger", ctypes.c_ubyte),
        ("bRightTrigger", ctypes.c_ubyte),
        ("sThumbLX", ctypes.c_short),
        ("sThumbLY", ctypes.c_short),
        ("sThumbRX", ctypes.c_short),
        ("sThumbRY", ctypes.c_short),
    )


class _XInputState(ctypes.Structure):
    _fields_ = (("dwPacketNumber", wintypes.DWORD), ("Gamepad", _XInputGamepad))


class GameSirXInputMap:
    """Expose one Nova Lite/XInput controller through the legacy JoyConMap API."""

    supports_imu = False
    backend_name = "gamesir_xinput"
    device_name = "GameSir Nova Lite (XInput)"

    _DPAD_UP = 0x0001
    _DPAD_DOWN = 0x0002
    _DPAD_LEFT = 0x0004
    _DPAD_RIGHT = 0x0008
    _START = 0x0010
    _BACK = 0x0020
    _LEFT_THUMB = 0x0040
    _RIGHT_THUMB = 0x0080
    _LEFT_SHOULDER = 0x0100
    _RIGHT_SHOULDER = 0x0200
    _A = 0x1000
    _B = 0x2000
    _X = 0x4000
    _Y = 0x8000

    def __init__(self, user_index: Optional[int] = None, poll_hz: float = 250.0):
        self.user_index = None if user_index is None else max(0, min(3, int(user_index)))
        self.poll_hz = max(50.0, min(1000.0, float(poll_hz)))
        self.running = False
        self._connected = False
        self._active_index: Optional[int] = None
        self._last_input_monotonic = 0.0
        self._sequence = 0
        self._state = _XInputState()
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._raw_report_callback: Optional[Callable] = None
        self._xinput = self._load_xinput()

    @staticmethod
    def _load_xinput():
        if os.name != "nt":
            return None
        for name in ("xinput1_4.dll", "xinput1_3.dll", "xinput9_1_0.dll"):
            try:
                dll = ctypes.WinDLL(name)
                dll.XInputGetState.argtypes = (wintypes.DWORD, ctypes.POINTER(_XInputState))
                dll.XInputGetState.restype = wintypes.DWORD
                return dll
            except (OSError, AttributeError):
                continue
        return None

    def _read_index(self, index: int) -> Tuple[int, _XInputState]:
        state = _XInputState()
        if self._xinput is None:
            return ERROR_DEVICE_NOT_CONNECTED, state
        result = int(self._xinput.XInputGetState(int(index), ctypes.byref(state)))
        return result, state

    def _candidate_indices(self):
        if self.user_index is not None:
            return (self.user_index,)
        if self._active_index is not None:
            return (self._active_index,)
        return tuple(range(4))

    def _poll_once(self) -> bool:
        for index in self._candidate_indices():
            result, state = self._read_index(index)
            if result != ERROR_SUCCESS:
                continue
            now = time.monotonic()
            with self._lock:
                self._state = state
                self._active_index = index
                self._connected = True
                self._last_input_monotonic = now
                self._sequence += 1
                sequence = self._sequence
            callback = self._raw_report_callback
            if callback is not None:
                try:
                    callback("xinput", bytes(state), now, sequence)
                except Exception:
                    pass
            return sequence > 0
        with self._lock:
            self._connected = False
        return False

    def _poll_loop(self) -> None:
        interval = 1.0 / self.poll_hz
        while not self._stop_event.wait(interval):
            self._poll_once()

    def connect_both(self) -> Tuple[bool, bool]:
        if self.running:
            return self._connected, self._connected
        if not self._poll_once():
            return False, False
        self.running = True
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._poll_loop,
            name="GameSirXInputReader",
            daemon=True,
        )
        self._thread.start()
        # One physical controller supplies both logical halves.
        return True, True

    def disconnect(self) -> None:
        self.running = False
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=0.5)
        self._thread = None
        with self._lock:
            self._connected = False
            self._active_index = None

    @staticmethod
    def _axis_to_4096(value: int) -> int:
        value = max(-32768, min(32767, int(value)))
        return max(0, min(4096, int(round((value + 32768) * 4096.0 / 65535.0))))

    def _snapshot(self) -> Tuple[bool, _XInputState]:
        with self._lock:
            state = _XInputState()
            ctypes.memmove(ctypes.byref(state), ctypes.byref(self._state), ctypes.sizeof(state))
            return self._connected, state

    def _status(self, side: str) -> Optional[Dict[str, Any]]:
        connected, state = self._snapshot()
        if not connected:
            return None
        pad = state.Gamepad
        buttons = int(pad.wButtons)
        emergency_chord = bool(buttons & self._START) and bool(buttons & self._BACK)
        trigger_threshold = 30
        common = {
            "accel": {},
            "gyro": {},
            "battery": 0,
            "_raw": {"packet_number": int(state.dwPacketNumber)},
            "_present": True,
            "_physical_controller": "gamesir_nova_lite",
            "_input_backend": self.backend_name,
        }
        if side == "left":
            common.update({
                "buttons": {
                    "up": bool(buttons & self._DPAD_UP),
                    "down": bool(buttons & self._DPAD_DOWN),
                    "left": bool(buttons & self._DPAD_LEFT),
                    "right": bool(buttons & self._DPAD_RIGHT),
                    "minus": bool(buttons & self._BACK) and not emergency_chord,
                    "capture": False,
                    "left_stick": bool(buttons & self._LEFT_THUMB),
                    "l": bool(buttons & self._LEFT_SHOULDER),
                    "zl": int(pad.bLeftTrigger) > trigger_threshold,
                    "sl": False,
                    "sr": False,
                },
                "analog_stick": {
                    "horizontal": self._axis_to_4096(pad.sThumbLX),
                    "vertical": self._axis_to_4096(pad.sThumbLY),
                },
                "analog_trigger": int(pad.bLeftTrigger) / 255.0,
            })
        else:
            common.update({
                "buttons": {
                    "a": bool(buttons & self._A),
                    "b": bool(buttons & self._B),
                    "x": bool(buttons & self._X),
                    "y": bool(buttons & self._Y),
                    "plus": bool(buttons & self._START) and not emergency_chord,
                    # XInputGetState hides the Guide button.  Use an explicit
                    # two-button chord so the legacy HOME emergency stop remains.
                    "home": emergency_chord,
                    "right_stick": bool(buttons & self._RIGHT_THUMB),
                    "r": bool(buttons & self._RIGHT_SHOULDER),
                    "zr": int(pad.bRightTrigger) > trigger_threshold,
                    "sl": False,
                    "sr": False,
                },
                "analog_stick": {
                    "horizontal": self._axis_to_4096(pad.sThumbRX),
                    "vertical": self._axis_to_4096(pad.sThumbRY),
                },
                "analog_trigger": int(pad.bRightTrigger) / 255.0,
            })
        return common

    def get_left_status(self) -> Optional[Dict[str, Any]]:
        return self._status("left")

    def get_right_status(self) -> Optional[Dict[str, Any]]:
        return self._status("right")

    def get_input_health(self, side: str) -> Dict[str, Any]:
        del side  # Both logical sides share one physical XInput link.
        with self._lock:
            connected = self._connected
            last_input = self._last_input_monotonic
            sequence = self._sequence
            index = self._active_index
        age_s = time.monotonic() - last_input if last_input > 0.0 else float("inf")
        return {
            "connected": bool(connected),
            "last_input_monotonic": float(last_input),
            "sequence": int(sequence),
            "source": self.backend_name,
            "age_s": max(0.0, float(age_s)),
            "supported": True,
            "physical_shared": True,
            "user_index": index,
        }

    def set_raw_report_callback(self, callback: Optional[Callable]) -> None:
        self._raw_report_callback = callback

    def set_player_light(self, joycon: str, light_pattern: int) -> None:
        del joycon, light_pattern

    def calibrate_imu(self, side: str = "right", *, samples: int = 100) -> bool:
        del side, samples
        return False
