"""Laptop power source. On battery the CPU drops to base clock and perception falls from
30 fps to ~8 fps (measured on the demo laptop), so the pre-flight screen warns about it."""
from __future__ import annotations

import ctypes
import sys
from typing import Optional, Tuple


class _SystemPowerStatus(ctypes.Structure):
    _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]


def on_ac_power() -> Tuple[Optional[bool], Optional[int]]:
    """(plugged_in, battery_percent); None where the OS doesn't say."""
    if sys.platform != "win32":
        return None, None
    st = _SystemPowerStatus()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(st)):
        return None, None
    plugged = {0: False, 1: True}.get(st.ACLineStatus)
    pct = None if st.BatteryLifePercent == 255 else int(st.BatteryLifePercent)
    return plugged, pct


def power_preflight() -> Tuple[str, str]:
    """(status, detail) for the pre-flight list."""
    plugged, pct = on_ac_power()
    batt = "" if pct is None else f", battery {pct}%"
    if plugged is False:
        return "warn", f"on battery{batt}: plug in, tracking slows to ~8 fps"
    if plugged is True:
        return "ok", f"plugged in{batt}"
    return "ok", "unknown"
