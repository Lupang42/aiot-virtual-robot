"""Track the Minecraft and preview windows for keyboard shortcuts."""

from __future__ import annotations

import ctypes as ct
from ctypes import wintypes as wt
from time import monotonic


SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOZORDER = 0x0004
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020
SWP_SHOWWINDOW = 0x0040
WS_POPUP = 0x80000000
WS_DECORATIONS = 0x00CF0000  # Caption, resize frame and caption buttons
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
GWL_STYLE = -16
GWL_EXSTYLE = -20
SW_HIDE = 0
SW_RESTORE = 9
MONITOR_DEFAULTTONEAREST = 2


class MonitorInfo(ct.Structure):
    _fields_ = [("size", wt.DWORD), ("monitor", wt.RECT), ("work", wt.RECT), ("flags", wt.DWORD)]


class Placement(ct.Structure):
    _fields_ = [("size", wt.UINT), ("flags", wt.UINT), ("show", wt.UINT),
                ("minimum", wt.POINT), ("maximum", wt.POINT), ("normal", wt.RECT)]


def top_right(area: tuple[int, int, int, int], width: int, inset: int = 12) -> tuple[int, int]:
    left, top, right, _ = area
    return max(left + inset, right - width - inset), top + inset


class WindowsPreview:
    def __init__(self, *, docked: bool = True) -> None:
        self.win = ct.WinDLL("user32", use_last_error=True)
        callback = ct.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
        signatures = {
            "EnumWindows": (wt.BOOL, callback, wt.LPARAM),
            "FindWindowW": (wt.HWND, wt.LPCWSTR, wt.LPCWSTR),
            "GetForegroundWindow": (wt.HWND,),
            "GetWindowTextW": (ct.c_int, wt.HWND, wt.LPWSTR, ct.c_int),
            "GetClassNameW": (ct.c_int, wt.HWND, wt.LPWSTR, ct.c_int),
            "GetWindowRect": (wt.BOOL, wt.HWND, ct.POINTER(wt.RECT)),
            "GetWindowLongW": (ct.c_long, wt.HWND, ct.c_int),
            "SetWindowLongW": (ct.c_long, wt.HWND, ct.c_int, ct.c_long),
            "GetWindowPlacement": (wt.BOOL, wt.HWND, ct.POINTER(Placement)),
            "SetWindowPlacement": (wt.BOOL, wt.HWND, ct.POINTER(Placement)),
            "MonitorFromWindow": (wt.HMONITOR, wt.HWND, wt.DWORD),
            "GetMonitorInfoW": (wt.BOOL, wt.HMONITOR, ct.POINTER(MonitorInfo)),
            "SetWindowPos": (wt.BOOL, wt.HWND, wt.HWND, ct.c_int, ct.c_int, ct.c_int, ct.c_int, wt.UINT),
            "IsWindow": (wt.BOOL, wt.HWND),
            "IsWindowVisible": (wt.BOOL, wt.HWND),
            "IsIconic": (wt.BOOL, wt.HWND),
            "IsZoomed": (wt.BOOL, wt.HWND),
            "ShowWindow": (wt.BOOL, wt.HWND, ct.c_int),
            "SetForegroundWindow": (wt.BOOL, wt.HWND),
            "GetAsyncKeyState": (ct.c_short, ct.c_int),
            "SetThreadDpiAwarenessContext": (wt.HANDLE, wt.HANDLE),
        }
        for name, (returns, *types) in signatures.items():
            function = getattr(self.win, name)
            function.restype, function.argtypes = returns, types
        self._enum_callback = callback
        self.docked = docked
        self.previous_dpi = self.win.SetThreadDpiAwarenessContext(wt.HANDLE(-4)) if docked else None
        self.camera = None
        self.game = self.find_game()
        self.initial_focus = self.win.GetForegroundWindow()
        self._next_position = 0.0
        self._saved_placement = None
        self._keys: set[str] = set()
        self._shortcut_keys = {"start": 0x77, "reset": 0x79, "close": 0x76, "play": 0x75,
                               "cloud": 0x74, "upload": 0x73}

    def find_game(self):
        games = []

        @self._enum_callback
        def collect(hwnd, _):
            class_name, title = ct.create_unicode_buffer(32), ct.create_unicode_buffer(256)
            self.win.GetClassNameW(hwnd, class_name, len(class_name))
            self.win.GetWindowTextW(hwnd, title, len(title))
            if (class_name.value in ("SDL_app", "GLFW30") and title.value.startswith("Minecraft")
                    and self.win.IsWindowVisible(hwnd)):
                games.append(hwnd)
            return True

        self.win.EnumWindows(collect, 0)
        active = self.win.GetForegroundWindow()
        return active if active in games else next(iter(games), None)

    def attach(self, title: str) -> None:
        self.camera = self.win.FindWindowW(None, title)
        if not self.camera:
            raise RuntimeError("The Windows camera preview was not found.")
        if not self.docked:
            return
        if self.game:
            ex = self.win.GetWindowLongW(self.camera, GWL_EXSTYLE)
            self.win.SetWindowLongW(self.camera, GWL_EXSTYLE, ex | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW)
            if self.initial_focus == self.game and self.win.GetForegroundWindow() == self.camera:
                self.win.ShowWindow(self.game, SW_RESTORE)
                self.win.SetForegroundWindow(self.game)
        self.refresh()

    def _monitor(self, hwnd) -> MonitorInfo:
        info = MonitorInfo(size=ct.sizeof(MonitorInfo))
        monitor = self.win.MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST)
        if not self.win.GetMonitorInfoW(monitor, ct.byref(info)):
            raise ct.WinError(ct.get_last_error())
        return info

    def _fill_display(self, area: wt.RECT) -> None:
        style = self.win.GetWindowLongW(self.game, GWL_STYLE) & 0xFFFFFFFF
        if not style & WS_DECORATIONS:
            return  # Minecraft is already in full screen.
        bounds = wt.RECT()
        if not self.win.GetWindowRect(self.game, ct.byref(bounds)):
            return
        if all(abs(current - edge) <= 2 for current, edge in zip(
            (bounds.left, bounds.top, bounds.right, bounds.bottom),
            (area.left, area.top, area.right, area.bottom),
        )):
            return
        placement = Placement(size=ct.sizeof(Placement))
        if not self.win.GetWindowPlacement(self.game, ct.byref(placement)):
            return
        borderless = (style & ~WS_DECORATIONS) | WS_POPUP
        self._saved_placement = self.game, style, borderless, placement
        if self.win.IsZoomed(self.game):
            self.win.ShowWindow(self.game, SW_RESTORE)
        self.win.SetWindowLongW(self.game, GWL_STYLE, borderless)
        self.win.SetWindowPos(self.game, None, area.left, area.top, area.right - area.left,
                              area.bottom - area.top, SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED)

    def refresh(self) -> tuple[bool, bool]:
        """Return whether the preview is open and whether the game can accept control."""
        if not self.win.IsWindow(self.camera):
            return False, False
        if not self.game or not self.win.IsWindow(self.game):
            game = self.find_game()
            if game != self.game:
                self.game = game
                self._saved_placement = None
        foreground = self.win.GetForegroundWindow()
        active = foreground is not None and foreground in (self.game, self.camera)
        if not self.docked:
            return True, active
        visible = not self.game or (active and not self.win.IsIconic(self.game))
        if not visible:
            if self.win.IsWindowVisible(self.camera):
                self.win.ShowWindow(self.camera, SW_HIDE)
            self._next_position = 0.0
            return True, False
        now = monotonic()
        if now >= self._next_position:
            self._next_position = now + 0.3
            info = self._monitor(self.game or self.camera)
            if self.game and foreground == self.game:
                self._fill_display(info.monitor)
            area = info.monitor if self.game else info.work
            window = wt.RECT()
            if self.win.GetWindowRect(self.camera, ct.byref(window)):
                x, y = top_right((area.left, area.top, area.right, area.bottom), window.right - window.left)
                self.win.SetWindowPos(self.camera, wt.HWND(-1), x, y, 0, 0,
                                      SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW)
        return True, active

    def shortcuts(self, active: bool) -> set[str]:
        ctrl = active and self.win.GetAsyncKeyState(0x11) & 0x8000
        pressed = {name for name, key in self._shortcut_keys.items()
                   if ctrl and self.win.GetAsyncKeyState(key) & 0x8000}
        new = pressed - self._keys
        self._keys = pressed
        return new

    def restore(self) -> None:
        if self._saved_placement:
            game, previous_style, borderless, placement = self._saved_placement
            current = self.win.GetWindowLongW(game, GWL_STYLE) & 0xFFFFFFFF
            frame = WS_POPUP | WS_DECORATIONS
            if self.win.IsWindow(game) and current & frame == borderless & frame:
                self.win.SetWindowLongW(game, GWL_STYLE, previous_style)
                self.win.SetWindowPlacement(game, ct.byref(placement))
                self.win.SetWindowPos(game, None, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE
                                      | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED)
        if self.previous_dpi:
            self.win.SetThreadDpiAwarenessContext(self.previous_dpi)
