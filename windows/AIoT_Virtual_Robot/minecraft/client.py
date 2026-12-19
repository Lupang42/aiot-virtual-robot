"""Use the existing Spigot console and RaspberryJuice protocol over loopback."""

from __future__ import annotations

import gzip
import queue
import re
import socket
import struct
import subprocess
import threading
import time
from pathlib import Path


class ServerError(RuntimeError):
    pass


def entity_count(lines: list[str]) -> int | None:
    for line in lines:
        match = re.search(r"Test passed[.,]\s*count:\s*(\d+)", line, re.IGNORECASE)
        if match:
            return int(match[1])
    return None


def loopback_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def read_spawn(path: Path) -> tuple[int, int, int]:
    """Read the configured modern Spigot overworld spawn from its NBT level file."""
    data = gzip.decompress(path.read_bytes())
    marker = b"\x0a\x00\x05spawn\x0b\x00\x03pos\x00\x00\x00\x03"
    matches = list(re.finditer(re.escape(marker), data))
    if len(matches) != 1 or matches[0].end() + 12 > len(data):
        raise ServerError("Unable to identify the overworld spawn in level.dat; provide api_origin in settings.")
    return struct.unpack_from(">iii", data, matches[0].end())


class PiClient:
    """Minimal, timeout-bounded adapter for the course's Minecraft Pi Socket API."""

    def __init__(self, port: int, origin: tuple[int, int, int], timeout: float = 10) -> None:
        self.port, self.origin, self.timeout = port, origin, timeout

    def __enter__(self) -> PiClient:
        try:
            self._socket = socket.create_connection(("127.0.0.1", self.port), timeout=self.timeout)
            self._reader = self._socket.makefile("r", encoding="utf-8")
        except OSError as exc:
            raise ServerError(f"Cannot connect to RaspberryJuice on 127.0.0.1:{self.port}: {exc}") from exc
        return self

    def __exit__(self, *args) -> None:
        self._reader.close()
        self._socket.close()

    def request(self, operation: str, *args, reply: bool = True) -> str:
        line = f"{operation}({','.join(map(str, args))})\n"
        if line.count("\n") != 1 or "\r" in line:
            raise ValueError("Minecraft Pi requests must fit on one line.")
        try:
            self._socket.sendall(line.encode("utf-8"))
            if not reply:
                return ""
            result = self._reader.readline()
        except OSError as exc:
            raise ServerError(f"RaspberryJuice request {operation} failed: {exc}") from exc
        if not result or result.strip() == "Fail":
            raise ServerError(f"RaspberryJuice rejected {operation} or closed the connection.")
        return result.strip()

    def relative(self, point):
        return tuple(v - a for v, a in zip(point, self.origin))

    def player_ids(self) -> list[int]:
        return [int(s) for s in self.request("world.getPlayerIds").split("|") if s]

    def player_position(self, entity_id: int) -> tuple[float, ...]:
        relative = self.request("entity.getPos", entity_id).split(",")
        if len(relative) != 3:
            raise ServerError("Invalid player position in RaspberryJuice response.")
        return tuple(float(v) + base for v, base in zip(relative, self.origin))

    def set_player_position(self, entity_id: int, point) -> None:
        self.request("entity.setPos", entity_id, *self.relative(point), reply=False)

    def block(self, point) -> int:
        return int(self.request("world.getBlock", *self.relative(point)))

    def set_block(self, point, block_id: int) -> None:
        self.request("world.setBlock", *self.relative(point), block_id, 0, reply=False)

    def require_air(self, first, last) -> None:
        volume = 1
        for a, b in zip(first, last):
            volume *= b - a + 1
        result = self.request("world.getBlocks", *self.relative(first), *self.relative(last)).split(",")
        if len(result) != volume or any(value.strip() != "0" for value in result):
            raise ServerError(f"Reserved work area is not confirmed empty ({len(result)}/{volume} blocks).")

    def chat(self, message: str) -> None:
        self.request("chat.post", message, reply=False)


class ServerConsole:
    """Own one server process so operator commands do not require enabling RCON."""

    _players = re.compile(r"There are (\d+) of a max of \d+ players online:\s*(.*)")
    _error = re.compile(r"Unknown or incomplete command|Incorrect argument|Expected (?:whitespace|double|integer)|<--\[HERE\]|An unexpected error|Failed to decode value", re.I)

    def __init__(self, directory: Path, java: str, jar: str, game_port: int, api_port: int, log_path: Path) -> None:
        self.directory, self.java, self.jar = directory, java, jar
        self.game_port, self.api_port, self.log_path = game_port, api_port, log_path
        self._command_lock = threading.Lock()

    def __enter__(self) -> ServerConsole:
        if loopback_open(self.game_port) or loopback_open(self.api_port):
            raise ServerError("A server is already listening; use its owned Phase 2 console or stop it first.")
        if not (self.directory / self.jar).is_file():
            raise ServerError(f"Minecraft server JAR missing: {self.directory / self.jar}")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.log_path.open("a", encoding="utf-8", buffering=1)
        self._lines: queue.Queue[str | None] = queue.Queue()
        try:
            self._process = subprocess.Popen(
                [self.java, "-Xms512M", "-Xmx2G", "-Dfile.encoding=UTF-8", "-jar", self.jar, "nogui"],
                cwd=self.directory, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
            )
        except OSError:
            self._log.close()
            raise
        self._reader = threading.Thread(target=self._collect, daemon=True)
        self._reader.start()
        try:
            self._receive(lambda line: "Done (" in line and "For help" in line, 150)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def _collect(self) -> None:
        for line in self._process.stdout:
            self._log.write(line)
            self._lines.put(line.rstrip())
        self._lines.put(None)

    def _receive(self, condition, timeout: float) -> list[str]:
        end = time.monotonic() + timeout
        lines = []
        while True:
            try:
                line = self._lines.get(timeout=max(0, end - time.monotonic()))
            except queue.Empty as exc:
                raise ServerError(f"Server console timed out. See {self.log_path}") from exc
            if line is None:
                raise ServerError(f"Minecraft server exited. See {self.log_path}")
            lines.append(line)
            if condition(line):
                return lines

    def batch(self, commands: list[str]) -> list[str]:
        if any(not command or "\r" in command or "\n" in command for command in commands):
            raise ValueError("Each console command must fit on one line.")
        with self._command_lock:
            try:
                self._process.stdin.write("\n".join([*commands, "list", ""]))
                self._process.stdin.flush()
            except OSError as exc:
                raise ServerError(f"Unable to send a command to the Minecraft server: {exc}") from exc
            lines = self._receive(self._players.search, 45)
        errors = [line for line in lines if self._error.search(line)]
        if errors:
            raise ServerError("Minecraft rejected a command: " + errors[0])
        return lines

    def players(self) -> tuple[str, ...]:
        match = self._players.search(self.batch([])[-1])
        return tuple(name.strip() for name in match[2].split(",") if name.strip())

    def __exit__(self, *args) -> None:
        if self._process.poll() is None:
            try:
                self._process.stdin.write("stop\n")
                self._process.stdin.flush()
                self._process.wait(timeout=45)
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise ServerError(f"Server did not confirm a clean stop. See {self.log_path}") from exc
        self._reader.join(timeout=2)
        self._process.stdin.close()
        self._process.stdout.close()
        self._log.close()
