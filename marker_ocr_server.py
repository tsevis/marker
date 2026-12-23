"""Find, start and stop the llama-server that marker uses for OCR.

Surya starts this server in a session of its own the first time a page needs
OCR, so it can outlive the process that asked for it. The GUI uses this module
to show whether it is running and to make sure it goes away.

Other applications run llama-servers too. Ours is recognised by the model alias
Surya gives it, read from the live process list rather than from Surya's record
file, whose process id may since have been reused.
"""

import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).parent
VENV_PYTHON = ROOT / ".venv" / "bin" / "python"
SERVER_ALIAS = os.environ.get("SURYA_MODEL_CHECKPOINT", "datalab-to/surya-ocr-2")
SERVER_RECORD = Path("~/.cache/datalab/surya/llamacpp_server.json").expanduser()
STOP_TIMEOUT_SECONDS = 5
POLL_SECONDS = 0.1
INIT_PID = 1  # the parent of a process whose own parent has exited

# Keep-alive leaves the server up after this helper exits; a conversion then
# attaches to it instead of starting its own.
LAUNCH_CODE = (
    "from surya.settings import settings; settings.SURYA_INFERENCE_KEEP_ALIVE = True; "
    "from surya.inference import SuryaInferenceManager; "
    "SuryaInferenceManager(method='llamacpp').start()"
)


@dataclass(frozen=True)
class ServerProcess:
    pid: int
    parent: int


def list_servers(alias: str) -> list[ServerProcess]:
    """Running llama-servers that serve `alias`; [] if processes can't be read."""
    pattern = re.compile(
        rf"\s*(\d+)\s+(\d+)\s+\S*llama-server\s.*--alias {re.escape(alias)}(?:\s|$)"
    )
    try:
        listing = subprocess.run(
            ["ps", "-axww", "-o", "pid=,ppid=,command="],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=STOP_TIMEOUT_SECONDS,
            check=False,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    matches = (pattern.match(line) for line in listing.splitlines())
    return [ServerProcess(int(m[1]), int(m[2])) for m in matches if m]


def send_signal(pid: int, signum: int) -> None:
    try:
        os.kill(pid, signum)
    except (ProcessLookupError, PermissionError):
        pass  # already gone, or not ours to stop


class OcrServer:
    """The state of marker's llama-server, and the means to change it."""

    def __init__(self, alias: str = SERVER_ALIAS, record: Path = SERVER_RECORD):
        self.alias = alias
        self.record = record
        python = str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable
        self.launch_command = [python, "-c", LAUNCH_CODE]
        self._launcher: subprocess.Popen | None = None
        self._before_launch: frozenset[int] = frozenset()
        self._opened: frozenset[int] = frozenset()  # pids started by start()

    @property
    def running(self) -> bool:
        return bool(list_servers(self.alias))

    def started_by(self, pid: int) -> set[int]:
        """Pids of the servers that process `pid` started; ask while it is alive."""
        return {s.pid for s in list_servers(self.alias) if s.parent == pid}

    def pids(self) -> frozenset[int]:
        return frozenset(s.pid for s in list_servers(self.alias))

    def orphans(self, before: frozenset[int]) -> set[int]:
        """Servers whose starter has exited, other than those in `before`."""
        return {
            s.pid
            for s in list_servers(self.alias)
            if s.parent == INIT_PID and s.pid not in before
        }

    def abandoned(self, before: frozenset[int]) -> set[int]:
        """Orphans since `before` that were not opened on purpose by start()."""
        return self.orphans(before) - self._opened

    def used_elsewhere(self, worker_pid: int | None) -> bool:
        """True if a live program other than our worker started a server."""
        return any(
            s.parent not in (INIT_PID, worker_pid) for s in list_servers(self.alias)
        )

    def start(self) -> str:
        """Start the server and wait until it is ready. Returns "" or the error."""
        self._before_launch = self.pids()
        # A file, not a pipe: a server that inherited a pipe would hold it open
        # and the wait for its end would never return.
        with tempfile.TemporaryFile(mode="w+", errors="replace") as log:
            try:
                self._launcher = subprocess.Popen(
                    self.launch_command,
                    stdout=subprocess.DEVNULL,
                    stderr=log,
                    cwd=ROOT,
                )
            except OSError as e:
                return f"Could not start the OCR server: {e}"
            code = self._launcher.wait()
            log.seek(0)
            errors = log.read()
        self._opened = self._opened | self.orphans(self._before_launch)
        self._launcher = None
        if code:
            return "\n".join(errors.strip().splitlines()[-12:]) or f"Exit code {code}"
        return "" if self.running else "The OCR server exited right after starting."

    def stop(self, pids: set[int] | None = None) -> None:
        """Stop the given servers, or every one of marker's, and wait for them."""

        def remaining() -> set[int]:
            live = {s.pid for s in list_servers(self.alias)}
            return live if pids is None else live & pids

        targets = remaining()
        if not targets:
            return
        for pid in targets:
            send_signal(pid, signal.SIGTERM)
        deadline = time.monotonic() + STOP_TIMEOUT_SECONDS
        while remaining() and time.monotonic() < deadline:
            time.sleep(POLL_SECONDS)
        for pid in remaining():
            send_signal(pid, signal.SIGKILL)
        self._forget(targets)

    def close(self) -> None:
        """Stop what start() opened, including a start still in progress."""
        launcher = self._launcher
        opened = set(self._opened)
        if launcher is not None:
            launcher.kill()
            launcher.wait()
            opened |= self.orphans(self._before_launch)
        if opened:
            self.stop(opened)

    def _forget(self, pids: set[int]) -> None:
        """Drop Surya's record of a stopped server, so its port is not probed."""
        try:
            if json.loads(self.record.read_text()).get("pid") in pids:
                self.record.unlink()
        except (OSError, ValueError, AttributeError):
            pass  # no record, or not one we understand: Surya checks it anyway
