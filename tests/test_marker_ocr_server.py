"""The GUI must find and stop marker's own llama-server, and only that one."""

import subprocess
import sys
import time

import pytest

import convert_gui
from marker_ocr_server import OcrServer

pytestmark = pytest.mark.cpu

# Never the real alias: these tests kill what they find.
ALIAS = "marker-test/fake-ocr-model"
OTHER_ALIAS = "marker-test/another-app"


def fake_server(alias):
    """Shell command for an idle process that `ps` shows as a llama-server."""
    return f"exec -a 'llama-server -m x.gguf --alias {alias} --jinja' sleep 60"


def wait_until(condition):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def spawn():
    processes = []

    def _spawn(command):
        process = subprocess.Popen(["bash", "-c", command], start_new_session=True)
        processes.append(process)
        return process

    yield _spawn
    for process in processes:
        process.kill()
        process.wait()


@pytest.fixture
def server(tmp_path):
    server = OcrServer(alias=ALIAS, record=tmp_path / "server.json")
    yield server
    server.stop()


def test_stop_leaves_other_applications_llama_servers_running(spawn, server):
    ours, other = spawn(fake_server(ALIAS)), spawn(fake_server(OTHER_ALIAS))
    other_server = OcrServer(alias=OTHER_ALIAS)
    assert wait_until(lambda: server.running and other_server.running)

    server.stop()

    assert ours.wait(timeout=5) is not None
    assert not server.running
    assert other.poll() is None


def test_stopping_the_worker_stops_the_server_it_started(spawn, server):
    """The server runs in its own session, so killing the worker orphaned it."""
    worker = convert_gui.MarkerWorker(server)
    worker.proc = spawn(f"({fake_server(ALIAS)}) & wait")
    assert wait_until(lambda: server.running)

    worker.stop()

    assert not server.running


def test_stopping_the_worker_keeps_a_server_it_only_borrowed(spawn, server):
    """Stopping a batch must not close the server the user opened by hand."""
    spawn(fake_server(ALIAS))
    worker = convert_gui.MarkerWorker(server)
    worker.proc = spawn("sleep 60")
    assert wait_until(lambda: server.running)

    worker.stop()

    assert server.running


def test_closing_stops_only_a_server_started_from_the_window(spawn, server):
    spawn(fake_server(ALIAS))
    assert wait_until(lambda: server.running)
    server.close()
    assert server.running, "someone else's server was stopped"
    server.stop()

    server.launch_command = ["bash", "-c", f"({fake_server(ALIAS)}) & sleep 0.3"]
    assert server.start() == ""
    assert server.running
    server.close()
    assert not server.running


def test_a_crashed_worker_does_not_leave_its_server_behind(spawn, server):
    worker = convert_gui.MarkerWorker(server)
    worker.proc = spawn(f"({fake_server(ALIAS)}) & sleep 0.3")
    assert worker.proc.wait(timeout=5) == 0
    assert wait_until(lambda: server.running)

    worker.stop()

    assert not server.running


def test_a_server_another_live_program_started_is_recognised(spawn, server):
    """The button asks first, since stopping it breaks that program's conversion."""
    program = spawn(f"({fake_server(ALIAS)}) & wait")
    assert wait_until(lambda: server.running)

    assert server.used_elsewhere(worker_pid=None)
    assert not server.used_elsewhere(worker_pid=program.pid)


def test_a_failed_start_reports_why(server):
    server.launch_command = [
        sys.executable, "-c", "import sys; sys.exit('llama-server not found')"
    ]

    assert "llama-server not found" in server.start()
