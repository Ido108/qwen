"""Per-user FIFO for local GPU jobs. No daemon, imports of torch, or idle polling.

Keep this stdlib module identical in Separation, Moise, Sepros and Qwen.
Tickets are file locks. A crashed worker's OS releases its lock immediately.
"""

import argparse
from contextlib import contextmanager
import errno
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import uuid

if os.name == "nt":
    import msvcrt
else:
    import fcntl


def _directory():
    override = os.environ.get("IDO_GPU_QUEUE_DIR")
    if override:
        return Path(override)
    if os.name == "nt":
        return Path(os.getenv("LOCALAPPDATA", Path.home() / "AppData/Local")) / "IdoGpuQueue"
    return Path(tempfile.gettempdir()) / ("ido-gpu-queue-" + str(os.getuid()))


def _lock(file):
    try:
        if os.name == "nt":
            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError as exc:
        if exc.errno in (errno.EAGAIN, errno.EACCES, errno.EDEADLK):
            return False
        raise


@contextmanager
def _registry(directory, check):
    # Serialize enqueue + stale ticket detection. Never hold this during a job.
    with (directory / "registry").open("a+b", buffering=0) as gate:
        while not _lock(gate):
            check()
            time.sleep(0.05)
        yield


def _gpu_busy_reason():
    """Also defer to heavy workloads that aren't using the shared queue."""
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total,memory.free,utilization.gpu",
             "--format=csv,noheader,nounits"],
            timeout=5, stderr=subprocess.DEVNULL, text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        total, free, usage = (int(s) for s in raw.splitlines()[0].split(","))
    except FileNotFoundError:
        return None  # CPU-only installation
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return "waiting for NVIDIA driver"
    if usage >= 55 or free < total * 0.55:
        return f"GPU busy ({usage}% load, {free}/{total} MiB free)"
    return None


def queue_active():
    """Cheap relay hint. Don't claim time-limited remote work during another job."""
    directory = _directory()
    if not directory.is_dir():
        return False
    with _registry(directory, lambda: None):
        for path in directory.glob("*.ticket"):
            with path.open("r+b", buffering=0) as ticket:
                if not _lock(ticket):
                    return True
    return False


@contextmanager
def gpu_slot(service, *, cancelled=None, timeout=None):
    """Take one FIFO slot, cancellable until entry. Always close the worker inside."""
    directory = _directory()
    directory.mkdir(exist_ok=True, parents=True, mode=0o700)
    deadline = None if timeout is None else time.monotonic() + timeout

    def check():
        if cancelled is not None and cancelled():
            raise InterruptedError("GPU request cancelled")
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("Timed out waiting for GPU")

    check()
    service = re.sub(r"[^a-zA-Z0-9_-]", "_", service)[:40]
    with _registry(directory, check):
        tickets = sorted(directory.glob("*.ticket"))
        number = int(tickets[-1].name.split("-", 1)[0]) + 1 if tickets else 1
        path = directory / f"{number:020d}-{service}-{os.getpid()}-{uuid.uuid4().hex}.ticket"
        own = path.open("x+b", buffering=0)
        if not _lock(own):
            own.close()
            raise RuntimeError("Could not lock new GPU ticket")
    try:
        next_log = 0
        while True:
            check()
            reason = None
            with _registry(directory, check):
                for predecessor in sorted(directory.glob("*.ticket")):
                    if predecessor == path:
                        break
                    with predecessor.open("r+b", buffering=0) as candidate:
                        if not _lock(candidate):
                            reason = "waiting for earlier GPU job"
                            break
                    predecessor.unlink(missing_ok=True)
            reason = reason or _gpu_busy_reason()
            check()
            if not reason:
                break
            if time.monotonic() >= next_log:
                print(f"[GPU queue] {service}: {reason}", file=sys.stderr, flush=True)
                next_log = time.monotonic() + 30
            time.sleep(0.5)
        yield
    finally:
        with _registry(directory, lambda: None):
            own.close()
            path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--service", required=True)
    parser.add_argument("--timeout", type=float)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        parser.error("expected -- executable [args...]")
    try:
        with gpu_slot(args.service, timeout=args.timeout):
            print("GPU_GUARD_ACQUIRED", flush=True)
            return subprocess.call(command)
    except TimeoutError as exc:
        print(f"[GPU queue] {exc}", file=sys.stderr, flush=True)
        return 124


if __name__ == "__main__":
    sys.exit(main())
