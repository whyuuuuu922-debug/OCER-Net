"""File integrity, atomic records and resumable progress for OCER-Net."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile
from time import monotonic


ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def canonical_sha(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def stream_sha(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(4 * 1024**2), b""):
        digest.update(block)
    return digest.hexdigest()


def sha256(path):
    with Path(path).open("rb") as stream:
        return stream_sha(stream)


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name+".", suffix=".tmp",
                                     delete=False) as stream:
        temporary = Path(stream.name)
        try:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    payload = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    atomic_write(path, lambda stream: stream.write(payload.encode("utf-8")))


@contextmanager
def run_lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".run.lock").open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            if stream.seek(0, 2) == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class Progress:
    def __init__(self, cache=None, binding=None):
        self.cache, self.binding = cache, binding
        self.plans, self.done, self.rates = {}, {}, {}
        self.started = monotonic()
        if cache is not None and cache.is_file():
            saved = read_json(cache)
            if saved["binding"] == binding:
                self.rates = saved["rates"]

    def plan(self, name, total, family=None, done=0):
        self.plans[name] = (total, family or name)
        self.done[name] = done

    def stage(self, name, total=None, start=None):
        if total is not None:
            self.plan(name, total, done=start or 0)
        return Stage(self, name, self.done[name] if start is None else start)

    def eta(self):
        seconds, unmeasured = 0.0, 0
        for name, (total, family) in self.plans.items():
            remaining = total - self.done[name]
            if remaining:
                if family in self.rates:
                    seconds += remaining * self.rates[family]
                else:
                    unmeasured += 1
        estimate = duration(seconds)
        return f"estimating({unmeasured} unmeasured, {estimate} measured)" if unmeasured else estimate


def duration(seconds):
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, remainder = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:d}h{minutes:02d}m{remainder:02d}s" if hours else f"{minutes}m{remainder:02d}s"


class Stage:
    def __init__(self, tracker, name, start):
        self.tracker, self.name = tracker, name
        self.total, self.family = tracker.plans[name]
        self.start = start
        tracker.done[name] = start
        self.started = monotonic()

    def update(self, done, detail=""):
        t = self.tracker
        if not t.done[self.name] <= done <= self.total:
            raise ValueError(f"Invalid progress for {self.name}: {done}/{self.total}")
        elapsed = monotonic() - self.started
        t.done[self.name] = done
        if done > self.start:
            t.rates[self.family] = elapsed / (done - self.start)
        remaining = self.total - done
        stage_eta = duration(remaining*t.rates.get(self.family, 0))
        if remaining and self.family not in t.rates:
            stage_eta = "estimating"
        print(f"{self.name} {done}/{self.total} elapsed={duration(elapsed)} "
              f"total_elapsed={duration(monotonic()-t.started)} remaining_stage={stage_eta} "
              f"remaining_total={t.eta()} {detail}", flush=True)
        if t.cache is not None and (done == self.total or done % 250 == 0):
            write_json(t.cache, {"binding": t.binding, "rates": t.rates})
