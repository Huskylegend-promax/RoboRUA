"""Fetch only missing dependencies of a selected official evaluation layout."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import fcntl
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
from urllib.parse import quote

EXTRA = Path(__file__).resolve().parents[1] / "native_assets"
DATASET = "https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/resolve/"


@lru_cache(maxsize=1)
def manifest():
    # Only groups missing or incomplete in the installed RoboDojo release are
    # mirrored here. The manifest records their official Git LFS OIDs and sizes.
    return json.loads((EXTRA / "manifest.json").read_text(encoding="utf-8"))


def required_files(layout):
    """Select complete asset groups, including a referenced MDL's sibling maps."""
    groups = {"Room/" + layout["Room"]["default"]}
    if layout["Ground"]["materials"]["default"] != "material_0564":
        groups.add("Material/" + layout["Ground"]["materials"]["default"])
    if "Table" in layout and layout["Table"]["default"] != "material_0122":
        groups.add("Material/" + layout["Table"]["default"])
    for kind in ("Rigid", "Geometry", "Articulation", "Garment", "Dynamic", "Fluid"):
        for category, items in layout.get(kind, {}).items():
            for obj in items:
                source = "Clutter" if obj.get("type") == "cluttered" else kind
                groups.add(f"Object/RoboDojo/{source}/{category}/{obj['category_idx']:05d}")
    if not groups.isdisjoint(manifest().get("template_users", ())):
        groups.add("Material/Templates")
    catalog = manifest()["groups"]
    for group in sorted(groups):
        for filename, (size, sha) in catalog.get(group, {}).items():
            yield EXTRA / group / filename, size, sha


@lru_cache(maxsize=4096)
def _digest(path, inode, modified, changed):
    # The cache key includes the file identity and timestamps. The stage builder
    # can immediately reuse preflight results, even for large USDZ packages.
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _valid(path, size, digest):
    try:
        st = path.stat()
        return st.st_size == size and _digest(path, st.st_ino, st.st_mtime_ns, st.st_ctime_ns) == digest
    except FileNotFoundError:
        return False


def _retrieve(url, partial, size, stop):
    command = [
        "/usr/bin/curl", "--disable", "--fail", "--silent", "--location", "--http1.1",
        "--proto", "=https", "--proto-redir", "=https", "--connect-timeout", "12",
        "--speed-limit", "1024", "--speed-time", "20", "--max-time", "600",
        "--max-filesize", str(size), "--continue-at", "-", "--output", str(partial), url,
    ]
    with subprocess.Popen(command) as proc:
        while proc.poll() is None:
            if stop.wait(.15):
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise InterruptedError("已取消下载 RoboDojo 场景资源")
        return proc.returncode


def _partial(path):
    return path.with_name("." + path.name + ".pending")


def _fetch(file, stop):
    path, size, digest = file
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = _partial(path)
    relative = path.relative_to(EXTRA).as_posix()
    url = DATASET + manifest()["revision"] + "/Assets/" + quote(relative)
    # Two launches may request the same model. Hold the lock until the complete
    # verified inode is published. Leave interrupted downloads resumable.
    while not stop.is_set():
        if _valid(*file):
            return
        fd = os.open(partial, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o644)
        with os.fdopen(fd, "r+b") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                stop.wait(.25)
                continue
            try:
                current = os.path.samefile(partial, stream.fileno())
            except FileNotFoundError:
                current = False
            if not current:
                continue
            if _valid(*file):
                partial.unlink()
                return
            for attempt in range(4):
                if stop.is_set():
                    raise InterruptedError("已取消下载 RoboDojo 场景资源")
                if _valid(partial, size, digest):
                    break
                if partial.stat().st_size >= size:
                    stream.truncate(0)
                rc = _retrieve(url, partial, size, stop)
                if _valid(partial, size, digest):
                    break
                if rc in (33, 36):  # Remote endpoint declined a range request.
                    stream.truncate(0)
                if attempt < 3:
                    stop.wait(1 + attempt)
            else:
                raise OSError(f"RoboDojo 资源下载或 SHA-256 校验失败：{relative}")
            os.fsync(stream)
            partial.replace(path)
            return
    raise InterruptedError("已取消下载 RoboDojo 场景资源")


def _downloaded(file):
    path, size, digest = file
    if _valid(*file):
        return size
    try:
        # Only a verified, atomically published file can report completion.
        return min(_partial(path).stat().st_size, size - 1)
    except FileNotFoundError:
        return 0


def ensure_assets(task, layout, *, cancelled=None, progress=None):
    """Validate and acquire the resources for one draw, cancellable before Kit starts."""
    missing = []
    for file in required_files(layout):
        if cancelled and cancelled():
            raise InterruptedError("已取消准备 RoboDojo 场景资源")
        if not _valid(*file):
            missing.append(file)
    if not missing:
        return

    total = sum(size for _, size, _ in missing)
    stop = threading.Event()
    last = -1
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = {pool.submit(_fetch, file, stop) for file in missing}
        try:
            while pending:
                if cancelled and cancelled():
                    raise InterruptedError("已取消准备 RoboDojo 场景资源")
                done, pending = wait(pending, timeout=.25, return_when=FIRST_COMPLETED)
                for future in done:
                    future.result()
                current = sum(_downloaded(file) for file in missing)
                percent = current * 100 // total
                if percent != last:
                    last = percent
                    if progress:
                        progress(current, total)
                    else:
                        print(f"[RoboDojo] {task} 场景资源 {percent}% ({current}/{total})", flush=True)
        finally:
            stop.set()
            for future in pending:
                future.cancel()
