"""What exactly was run: code version, library versions, machine."""
import hashlib
import importlib.metadata
import os
import platform
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

from . import paths


def command(*args: str) -> str:
    return subprocess.run(args, capture_output=True, text=True, check=True, cwd=paths.ROOT).stdout.strip()


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def code() -> dict:
    changed = command("git", "status", "--porcelain", "--", "unity", "scripts", "configs", "python")
    return {"git_commit": command("git", "rev-parse", "HEAD"), "uncommitted_changes": bool(changed)}


def versions() -> dict:
    pinned = dict(line.split("=", 1) for line in (paths.ROOT / "versions.env").read_text().splitlines() if "=" in line and line[0] != "#")
    libraries = ("mlagents", "torch", "numpy", "onnxruntime", "protobuf", "grpcio")
    return {"unity": pinned["UNITY_VERSION"], "ml_agents_commit": pinned["ML_AGENTS_COMMIT"], "python": platform.python_version(),
            **{name: importlib.metadata.version(name) for name in libraries}}


def machine() -> dict:
    return {"chip": command("sysctl", "-n", "machdep.cpu.brand_string"), "cores": os.cpu_count(), "macos": platform.mac_ver()[0]}


def app_id(app: Path) -> str:
    """Identifies a build by our own compiled code and scene, which are all that changes from one build to the next."""
    data = app / "Contents" / "Resources" / "Data"
    digest = hashlib.sha1()
    for file in (data / "Managed" / "RocketCarRL.dll", data / "level0", data / "sharedassets0.assets"):
        digest.update(file.read_bytes())
    return digest.hexdigest()[:12]


def keep_app(app: Path = paths.APP) -> Path:
    """Sets the current build aside, so that `make build` cannot pull it out from under a run, and later evaluations use the
    same one. APFS shares the disk blocks, so this takes no time and almost no space."""
    kept = app.parent / "kept" / app_id(app) / app.name
    if not kept.exists():
        kept.parent.mkdir(parents=True, exist_ok=True)
        unfinished = kept.with_name(f"{app.name}.{os.getpid()}")
        subprocess.run(["cp", "-Rc", str(app), str(unfinished)], check=True)
        try:
            unfinished.rename(kept)
        except OSError:      # another process was faster
            shutil.rmtree(unfinished)
    return kept
