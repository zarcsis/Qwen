"""Install prebuilt llama.cpp binaries from GitHub releases."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from tqdm import tqdm

from qwen_local import QwenError, gpu
from qwen_local.config import Config

API = "https://api.github.com/repos/ggml-org/llama.cpp"
BUILD_TAG = re.compile(r"^b\d+$")
CURRENT_FILE = "current.json"
SERVER_EXE = "llama-server.exe"
# The oldest build this project was tested with. Builds from before Qwen4 do not load the
# model, and the options that place it in memory are recent too.
MIN_BUILD = 13045


@dataclass(frozen=True)
class Installed:
    tag: str
    backend: str
    bin_dir: Path

    @property
    def server(self) -> Path:
        return self.bin_dir / SERVER_EXE


@dataclass(frozen=True)
class Plan:
    tag: str
    backend: str
    assets: tuple[dict[str, Any], ...]


def _client() -> httpx.Client:
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "qwen-local"}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return httpx.Client(headers=headers, follow_redirects=True, timeout=httpx.Timeout(30.0, read=300.0))


def _gh_cli_token() -> str | None:
    """The github.com token of the GitHub CLI when it is installed and signed in, else None."""
    gh = shutil.which("gh")
    if not gh:
        return None
    cmd = [gh, "auth", "token", "--hostname", "github.com"]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
    except OSError, subprocess.TimeoutExpired:
        return None
    token = result.stdout.strip()
    return token if result.returncode == 0 and token else None


def _rate_limited(response: httpx.Response) -> bool:
    return response.status_code in (403, 429) and response.headers.get("x-ratelimit-remaining") == "0"


def _get_json(client: httpx.Client, url: str, **params: Any) -> Any:
    response = client.get(url, params=params)
    if _rate_limited(response) and "Authorization" not in client.headers and (token := _gh_cli_token()):
        # Anonymous requests are limited to 60 an hour per IP address. A signed-in GitHub CLI
        # has a token with a limit of its own; it is used only once the anonymous limit is hit.
        auth = {"Authorization": f"Bearer {token}"}
        retry = client.get(url, params=params, headers=auth)
        if retry.status_code != 401:  # 401: the CLI's token has expired or was revoked
            print("GitHub API rate limit reached for anonymous requests; using the GitHub CLI's token.")
            client.headers.update(auth)
            response = retry
    if _rate_limited(response):
        raise QwenError(
            "GitHub API rate limit reached; wait an hour, sign in to the GitHub CLI (gh auth login) "
            "or set GITHUB_TOKEN."
        )
    if response.status_code == 404:
        raise QwenError(f"Not found on GitHub: {url}")
    response.raise_for_status()
    return response.json()


def read_installed(cfg: Config) -> Installed | None:
    path = cfg.llama.dir / CURRENT_FILE
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    installed = Installed(data["tag"], data["backend"], cfg.llama.dir / data["bin_dir"])
    return installed if installed.server.is_file() else None


def server_executable(cfg: Config) -> Path:
    if cfg.llama.server:
        if not cfg.llama.server.is_file():
            raise QwenError(f"llama_cpp.server points to a missing file: {cfg.llama.server}")
        return cfg.llama.server
    installed = read_installed(cfg)
    if not installed:
        raise QwenError("llama.cpp is not installed; run: qwen install-llama")
    return installed.server


def _cuda_version(backend: str) -> tuple[int, int] | None:
    """(13, 5) for "cuda-13.5"; None for other backends."""
    match = re.fullmatch(r"cuda-(\d+)\.(\d+)", backend)
    return (int(match.group(1)), int(match.group(2))) if match else None


def too_old(installed: Installed) -> bool:
    """Whether the installed build is older than the oldest one tested with the model."""
    return bool(BUILD_TAG.match(installed.tag)) and int(installed.tag[1:]) < MIN_BUILD


def compatibility_problem(installed: Installed) -> str | None:
    """Why the installed build does not suit the model or this machine's GPU and driver, or None.

    Matters after a model change, and after a GPU swap: e.g. a CUDA 12.4 build has no native
    code for RTX 50 cards.
    """
    if too_old(installed):
        return f"the installed build {installed.tag} is older than b{MIN_BUILD}, the oldest one tested with this model"
    cuda = _cuda_version(installed.backend)
    if cuda is None:
        return None
    gpus = gpu.query_gpus()
    if not gpus:
        return f"the installed {installed.backend} build needs an NVIDIA GPU, but none was found"
    driver = gpu.cuda_driver_version()
    if driver and cuda > driver:
        return (
            f"the installed {installed.backend} build needs a driver that supports CUDA {cuda[0]}.{cuda[1]}; "
            f"this driver supports {driver[0]}.{driver[1]}"
        )
    for g in gpus:
        if g.compute_cap and not gpu.cuda_builds_natively_for(cuda, g.compute_cap):
            return (
                f"the installed {installed.backend} build has no native code for {g.name} "
                f"(compute capability {g.compute_cap_str})"
            )
    return None


def list_devices(server: Path) -> list[str]:
    """Devices llama.cpp can use, as it reports them (e.g. "CUDA0: NVIDIA GeForce RTX 5070 Ti ...")."""
    try:
        result = subprocess.run([server, "--list-devices"], capture_output=True, text=True, timeout=60, check=False)
    except OSError, subprocess.TimeoutExpired:
        return []
    lines = [line.strip() for line in (result.stdout + result.stderr).splitlines()]
    if "Available devices:" not in lines:
        return []
    return [line for line in lines[lines.index("Available devices:") + 1 :] if line]


def _cuda_assets(release: dict[str, Any]) -> dict[tuple[int, int], dict[str, Any]]:
    pattern = re.compile(rf"^llama-{re.escape(release['tag_name'])}-bin-win-cuda-(\d+)\.(\d+)-x64\.zip$")
    found = {}
    for asset in release["assets"]:
        if match := pattern.match(asset["name"]):
            found[(int(match.group(1)), int(match.group(2)))] = asset
    return found


def _plan(release: dict[str, Any], backend: str) -> Plan | None:
    """Pick the assets for a backend, or None if the release does not have them."""
    tag = release["tag_name"]
    by_name = {a["name"]: a for a in release["assets"]}

    if backend == "cuda" or backend.startswith("cuda-"):
        builds = _cuda_assets(release)
        if backend == "cuda":
            # The newest build the driver can run that has native code for every GPU present.
            driver = gpu.cuda_driver_version()
            caps = [g.compute_cap for g in gpu.query_gpus() if g.compute_cap]
            usable = [
                v
                for v in builds
                if (driver is None or v <= driver) and all(gpu.cuda_builds_natively_for(v, c) for c in caps)
            ]
            if not usable:
                return None
            version = max(usable)
        else:
            try:
                major, minor = backend.removeprefix("cuda-").split(".")
                version = (int(major), int(minor))
            except ValueError:
                raise QwenError(f"Bad llama_cpp.backend '{backend}'; expected e.g. cuda-13.5") from None
            if version not in builds:
                return None
        runtime = by_name.get(f"cudart-llama-bin-win-cuda-{version[0]}.{version[1]}-x64.zip")
        if runtime is None:
            return None
        return Plan(tag, f"cuda-{version[0]}.{version[1]}", (builds[version], runtime))

    asset = by_name.get(f"llama-{tag}-bin-win-{backend}-x64.zip")
    return Plan(tag, backend, (asset,)) if asset else None


def _resolve_backend(requested: str) -> str:
    if requested != "auto":
        return requested
    return "cuda" if gpu.cuda_driver_version() else "cpu"


def find_plan(release: str, backend: str) -> Plan:
    backend = _resolve_backend(backend)
    with _client() as client:
        if release != "latest":
            plan = _plan(_get_json(client, f"{API}/releases/tags/{release}"), backend)
            if plan is None:
                raise QwenError(f"llama.cpp {release} has no Windows x64 build for backend '{backend}'.")
            return plan
        # The "latest" release is a semver tag without binaries; the bNNNN builds are prereleases.
        for page in (1, 2, 3):
            for rel in _get_json(client, f"{API}/releases", per_page=30, page=page):
                if BUILD_TAG.match(rel["tag_name"]) and not rel["draft"]:
                    plan = _plan(rel, backend)
                    if plan is not None:
                        return plan
    message = f"No recent llama.cpp release has a Windows x64 build for backend '{backend}'."
    if backend == "cuda":
        driver = gpu.cuda_driver_version()
        driver_cuda = f"{driver[0]}.{driver[1]}" if driver else "unknown"
        cards = ", ".join(f"{g.name} (compute {g.compute_cap_str})" for g in gpu.query_gpus())
        message += (
            f" None of its CUDA builds both runs on this driver (CUDA {driver_cuda}) and has native code "
            f'for {cards}. Update the NVIDIA driver, or set llama_cpp.backend to "vulkan".'
        )
    raise QwenError(message)


def _download(client: httpx.Client, asset: dict[str, Any], dest: Path) -> None:
    expected = None
    digest = asset.get("digest") or ""
    if digest.startswith("sha256:"):
        expected = digest.removeprefix("sha256:")

    already = dest.is_file() and dest.stat().st_size == asset["size"]
    if already and (expected is None or _sha256(dest) == expected):
        print(f"  {asset['name']}: already downloaded")
        return

    part = dest.with_name(dest.name + ".part")
    hasher = hashlib.sha256()
    with client.stream("GET", asset["browser_download_url"]) as response:
        response.raise_for_status()
        with (
            part.open("wb") as f,
            tqdm(total=asset["size"], unit="B", unit_scale=True, unit_divisor=1024, desc=f"  {asset['name']}") as bar,
        ):
            for chunk in response.iter_bytes(1 << 20):
                f.write(chunk)
                hasher.update(chunk)
                bar.update(len(chunk))
    if expected and hasher.hexdigest() != expected:
        part.unlink()
        raise QwenError(f"Checksum mismatch for {asset['name']}; try again.")
    part.replace(dest)


def _sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _retry[T](action: Callable[[], T], attempts: int = 10) -> T:
    """Retry a file operation that antivirus scanners briefly block on Windows."""
    for attempt in range(attempts):
        try:
            return action()
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.5 * (attempt + 1))
    raise AssertionError("unreachable")


def _extract(archives: list[Path], target: Path) -> Path:
    # Extract in place rather than into a staging directory: renaming a directory full of
    # freshly written DLLs fails while Windows Defender scans them. current.json, written
    # after this succeeds, marks the install as complete.
    if target.exists():
        _retry(lambda: shutil.rmtree(target))
    target.mkdir(parents=True)
    root = target.resolve()
    for archive in archives:
        with zipfile.ZipFile(archive) as zf:
            for member in zf.infolist():
                # Refuse entries that would escape the target directory.
                if not (root / member.filename).resolve().is_relative_to(root):
                    raise QwenError(f"Unsafe path in {archive.name}: {member.filename}")
            zf.extractall(target)
    servers = sorted(target.rglob(SERVER_EXE), key=lambda p: len(p.parts))
    if not servers:
        raise QwenError(f"{SERVER_EXE} not found in the downloaded archive.")
    server_dir = servers[0].parent
    if server_dir != target:
        # The CUDA runtime archive is flat; keep its DLLs next to the executables.
        for item in target.iterdir():
            if item.is_file():
                _retry(lambda item=item: shutil.move(item, server_dir / item.name))
    return server_dir


def install(cfg: Config, *, upgrade: bool = False, release: str | None = None, backend: str | None = None) -> Installed:
    if sys.platform != "win32":
        raise QwenError("install-llama downloads Windows x64 builds only; point llama_cpp.server at your llama-server.")

    installed = read_installed(cfg)
    if installed and not (upgrade or release or backend):
        problem = compatibility_problem(installed)
        if problem is None:
            print(f"llama.cpp {installed.tag} ({installed.backend}) is installed: {installed.bin_dir}")
            return installed
        if not too_old(installed) and cfg.llama.backend not in ("auto", "cuda"):
            print(f"warning: {problem}; llama_cpp.backend = {cfg.llama.backend!r} is set explicitly, keeping it.")
            return installed
        # The model, the GPU or the driver changed since the install: fetch a build that matches them.
        print(f"llama.cpp: {problem}; installing a matching build.")

    plan = find_plan(release or cfg.llama.release, backend or cfg.llama.backend)
    print(f"llama.cpp {plan.tag}, backend {plan.backend}")
    if installed and (installed.tag, installed.backend) == (plan.tag, plan.backend):
        print("  already the installed version")
        return installed

    target = cfg.llama.dir / f"{plan.tag}-{plan.backend}"
    downloads = cfg.llama.dir / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    with _client() as client:
        archives = []
        for asset in plan.assets:
            dest = downloads / asset["name"]
            _download(client, asset, dest)
            archives.append(dest)
    bin_dir = _extract(archives, target)

    current = {"tag": plan.tag, "backend": plan.backend, "bin_dir": bin_dir.relative_to(cfg.llama.dir).as_posix()}
    (cfg.llama.dir / CURRENT_FILE).write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
    for archive in archives:
        archive.unlink()
    if installed and installed.bin_dir.exists():
        # Keep only the active build; the previous one is ~1 GB of DLLs.
        old_root = cfg.llama.dir / installed.bin_dir.relative_to(cfg.llama.dir).parts[0]
        shutil.rmtree(old_root, ignore_errors=True)

    result = Installed(plan.tag, plan.backend, bin_dir)
    version = subprocess.run([result.server, "--version"], capture_output=True, text=True, check=False)
    print("  " + (version.stdout + version.stderr).strip().replace("\n", "\n  "))
    return result
