"""Build and run the llama-server command line."""

from __future__ import annotations

import re
import socket
import subprocess
import sys
from dataclasses import dataclass

from qwen_local import QwenError, gguf, gpu, llama, ram
from qwen_local.config import Config


@dataclass(frozen=True)
class ServeOptions:
    """Command-line overrides; None keeps the value from config.toml."""

    host: str | None = None
    port: int | None = None
    ctx_size: int | None = None
    gpu_layers: str | None = None
    vision: bool | None = None
    mtp: bool | None = None
    reasoning_effort: str | None = None
    extra_args: tuple[str, ...] = ()


# VRAM that MTP took in tests on top of the model: the context and compute buffers of the
# draft layer. llama-server's own fitting accounts for it, but llama-fit-params, which the
# planning below runs, does not accept the speculative-decoding options.
MTP_VRAM_MIB = 860
# Below this size a cache of MoE experts is not worth having; llama.cpp's own fitting,
# which keeps the experts of whole layers on the GPU, takes over.
MIN_MOE_CACHE_MIB = 1024
# With a GPU cache, llama.cpp leaves the experts in the Windows file cache when they fit in
# 1.2 times the RAM that is available once the server has loaded; otherwise it reads them
# from disk when needed. In tests the server took ~2.5 GiB of the RAM available before its start.
FILE_CACHE_HEADROOM = 1.2
CACHE_SERVER_RAM_MIB = 2560
# With llama.cpp's fitting, the server's working set in tests was ~3.5 GiB above the experts
# that it keeps in RAM.
FIT_SERVER_RAM_MIB = 3584


@dataclass(frozen=True)
class MemoryPlan:
    """Context size and placement of the weights, chosen for the VRAM and RAM that are free right now."""

    args: tuple[str, ...]  # llama-server options
    report: str | None = None  # one line for the user; None when nothing could be measured
    moe_cache_mib: int | None = None  # size of the GPU cache of MoE experts, if the plan uses one


@dataclass(frozen=True)
class _Fit:
    """What llama.cpp's own fitting does with the model."""

    ctx: int
    gpu_layers: int
    total_layers: int
    layers_with_experts_in_ram: int

    @property
    def whole_model_on_gpu(self) -> bool:
        return self.gpu_layers >= self.total_layers and self.layers_with_experts_in_ram == 0


@dataclass(frozen=True)
class _Vram:
    """llama.cpp's estimate of the VRAM a setup takes, in MiB."""

    weights: int
    context: int
    compute: int

    @property
    def total(self) -> int:
        return self.weights + self.context + self.compute


def _pick[T](override: T | None, default: T) -> T:
    return default if override is None else override


def _require_model(cfg: Config) -> None:
    for path in cfg.model.paths:
        if not path.is_file():
            raise QwenError(f"Model file missing: {path}\nRun: qwen download")


def _shared_args(cfg: Config) -> list[str]:
    """Options that llama-server and llama-fit-params both get: they decide the memory use."""
    s = cfg.server
    return [
        "--load-mode", s.load_mode,
        "--flash-attn", s.flash_attn,
        "--cache-type-k", s.cache_type_k,
        "--cache-type-v", s.cache_type_v,
        "--parallel", str(s.parallel),
        "--batch-size", str(s.batch_size),
        "--ubatch-size", str(s.ubatch_size),
    ]  # fmt: skip


def _fit_tool(cfg: Config, args: list[str]) -> str | None:
    """Run llama-fit-params on the model and return what it prints, or None if it cannot run."""
    try:
        exe = llama.server_executable(cfg).with_name("llama-fit-params.exe")
    except QwenError:
        return None
    if not exe.is_file():
        return None
    cmd = [str(exe), "--model", str(cfg.model.path), *_shared_args(cfg), *args]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
    except OSError, subprocess.TimeoutExpired:
        return None
    return result.stdout if result.returncode == 0 else None


def _fit(cfg: Config, args: list[str]) -> _Fit | None:
    """Ask llama.cpp what context and how many layers fit in the free VRAM."""
    out = _fit_tool(cfg, args)
    ctx = re.search(r"-c (\d+)", out or "")
    layers = re.search(r"-ngl (-?\d+)", out or "")
    total = gguf.gpu_layer_count(cfg.model.path)
    if not out or not ctx or not layers or not total:
        return None
    on_gpu = int(layers.group(1))
    # When a MoE model does not fit, llama.cpp first moves the experts of whole layers to RAM
    # with tensor overrides such as `blk\.28\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU`.
    in_ram = len(set(re.findall(r"blk\\\.(\d+)\\\.", out)))
    return _Fit(int(ctx.group(1)), total if on_gpu < 0 else on_gpu, total, in_ram)  # -1 means all layers


def _estimate_vram(cfg: Config, ctx: int, *, experts_in_ram: bool) -> _Vram | None:
    """llama.cpp's estimate of the VRAM the model takes at this context size."""
    args = ["--fit-print", "on", "--ctx-size", str(ctx)]
    if experts_in_ram:
        args.append("--cpu-moe")
    # One line per device: its name, then MiB for the weights, the context and the compute buffers.
    for line in (_fit_tool(cfg, args) or "").splitlines():
        parts = line.split()
        if len(parts) == 4 and parts[0] != "Host" and all(p.isdecimal() for p in parts[1:]):
            return _Vram(int(parts[1]), int(parts[2]), int(parts[3]))
    return None


def plan_memory(cfg: Config, opts: ServeOptions) -> MemoryPlan:
    """Decide the context size and where the weights go.

    Qwen4 is a mixture-of-experts model: each token uses 8 of the 256 experts of a layer,
    and the experts are most of the weights. When the whole model fits in the free VRAM,
    llama.cpp's own fitting places it. When it does not, there are two ways to split it:

    - A cache: all experts stay in RAM and the VRAM left over holds the most used ones.
      It generated the fastest in tests, but only while the experts fit in the file cache.
      Otherwise llama.cpp reads them from disk when it needs them, and prompts take
      several times longer to process.
    - llama.cpp's fitting: the experts of some layers go to the GPU and the other layers'
      experts run on the CPU. Generation is slower; it needs about half the RAM.

    The cache is used when there is RAM for it, the fitting when there is RAM only for that,
    and the cache again when there is RAM for neither: reading from disk beats swapping.
    """
    s = cfg.server
    ctx = _pick(opts.ctx_size, s.ctx_size)
    gpu_layers = _pick(opts.gpu_layers, s.gpu_layers)
    shared = _shared_args(cfg)

    if gpu_layers != "auto":
        # An explicit layer count turns off llama.cpp's fitting, which then needs a context size.
        return MemoryPlan((*shared, "--gpu-layers", gpu_layers, "--ctx-size", str(ctx or s.min_ctx_size)))

    # Without --ctx-size, llama.cpp picks the largest context that fits, down to --fit-ctx.
    ctx_args = ["--ctx-size", str(ctx)] if ctx > 0 else ["--fit-ctx", str(s.min_ctx_size)]
    fitted = (*shared, "--fit-target", str(s.fit_target_mib), *ctx_args)
    fixed_ctx = ctx or s.min_ctx_size

    def cached(size_mib: int, report: str | None) -> MemoryPlan:
        args = (*shared, "--ctx-size", str(fixed_ctx), "--cpu-moe", "--moe-cache-mib", str(size_mib))
        return MemoryPlan(args, report, size_mib)

    if s.moe_cache.isdecimal():
        return cached(int(s.moe_cache), None)

    gpus = gpu.query_gpus()
    if not gpus:
        return MemoryPlan(fitted)
    free = max(g.free_mib for g in gpus)
    mtp = MTP_VRAM_MIB if _pick(opts.mtp, s.mtp) else 0
    fit = _fit(cfg, ["--fit-target", str(s.fit_target_mib + mtp), *ctx_args])
    if fit is None:
        return MemoryPlan(fitted)
    if fit.whole_model_on_gpu:
        # An estimate: llama-server's own fitting tends to settle on a somewhat larger context.
        return MemoryPlan(
            fitted, f"the whole model fits on the GPU (~{fit.ctx} tokens of context, {free} MiB VRAM free)."
        )
    unfit = f"the model does not fit in the free VRAM ({free} MiB)"
    only_experts_in_ram = fit.gpu_layers >= fit.total_layers

    if s.moe_cache == "auto" and len(gpus) == 1:
        whole = _estimate_vram(cfg, fixed_ctx, experts_in_ram=False)
        base = _estimate_vram(cfg, fixed_ctx, experts_in_ram=True)
        if whole is not None and base is not None:
            experts = whole.weights - base.weights
            vision = _pick(opts.vision, s.vision) and s.mmproj_offload and cfg.model.mmproj_path.is_file()
            mmproj = cfg.model.mmproj_path.stat().st_size // 2**20 if vision else 0
            size = free - base.total - s.fit_target_mib - mtp - mmproj
            if experts > 0 and size >= MIN_MOE_CACHE_MIB:
                memory = ram.query_ram()
                cache_ram = int(experts / FILE_CACHE_HEADROOM) + CACHE_SERVER_RAM_MIB
                cache = f"a {size} MiB GPU cache holds its most used experts"
                if memory is None or memory.available_mib >= cache_ram:
                    return cached(size, f"{unfit}: {cache} and the rest stay in RAM ({fixed_ctx} tokens of context).")
                available = f"{memory.available_mib / 1024:.1f} GiB of RAM is available"
                enough = f"{cache_ram / 1024:.0f} GiB or more available at startup"
                # The fitting leaves the experts of some blocks in RAM. Every block has as many
                # experts, and the last of the layers is the output layer, not a block.
                fit_ram = experts * fit.layers_with_experts_in_ram // (fit.total_layers - 1) + FIT_SERVER_RAM_MIB
                if only_experts_in_ram and memory.available_mib >= fit_ram:
                    return MemoryPlan(
                        fitted,
                        f"{unfit} and only {available}: the experts of {fit.layers_with_experts_in_ram} layers run "
                        f"on the CPU (~{fit.ctx} tokens of context). With {enough}, all experts stay in RAM "
                        "behind a GPU cache of the most used ones, which generates faster.",
                    )
                return cached(
                    size,
                    f"{unfit}: {cache} ({fixed_ctx} tokens of context). Only {available}, so llama.cpp reads the "
                    f"other experts from disk when it needs them, which is slower; with {enough} it keeps them in RAM.",
                )

    where = f"~{fit.ctx} tokens of context, {free} MiB VRAM free"
    if only_experts_in_ram:
        detail = f"the experts of {fit.layers_with_experts_in_ram} layers do not fit on the GPU ({where}) and run"
    else:
        detail = f"only {fit.gpu_layers} of {fit.total_layers} layers fit on the GPU ({where}); the rest run"
    slower = "slower" if only_experts_in_ram else "much slower"
    return MemoryPlan(
        fitted, f"{detail} on the CPU, which is {slower}. Close GPU-heavy apps or lower the context size."
    )


def build_command(cfg: Config, opts: ServeOptions, plan: MemoryPlan | None = None) -> list[str]:
    s = cfg.server
    m = cfg.model
    _require_model(cfg)
    if plan is None:
        plan = plan_memory(cfg, opts)

    sampling = cfg.thinking
    cmd = [
        str(llama.server_executable(cfg)),
        "--model", str(m.path),
        "--alias", m.alias,
        "--host", _pick(opts.host, s.host),
        "--port", str(_pick(opts.port, s.port)),
        *plan.args,
        "--temp", str(sampling.temperature),
        "--top-p", str(sampling.top_p),
        "--top-k", str(sampling.top_k),
        "--min-p", str(sampling.min_p),
        "--presence-penalty", str(sampling.presence_penalty),
        "--repeat-penalty", str(sampling.repeat_penalty),
    ]  # fmt: skip

    if s.threads > 0:
        cmd += ["--threads", str(s.threads)]

    effort = _pick(opts.reasoning_effort, s.reasoning_effort)
    if effort == "off":
        cmd += ["--reasoning", "off"]
    else:
        cmd += ["--reasoning-effort", effort]

    if _pick(opts.vision, s.vision):
        if not m.mmproj_path.is_file():
            raise QwenError(f"Vision projector missing: {m.mmproj_path}\nRun: qwen download --vision")
        cmd += ["--mmproj", str(m.mmproj_path)]
        if not s.mmproj_offload:
            cmd.append("--no-mmproj-offload")
    else:
        cmd.append("--no-mmproj")

    if _pick(opts.mtp, s.mtp):
        # Drafts with the MTP layer stored in the model file itself.
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(s.mtp_draft_max)]

    return cmd + list(s.extra_args) + list(opts.extra_args)


def _port_in_use(host: str, port: int) -> bool:
    probe = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((probe, port)) == 0


def build_warning(cfg: Config) -> str | None:
    """A warning when the installed llama.cpp build does not match the model or the GPU (e.g. after a GPU swap)."""
    if cfg.llama.server:
        return None
    installed = llama.read_installed(cfg)
    problem = installed and llama.compatibility_problem(installed)
    if not problem:
        return None
    consequence = "llama.cpp may fail to load the model, fall back to the CPU or run slowly"
    return f"{problem}. {consequence}; run .\\setup.ps1 to fix it."


def ensure_port_free(host: str, port: int) -> None:
    if _port_in_use(host, port):
        raise QwenError(f"Port {port} is already in use; is the server already running? Use --port to pick another.")


def serve(cfg: Config, opts: ServeOptions, *, dry_run: bool = False) -> int:
    host = _pick(opts.host, cfg.server.host)
    port = _pick(opts.port, cfg.server.port)
    _require_model(cfg)
    if not dry_run:
        # Before planning: a server that is already running holds the VRAM the plan would count on.
        ensure_port_free(host, port)
    plan = plan_memory(cfg, opts)
    cmd = build_command(cfg, opts, plan)
    print(subprocess.list2cmdline(cmd))
    if dry_run:
        return 0

    if warning := build_warning(cfg):
        print(f"warning: {warning}")
    if plan.report:
        print(f"Memory check: {plan.report}")
    shown_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    print(f"\nWeb UI and OpenAI-compatible API: http://{shown_host}:{port}  (API base: /v1, Ctrl+C stops)\n")
    # Print before llama-server's own output, also when stdout is redirected to a file.
    sys.stdout.flush()

    proc = subprocess.Popen(cmd)
    try:
        return proc.wait()
    except KeyboardInterrupt:
        # The console delivers Ctrl+C to llama-server as well; let it shut down cleanly.
        try:
            return proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            return proc.wait()
