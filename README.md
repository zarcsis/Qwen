# qwen-local

Run [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) locally on Windows with
[llama.cpp](https://github.com/ggml-org/llama.cpp), using the
[Unsloth Dynamic IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) GGUF (32 GB).
You get a web chat UI, an OpenAI-compatible API, and a terminal chat client.

Everything stays inside this folder: the Python interpreter (`.python`), the virtual
environment (`.venv`), llama.cpp (`runtime`) and the model weights (`models`).

## Requirements

- Windows 10/11 x64, PowerShell 7 or Windows PowerShell 5.1
- NVIDIA GPU with 16 GB of VRAM or more and a recent driver. Tested on an RTX 4080; nothing
  in the setup is specific to one card (see [Changing the GPU](#changing-the-gpu)). The
  model does not fit in 16 GB, so part of it stays in RAM
  (see [Speed and memory](#speed-and-memory)). Without an NVIDIA GPU, the CPU build of
  llama.cpp is used; that was not tested with this model.
- 32 GB of RAM. On a 16 GB card, full speed needs ~16 GiB of it available when the server
  starts.
- ~35 GB free on an SSD: model 32.04 GB, llama.cpp ~1 GB, optional vision projector 0.9 GB.
  llama.cpp keeps reading a third of the model from the disk while it runs.
- A recent llama.cpp (tested with b13045). `setup.ps1` installs the latest build, and
  replaces an installed one that is older than b13045.
- [uv](https://docs.astral.sh/uv/); `setup.ps1` installs it when it is missing

## Quick start

```powershell
.\setup.ps1     # uv, Python, dependencies, llama.cpp, model download (32 GB)
.\serve.ps1     # start the server; keep this window open
```

Open http://127.0.0.1:8080 for the web UI, or chat in a second terminal:

```powershell
.\chat.ps1
```

For image input, run `.\setup.ps1 -Vision` (downloads the 0.9 GB vision projector) and
start the server with `.\serve.ps1 --vision`.

## Commands

`.\qwen.ps1 <command>` runs the CLI with the project's Python. Once `setup.ps1` has run,
`uv run qwen <command>` works as well.

| Command | What it does |
| --- | --- |
| `doctor` | Shows the GPU, free VRAM and how the model will be placed, installed llama.cpp, files and server status |
| `setup [--vision] [--upgrade-llama]` | `install-llama` + `download` + `doctor` |
| `install-llama [--upgrade] [--release bNNNN] [--backend cuda-13.5]` | Downloads a prebuilt llama.cpp from GitHub |
| `download [--vision]` | Downloads the model files from Hugging Face |
| `serve [--ctx N] [--vision] [--mtp] [--effort low] [--dry-run]` | Runs `llama-server` |
| `chat [-p "question"] [--no-think] [--effort low] [--hide-thinking]` | Terminal chat; `-p` asks once and exits |
| `bench [--profile default\|mtp] [--runs 3] [--ctx N] [--prompt "..."]` | Starts its own server per profile and measures prompt and generation speed |

`serve.ps1` and `chat.ps1` pass their arguments through, e.g. `.\serve.ps1 --ctx 65536`.
Options that `serve` does not know go to `llama-server` unchanged: `.\serve.ps1 --metrics`.
`--dry-run` prints the resulting `llama-server` command line.

In `chat`, type `/think off`, `/effort low`, `/reset` or `/exit`; `"""` starts and ends a
multi-line message.

## Configuration

Settings live in [config.toml](config.toml). Put personal overrides in `config.local.toml`
(same layout, only the keys you change; git-ignored), for example:

```toml
[server]
ctx_size = 65536
reasoning_effort = "high"
```

Main settings:

- `server.ctx_size = 0`: automatic. When the whole model fits in the free VRAM, llama.cpp
  picks the largest context window that fits with it, up to the model's 1,048,576 tokens.
  When it does not fit (a 16 GB card), the context is `server.min_ctx_size`: 262,144 tokens.
  A token of context takes ~14 KiB of VRAM at `q8_0`: 3.4 GiB for 262,144 tokens, 0.9 GiB
  for 65,536. On a 16 GB card a smaller context leaves more VRAM for the experts and
  generates faster; see [Speed and memory](#speed-and-memory).
- `server.moe_cache = "auto"`: how the model is split between the GPU and RAM when it does
  not fit in the VRAM; see [Speed and memory](#speed-and-memory).
- `server.reasoning_effort`: `xhigh` (longest thinking), `high` (the model's own default),
  `low`, or `off`.
- `sampling.thinking` / `sampling.instruct`: the sampling settings the Qwen team recommends
  for each mode.
- `model.file`: to try another quant from the same repository, e.g. the smaller
  `UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf`. The model is a GGUF split into
  two files; name the first, and the second is downloaded with it.
- `model.revision`: the commit of the model repository to use. The repository replaces
  its files from time to time. To update, put a newer commit there and run
  `.\qwen.ps1 download`, which downloads the changed files again in full.
- `llama_cpp.release`: `latest` or a pinned build tag. Update with
  `.\qwen.ps1 install-llama --upgrade`.

## Using the API

The server speaks the OpenAI Chat Completions API at `http://127.0.0.1:8080/v1`; the model
name is `qwen4-35b-a3b` and no API key is needed.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
response = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Hello!"}],
    # Optional: thinking depth for this request.
    reasoning_effort="low",
)
print(response.choices[0].message.content)
```

The reasoning comes back separately in `message.reasoning_content`.

`reasoning_effort` takes `low`, `high` or `xhigh`, and `none` to answer without thinking;
the server rejects `minimal`, `medium` and `max`, which the model does not have. Requests
without thinking should use the instruct sampling:
`temperature=0.7, top_p=0.8, presence_penalty=1.5`.

Two things differ from Qwen3:

- `chat_template_kwargs: {"enable_thinking": false}` alone fails with "Conflicting thinking
  settings", because the server adds its default effort to the request. Send
  `reasoning_effort: "none"` instead.
- When the server itself runs with `reasoning_effort = "off"`, a request turns thinking on
  with `chat_template_kwargs: {"enable_thinking": true}`, plus `reasoning_effort` for a
  level other than `high`.

## Speed and memory

Qwen4-35B-A3B is a mixture-of-experts model. Each of its 40 layers has 256 experts and a
token uses 8 of them, so the model reads far less memory per token than a dense model of
its size. At 4 bits it consists of:

| Part | Size | Where it goes on a 16 GB card |
| --- | --- | --- |
| Experts | 16.3 GiB | RAM, with the most used ones cached in VRAM |
| Everything else in the layers | 2.0 GiB | VRAM |
| Context of 262,144 tokens and working buffers | ~6 GiB | VRAM |
| N-gram embedding table (the second model file) | 10.7 GiB | Stays on the disk; llama.cpp reads the rows it needs |

When the whole model fits in the free VRAM, llama.cpp places it there; that needs about
25 GiB free and was not tested. When it does not, `serve` picks one of two splits from the
RAM that is available at that moment, and prints which one and why:

- **Expert cache** (16 GiB of RAM or more available): all experts stay in RAM, in the Windows
  file cache, and the VRAM that is left (~5 GiB) holds the most used ones.
- **Experts of some layers on the CPU** (14.5-16 GiB available): llama.cpp's own placement.
  The experts of 13 of the 40 layers go to the GPU; those of the other 27 stay in RAM and
  run on the CPU. It takes ~14.5 GiB of RAM.

With less RAM than that, the expert cache is used and llama.cpp reads the experts from the
disk as it needs them.

The context shares the VRAM with the experts. With their working buffers, 262,144 tokens
take 3.1 GiB more than 65,536. With `--ctx 65536` the expert cache is ~8.5 GiB, the experts
of 20 layers fit on the GPU instead of 13, and that placement is used with 12-16 GiB of RAM
available.

Most of the measurements were made with a 65,536-token context, which was the default
before: on an RTX 4080 with llama.cpp b13045 (i9-13900KF, 32 GB of RAM, Windows 11, driver
621.47), in tokens/s. Generation: 400 tokens without thinking, after two warm-up answers;
prompt: 3,000 tokens; medians of 4 to 10 runs. `.\qwen.ps1 bench --ctx 65536` repeats
them on your machine; without `--ctx` it measures the default context.

| Setup | Context | Generation | Prompt |
| --- | --- | --- | --- |
| Expert cache, 16 GiB of RAM available | 65,536 | 84 | 1,330-1,460 |
| Experts of 20 layers on the CPU (12-16 GiB available, or `moe_cache = "off"`) | 65,536 | 68-70 | 1,880-2,120 |
| The same with `--mtp` | 65,536 | 71 | 1,700 |
| Expert cache, experts read from the disk (less than 12 GiB available) | 65,536 | 60 | 370 |
| The same with b13046, 7-10 GiB available, 3 runs | 65,536 | 49 | 310 |
| The same with the default context | 262,144 | 30 | 340 |
| Qwen3.8-27B, the previous model: all on the GPU | 26K | 33-39 | 1,570-1,890 |

- The default context was measured only with the experts read from the disk, where it
  generates at 30 tokens/s against 49 with 65,536 tokens. With 16 GiB of RAM available it
  was not measured. Its expert cache is ~5 GiB, so the cache sizes below suggest about 60
  tokens/s instead of 84.
- The split is chosen when the server starts. If other programs take the RAM later,
  Windows drops experts from the file cache, and answers slow down until they are read
  again. Next to memory-hungry programs, `moe_cache = "off"` is the steadier choice.
- With experts on the CPU, generation also depends on what else uses the CPU: 55-63
  tokens/s while a compiler was running.
- With the expert cache, the first answers after a start are slower, while the cache fills
  with the experts that the text uses: 49, 70 and 81 tokens/s for the first three answers
  of 400 tokens, then 81-94.
- Long prompts are processed faster than the 3,000-token one of the benchmark: a
  50,000-token prompt ran at 1,890 tokens/s with the expert cache.
- `server.ubatch_size = 2048` matters with the expert cache, because every step of prompt
  processing uploads the experts it uses: 1,300 tokens/s at 2048, 940 at 1024, 90 at 256.
- MTP (multi-token prediction, `--mtp`) uses the draft layer built into the model file to
  guess the next tokens. On this card it brought nothing. With the experts of some layers
  on the CPU: 71 tokens/s with two draft tokens (56% of the guesses accepted) and 65 with
  three (43%), against 68-70 without. With the expert cache it was not faster either, and
  the draft layer takes 0.8 GiB of VRAM from the cache. It may pay off on a GPU that holds
  the whole model, as it did for Qwen3.8; that was not tested.
- `server.load_mode = "mmap"` lets Windows take the experts' RAM back when other programs
  need it. With `"auto"` llama.cpp pins them in RAM, which was no faster.
- Browsers, games and other GPU apps reduce the free VRAM and therefore the expert cache.
  With a 65,536-token context and the experts in RAM, generation was at 81-84 tokens/s with
  a cache of 8.4 GiB or more, 64 with 6 GiB and 49 with 3 GiB.
- On Windows, set *CUDA - Sysmem Fallback Policy* to *Prefer No Sysmem Fallback* in the
  NVIDIA Control Panel (for `llama-server.exe`, or globally). Otherwise the driver may
  silently move VRAM into system RAM, which is far slower than llama.cpp's own placement.
- Vision keeps the projector on the CPU by default (`mmproj_offload = false`) so it does not
  take VRAM from the model; set it to `true` if you have room.

Qwen3.8-27B ran at 39 tokens/s on the RTX 4080 and 47 on an RTX 5070 Ti with llama.cpp
b12728 (64 and 70 with MTP), and processed prompts at 1,890 and 1,440 tokens/s; with b13045
the RTX 4080 gave 33 and ~1,650. Qwen4 has not been measured on the RTX 5070 Ti.

## Changing the GPU

Nothing in the configuration is tied to one card. After swapping the GPU or updating the
driver, run `.\setup.ps1` again:

- It checks the installed llama.cpp build against the GPU and driver, and replaces it when
  they no longer match. `doctor` and `serve` warn about a mismatch too.
- `install-llama` picks the newest CUDA build that the driver supports and that has native
  code for every GPU present. RTX 50 cards (Blackwell, compute capability 12.0) need a build
  made with CUDA 12.8 or newer, which means the CUDA 13 build. GPUs older than the RTX 20
  series (compute capability below 7.5) need the CUDA 12 build.
- The placement of the model and the context adapt to the new card's VRAM.

`.\qwen.ps1 bench` then measures the new card; each run is appended to
`runtime\bench\results.jsonl`.

## Layout

```
setup.ps1, serve.ps1, chat.ps1, qwen.ps1   entry points
scripts/env.ps1                            keeps uv's Python inside .python
config.toml                                settings
src/qwen_local/                            the `qwen` CLI
.python/  .venv/                           project-local Python and environment
runtime/llama.cpp/                         llama.cpp builds (current.json marks the active one)
models/                                    GGUF files
```

## Uninstall

Delete the folder. Nothing is installed outside it, apart from uv itself, the uv cache
(`uv cache clean` empties it) and a few small files huggingface_hub keeps in
`~\.cache\huggingface`.
