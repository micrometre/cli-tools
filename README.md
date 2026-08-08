# CLI Agent

An AI-powered command-line assistant that runs a **local LLM entirely on your hardware** using Intel OpenVINO GPU acceleration. It can answer questions, execute shell commands, summarise files, debug scripts, and keep your project README up to date — all without sending data to any external service.

## How It Works

Instead of using the Python `llama_cpp` bindings directly, `cli-agent` spawns **`llama-server`** (the pre-built OpenVINO binary) as a background subprocess and communicates with its OpenAI-compatible HTTP API. This gives you real GPU offload via the Intel OpenVINO runtime on supported hardware (Intel Iris Xe, Arc, iGPU, NPU).

```
cli-agent  ──HTTP──▶  llama-server (OPENVINO0)  ──▶  Llama-3.2-3B-Instruct (GGUF)
```

---

## Requirements

| Requirement | Notes |
|---|---|
| Python 3.12+ | `python3.12` must be on `PATH` |
| `llama-server` binary | Pre-built OpenVINO build — see installation below |
| OpenVINO runtime libs | Installed alongside the llama-server binary |
| `huggingface-hub` Python package | For automatic model download |
| Intel CPU / iGPU / Arc GPU | OpenVINO backend; CPU fallback also supported |

> **Model**: `bartowski/Llama-3.2-3B-Instruct-GGUF` (Q4_K_M, ~2 GB) is downloaded automatically from Hugging Face on first run.

---

## Installation

### One-command setup

```bash
bash setup.sh
```

`setup.sh` is fully idempotent — safe to re-run at any time. It performs all five steps automatically:

| Step | What it does |
|------|-------------|
| **1 — llama-server binary** | Runs `scripts/install-llama-global.sh` to install the OpenVINO-enabled `llama-server` to `/usr/local/bin/` and OpenVINO runtime libs to `/usr/local/lib/`. Skipped if already installed and OpenVINO device is detected. |
| **2 — Python venv** | Creates `.venv/` with Python 3.12. Skipped if it already exists. |
| **3 — llama-cpp-python (OpenVINO build)** | Downloads the source tarball and compiles with `GGML_OPENVINO=ON`, pointing CMake at the system OpenVINO and TBB paths. Skipped if the existing wheel already links `libggml-openvino.so`. |
| **4 — Python dependencies** | Installs `huggingface-hub` (used to auto-download the model). |
| **5 — Global install** | Installs `cli-agent` globally via `pipx` so it is available on `PATH`. |

After setup you should see:
```
🎉 Setup complete!

  Run interactively:
    cli-agent

  Summarise a file:
    cli-agent --summarise README.md

  Override OpenVINO device:
    GGML_OPENVINO_DEVICE=CPU cli-agent    # CPU
    GGML_OPENVINO_DEVICE=GPU cli-agent    # Intel iGPU (default)
    GGML_OPENVINO_DEVICE=NPU cli-agent    # Intel NPU
```

### Manual / individual steps

If you prefer to run steps manually, or need to reinstall just one part:

```bash
# 1. Install llama-server OpenVINO binary
bash scripts/install-llama-global.sh

# 2. Create Python venv
python3.12 -m venv .venv && source .venv/bin/activate

# 3. Rebuild llama-cpp-python with OpenVINO
CMAKE_ARGS="-DGGML_OPENVINO=ON \
  -DOpenVINO_DIR=/usr/lib/cmake/openvino2026.2.1 \
  -DTBB_DIR=/opt/intel/openvino_2026.2.1/runtime/3rdparty/tbb/lib/cmake/TBB \
  -DCMAKE_PREFIX_PATH=/usr/local:/opt/intel/openvino_2026.2.1/runtime/3rdparty/tbb" \
FORCE_CMAKE=1 pip install --no-binary llama-cpp-python --force-reinstall llama-cpp-python

# 4. Install cli-agent globally
pipx install . --force && pipx inject cli-agent huggingface-hub
```

### Verify the OpenVINO device

```bash
llama-server --list-devices
# Expected:
#   OPENVINO0: OpenVINO Runtime (XXXX MiB, XXXX MiB free)
```

---

## Usage

### Interactive chat (default)

```bash
cli-agent
```

Starts an interactive session. The assistant can see your current project's file listing and will auto-execute any `bash` code blocks it generates.

```
--- AI Shell Assistant Initialized (type 'quit' to exit) ---
--- Use '/readme'              to read and update README.md ---
--- Use '/run <script>'        to execute a script ---
--- Use '/debug <script>'      to run a script with bash -x tracing ---
--- Use '/summarise <text|file>' to get an AI summary ---
--- Use '/chat'                to start a fresh session ---
```

### One-shot CLI commands

| Command | Description |
|---|---|
| `cli-agent --readme` | Reads the current `README.md`, gathers project context, and rewrites it |
| `cli-agent --run <script>` | Executes a shell script and prints its output |
| `cli-agent --debug <script>` | Runs a shell script with `bash -x` tracing |
| `cli-agent --summarise <text\|file>` | Summarises inline text or a file's contents |
| `echo "text" \| cli-agent --summarise` | Summarises piped stdin |

### Examples

```bash
# Summarise a file
cli-agent --summarise README.md

# Summarise inline text
cli-agent --summarise "Explain what OpenVINO does in two sentences."

# Pipe output into a summary
git log --oneline -20 | cli-agent --summarise

# Run a script
cli-agent --run scripts/install-llama-global.sh

# Debug a failing script
cli-agent --debug scripts/setup.sh

# Regenerate this README
cli-agent --readme
```

---

## OpenVINO Device Selection

The default device is **GPU** (Intel Iris Xe / Arc iGPU via OpenVINO). Override with the environment variable:

```bash
# Intel iGPU / Iris Xe (default)
cli-agent

# Force CPU (slower, but always available)
GGML_OPENVINO_DEVICE=CPU cli-agent

# Intel NPU (if present)
GGML_OPENVINO_DEVICE=NPU cli-agent
```

On startup you will see which device is active:
```
🔷 OpenVINO device: GPU → OPENVINO0  (override with GGML_OPENVINO_DEVICE=CPU|GPU|NPU)
⏳ Starting llama-server with OpenVINO GPU backend...
✅ llama-server ready on port 57193
```

---

## Makefile Targets

| Target | Description |
|---|---|
| `make help` | Show available targets |
| `make start-server` | Start `llama-server` on port 8080 (manual/testing) |
| `make analyze-files` | Send current directory files to the server for analysis |
| `make install-global` | Install `cli-agent` globally with `pipx` |

---

## Project Structure

```
cli-tools/
├── cli_agent/
│   └── cli.py              # Main CLI entry point
├── scripts/
│   ├── install-llama-global.sh   # OpenVINO llama-server installer
│   ├── cli_agent.py
│   ├── cli_tools.py
│   └── hello_loop.sh
├── docs/
├── pyproject.toml          # Package metadata & entry point
├── setup.sh                # Python venv + pip setup
├── Makefile
└── README.md
```

---

## Dependencies

| Package | Purpose |
|---|---|
| `huggingface-hub` | Auto-download the GGUF model on first run |
| `llama-server` (system binary) | OpenVINO-accelerated LLM inference server |
| `llama-cpp-python` ≥ 0.2.0 | Python bindings (optional, rebuilt with OpenVINO) |
| `pipx` | Global installation of the CLI tool |