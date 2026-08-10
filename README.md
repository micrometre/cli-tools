# CLI Agent

## Examples

```bash
# Ask a one-shot question
cli-agent --chat "how many Python files are in this project?"

# Regenerate the README
cli-agent --readme

# Summarise a file
cli-agent --summarise README.md

# Summarise piped input
cat CHANGELOG.md | cli-agent --summarise
```

An AI-powered command-line assistant that runs a local LLM (Llama 3.2 1B via `llama-cpp-python`) to help with terminal tasks, answer questions, summarise text/files, and keep project documentation up to date.

---

## Features

- **Interactive chat loop** — ask questions, get answers, and have shell commands executed automatically
- **One-shot chat** — send a single message and get an instant reply without entering the interactive loop
- **README generator** — reads your project files and rewrites `README.md` with accurate content
- **Summariser** — condenses any text or file into clear bullet-point summaries
- **Auto command execution** — runs `bash` code blocks returned by the AI and feeds output back into the conversation
- **Context-aware** — automatically scans your project directory and key config files on startup

---

## Requirements

- Python ≥ 3.12
- [`llama-cpp-python`](https://github.com/abetlen/llama-cpp-python) ≥ 0.2.0
- [`huggingface-hub`](https://github.com/huggingface/huggingface_hub) ≥ 0.20.0

The model (`Llama-3.2-1B-Instruct-Q4_K_M.gguf`) is downloaded automatically from Hugging Face on first run.


# Recommendation  model (Intel iGPU)

- Llama-3.2-1B-Instruct-Q4_K_M (800 MB)

## Factors	
- Officially validated	It's the only model used in every example in the OpenVINO docs
- iGPU VRAM budget	~800 MB — easily fits in Intel Iris Xe shared memory
- Speed	Very fast decode on GPU with GGML_OPENVINO_STATEFUL_EXECUTION=1
- Context	128K training context (use -c 4096 to stay within iGPU limits)



## Installation

```bash
# 1. Clone the repo
git clone https://github.com/micrometre/cli-tools
cd cli-tools

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate

# 3. Install the package (editable mode)
pip install -e .
```

The `cli-agent` command is now available in your shell.

---

## CLI Commands

### Interactive mode (no arguments)

```bash
cli-agent
```

Starts an interactive session. Type `quit` or `exit` to close.

**In-session commands:**

| Command | Description |
|---|---|
| `/readme` | Read the current `README.md` and rewrite it using AI |
| `/summarise <text or file>` | Summarise provided text or a file path |
| `/chat` | Clear conversation history and start a fresh session |
| `quit` / `exit` | Exit the assistant |

---

### One-shot commands

| Command | Description |
|---|---|
| `cli-agent --chat "<message>"` | Ask a single question and print the answer |
| `cli-agent --readme` | Rewrite `README.md` based on your project files |
| `cli-agent --summarise <text or file>` | Summarise text or a file (also accepts stdin) |



---

## Project Structure

```
cli-tools/
├── cli_agent/
│   └── cli.py          # Main CLI agent entry point
├── scripts/
│   ├── cli_agent.py    # Standalone script version
│   ├── cli_tools.py    # Additional CLI tooling
│   ├── hello_loop.sh   # Example shell script
│   └── install-llama-global.sh  # llama-server global install helper
├── docs/               # Project documentation
├── pyproject.toml      # Package config & entry points
├── setup.sh            # Environment setup script
└── README.md
```

---

## Model

The agent uses **Llama 3.2 1B Instruct** (Q4\_K\_M quantisation, ~800 MB) downloaded from:

```
bartowski/Llama-3.2-1B-Instruct-GGUF
```

GPU offloading is enabled by default (`n_gpu_layers=-1`). Set `n_gpu_layers=0` in `cli.py` to force CPU-only inference.