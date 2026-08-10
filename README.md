# CLI Agent

An AI-powered command-line assistant that runs a **local LLM** (via `llama-cpp-python`) to help with terminal tasks, answer questions, summarise text/files, analyse log files, and keep project documentation up to date — entirely offline, no API keys required.

---

## Quick Examples

```bash
# --- 1B model: fastest, great for quick questions and simple tasks ---
cli-agent --model 1b --chat "what is the difference between apt and apt-get?"
cli-agent --model 1b --summarise README.md

# --- 3B model (default): best balance of speed and quality ---
cli-agent --journalctl ssh                          # analyse SSH journal
cli-agent --logs /var/log/syslog                   # analyse syslog
cli-agent --summarise README.md                    # summarise a file
cat CHANGELOG.md | cli-agent --summarise           # summarise piped input
cli-agent --chat "how many Python files are in this project?"
cli-agent --readme                                 # regenerate README.md

# --- 8B model (DeepSeek): best quality, deeper reasoning ---
cli-agent --model 8b --journalctl nginx --lines 100
cli-agent --model 8b --logs /var/log/auth.log
cli-agent --model 8b --journalctl kernel --lines 100 --boot
cli-agent --model 8b --chat "explain what is causing these kernel errors"
```

---

## Features

- **Interactive chat loop** — ask questions, get answers, and have shell commands executed automatically
- **One-shot chat** — send a single message and get an instant reply without entering the interactive loop
- **Log file analyser** (`--logs`) — reads any log file and produces structured insights: errors, warnings, activity summary, and recommendations
- **systemd journal analyser** (`--journalctl`) — runs `journalctl` for any unit (e.g. `ssh`, `nginx`, `NetworkManager`) and analyses the output with AI
- **Model selector** (`--model`) — choose between the 1B, 3B, or 8B model at runtime; works with any command
- **README generator** — reads your project files and rewrites `README.md` with accurate content
- **Summariser** — condenses any text or file into clear bullet-point summaries; accepts stdin
- **Auto command execution** — runs `bash` code blocks returned by the AI and feeds output back into the conversation
- **Context-aware** — automatically scans your project directory and key config files on startup

---

## Requirements

- Python ≥ 3.12
- [`llama-cpp-python`](https://github.com/abetlen/llama-cpp-python) ≥ 0.2.0
- [`huggingface-hub`](https://github.com/huggingface/huggingface_hub) ≥ 0.20.0
- `journalctl` available (standard on Debian/Ubuntu with systemd)

Models are downloaded automatically from Hugging Face on first use.

---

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

### `--model` — select a model (global flag, works with any command)

```bash
cli-agent --model <alias> [command ...]
```

| Alias | Model | Size |
|---|---|---|
| `1b` | Llama-3.2-1B-Instruct Q4_K_M | ~800 MB |
| `3b` *(default)* | Llama-3.2-3B-Instruct Q4_K_M | ~2 GB |
| `8b` / `deepseek` | DeepSeek-R1-Distill-Llama-8B Q4_K_M | ~5 GB |

```bash
cli-agent --model 1b --journalctl ssh
cli-agent --model deepseek --logs /var/log/syslog
cli-agent --model 3b          # interactive chat
```

---

### `--journalctl` — analyse systemd journal logs

```bash
cli-agent --journalctl [unit] [--lines N] [--boot]
```

| Option | Default | Description |
|---|---|---|
| `unit` | *(all)* | systemd unit name, e.g. `ssh`, `nginx`, `NetworkManager` |
| `--lines N` | `200` | Number of most-recent lines to fetch |
| `--boot` | off | Limit to entries from the current boot only |

```bash
cli-agent --journalctl ssh
cli-agent --journalctl nginx --lines 100
cli-agent --journalctl kernel --boot
cli-agent --model 8b --journalctl sshd --lines 50 --boot
```

The AI response is structured into four sections:
- 🔴 **Errors & Critical Issues**
- ⚠️ **Warnings**
- 📊 **Activity Summary**
- 💡 **Recommendations**

---

### `--logs` — analyse a log file

```bash
cli-agent --logs [/path/to/logfile]
```

Defaults to `/var/log/syslog` if no path is given. Reads the most recent lines and produces the same four-section analysis as `--journalctl`.

```bash
cli-agent --logs
cli-agent --logs /var/log/auth.log
cli-agent --logs /var/log/kern.log
sudo cli-agent --logs /var/log/syslog   # if permission denied
```

---

### `--chat` — one-shot question

```bash
cli-agent --chat "<message>"
```

```bash
cli-agent --chat "what services are running on port 80?"
cli-agent --model 1b --chat "explain what a Makefile does"
```

---

### `--summarise` — summarise text or a file

```bash
cli-agent --summarise <text or file>
echo "..." | cli-agent --summarise
```

```bash
cli-agent --summarise README.md
cli-agent --summarise "the quick brown fox..."
cat /var/log/dpkg.log | cli-agent --summarise
```

---

### `--readme` — regenerate README.md

```bash
cli-agent --readme
```

Reads key project files (`pyproject.toml`, `setup.py`, `requirements.txt`, Python sources, etc.) and rewrites `README.md` with accurate, up-to-date content.

---

### Interactive mode (no arguments)

```bash
cli-agent
```

Starts an interactive session. Type `quit` or `exit` to close.

**In-session slash commands:**

| Command | Description |
|---|---|
| `/journalctl [unit] [--lines N] [--boot]` | Analyse systemd journal for a unit |
| `/logs [file]` | Analyse a log file (default: `/var/log/syslog`) |
| `/summarise <text or file>` | Summarise provided text or a file |
| `/readme` | Read the current `README.md` and rewrite it using AI |
| `/chat` | Clear conversation history and start a fresh session |
| `quit` / `exit` | Exit the assistant |

---

## Models

All models are Q4\_K\_M quantised GGUFs from the `bartowski` collection on Hugging Face and are cached locally after the first download.

| Alias | Repo | Notes |
|---|---|---|
| `1b` | `bartowski/Llama-3.2-1B-Instruct-GGUF` | Fastest; fits easily in Intel Iris Xe iGPU shared memory |
| `3b` | `bartowski/Llama-3.2-3B-Instruct-GGUF` | Good balance of speed and quality — **default** |
| `8b` / `deepseek` | `bartowski/DeepSeek-R1-Distill-Llama-8B-GGUF` | Best quality; requires more VRAM/RAM |

GPU offloading is enabled by default (`n_gpu_layers=-1`). To force CPU-only inference, set `n_gpu_layers=0` in `cli_agent/cli.py`.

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