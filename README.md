# CLI Agent

An AI-powered command-line assistant written entirely in **bash**. It uses `llama-cli` (from [llama.cpp](https://github.com/ggerganov/llama.cpp)) to run a local LLM for terminal tasks, log analysis, file summarisation, and project documentation — entirely offline, no API keys required.

Analysis always runs **locally on your machine** — including when targeting remote hosts via `--remote`.

---

## Quick Examples

```bash
# --- 1B model: fastest, great for quick questions ---
bash cli.sh --model 1b --chat "what is the difference between apt and apt-get?"
bash cli.sh --model 1b --summarise README.md

# --- 3B model (default): best balance of speed and quality ---
bash cli.sh --journalctl ssh                      # analyse SSH journal
bash cli.sh --logs /var/log/syslog                # analyse syslog
bash cli.sh --summarise README.md                 # summarise a file
cat CHANGELOG.md | bash cli.sh --summarise        # summarise piped input
bash cli.sh --chat "how do I list open ports?"
bash cli.sh --readme                              # regenerate this README

# --- 8B model: best quality, deeper reasoning ---
bash cli.sh --model 8b --journalctl nginx --lines 100
bash cli.sh --model 8b --logs /var/log/auth.log
bash cli.sh --model deepseek --journalctl kernel --lines 100 --boot

# --- Remote hosts — no installation needed on the remote ---
bash cli.sh --remote user@host --journalctl nginx --lines 100
bash cli.sh --remote user@host --logs /var/log/auth.log
bash cli.sh --remote user@host --journalctl ssh --errors --boot
bash cli.sh --model 8b --remote user@host --logs /var/log/syslog
```

---

## Features

- **Zero Python dependency** — pure bash + `llama-cli`, nothing else needed
- **Interactive chat** — native `llama-cli` conversation mode with built-in history
- **One-shot chat** (`--chat`) — fire a single question and get an instant reply
- **Log file analyser** (`--logs`) — structured AI insights: errors, warnings, activity summary, recommendations
- **systemd journal analyser** (`--journalctl`) — analyse any unit's journal output with AI
- **Text/file summariser** (`--summarise`) — condenses any text or file into bullet-point summaries; accepts stdin
- **README generator** (`--readme`) — reads your project files and rewrites `README.md` with accurate content
- **Model selector** (`--model`) — switch between 1B, 3B, 8B, or DeepSeek models at runtime, with any command
- **Remote host support** (`--remote user@host`) — fetch logs or journal from any SSH-accessible host; LLM runs locally, nothing installed remotely
- **Automatic HF model cache** — models are downloaded from Hugging Face on first use and cached locally by `llama-cli`

---

## Requirements

- [`llama-cli`](https://github.com/ggerganov/llama.cpp) — installed and available in `$PATH`
- `journalctl` — standard on Debian/Ubuntu with systemd (only needed for `--journalctl`)
- `bc`, `grep`, `awk`, `mktemp` — standard POSIX utilities (present on any Linux system)

Models are downloaded automatically from Hugging Face on first run via `llama-cli`'s built-in `--hf-repo` / `--hf-file` flags.

---

## Installation

```bash
# 1. Clone the repo
git clone https://github.com/micrometre/cli-tools
cd cli-tools

# 2. (Optional) Install llama-cli if not already available
#    See: https://github.com/ggerganov/llama.cpp#build
#    Or use the helper script:
bash scripts/install-llama-global.sh
```

### Install to `~/.local/bin/` *(recommended)*

```bash
bash install.sh
```

This copies `cli.sh` to `~/.local/bin/cli-agent`, makes it executable, and
checks that `~/.local/bin` is on your `PATH`. If it isn't, the script will
print the exact line to add to your `~/.bashrc`.

```bash
cli-agent --chat "hello"
```

**Options:**

| Flag | Description |
|---|---|
| *(none)* | Install as `cli-agent` (default) |
| `--name <cmd>` | Install under a custom command name, e.g. `--name ai` |
| `--uninstall` | Remove the installed command |

```bash
bash install.sh --name ai        # install as 'ai'
bash install.sh --uninstall      # remove cli-agent
```

### Run directly without installing

```bash
bash cli.sh --chat "hello"
```

---

## Commands

### `--remote` — analyse a remote host *(global flag, works with `--logs` and `--journalctl`)*

```bash
bash cli.sh --remote user@host [command ...]
```

Fetches log data from the remote host over SSH and runs the full AI analysis locally. The remote host only needs `journalctl` / standard log files — no `llama-cli` or any other dependency required there.

> **Prerequisite:** SSH key authentication must be configured for the target host (`ssh-copy-id user@host`). Password prompts are not supported.

```bash
bash cli.sh --remote user@host --journalctl nginx --lines 100
bash cli.sh --remote user@host --logs /var/log/auth.log
bash cli.sh --remote user@host --journalctl ssh --errors --boot
bash cli.sh --model 8b --remote user@host --logs /var/log/syslog
```

---

### `--model` — select a model *(global flag, works with any command)*

```bash
bash cli.sh --model <alias> [command ...]
```

| Alias | Model | Approx. Size |
|---|---|---|
| `1b` | Llama-3.2-1B-Instruct Q4\_K\_M | ~800 MB |
| `3b` *(default)* | Llama-3.2-3B-Instruct Q4\_K\_M | ~2 GB |
| `8b` | Meta-Llama-3.1-8B-Instruct Q4\_K\_M | ~5 GB |
| `deepseek` | DeepSeek-R1-Distill-Llama-8B Q4\_K\_M | ~5 GB |

```bash
bash cli.sh --model 1b --journalctl ssh
bash cli.sh --model deepseek --logs /var/log/syslog
bash cli.sh --model 8b          # interactive chat with 8B model
```

---

### `--journalctl` — analyse systemd journal logs

```bash
bash cli.sh --journalctl [unit] [--lines N] [--boot]
```

| Option | Default | Description |
|---|---|---|
| `unit` | *(all)* | systemd unit name, e.g. `ssh`, `nginx`, `NetworkManager` |
| `--lines N` | `200` | Number of most-recent lines to fetch |
| `--boot` | off | Limit to entries from the current boot only |
| `--errors` | off | Show only error-level entries (priority ≤3: emerg/alert/crit/err) |

```bash
bash cli.sh --journalctl ssh
bash cli.sh --journalctl nginx --lines 100
bash cli.sh --journalctl kernel --boot
bash cli.sh --model 8b --journalctl sshd --lines 50 --boot

# Show only errors and above (emerg/alert/crit/err) — AI explains root cause + fix
bash cli.sh --journalctl --errors                      # all services, errors only
bash cli.sh --journalctl ssh --errors                  # SSH errors only
bash cli.sh --journalctl kernel --errors --boot        # kernel errors this boot
bash cli.sh --model 8b --journalctl nginx --errors     # deep analysis with 8B model
```

AI response is structured into four sections:
- 🔴 **Errors & Critical Issues**
- ⚠️ **Warnings**
- 📊 **Activity Summary**
- 💡 **Recommendations**

---

### `--logs` — analyse a log file

```bash
bash cli.sh --logs [/path/to/logfile]
```

Defaults to `/var/log/syslog` if no path is given. Reads the most recent lines and produces the same four-section analysis as `--journalctl`.

```bash
bash cli.sh --logs
bash cli.sh --logs /var/log/auth.log
bash cli.sh --logs /var/log/kern.log
sudo bash cli.sh --logs /var/log/syslog     # if permission denied
```

---

### `--chat` — one-shot question

```bash
bash cli.sh --chat "<message>"
```

```bash
bash cli.sh --chat "what services are running on port 80?"
bash cli.sh --model 1b --chat "explain what a Makefile does"
```

---

### `--summarise` — summarise text or a file

```bash
bash cli.sh --summarise <text or file>
echo "..." | bash cli.sh --summarise
```

```bash
bash cli.sh --summarise README.md
bash cli.sh --summarise "the quick brown fox..."
cat /var/log/dpkg.log | bash cli.sh --summarise
```

---

### `--readme` — regenerate README.md

```bash
bash cli.sh --readme
```

Reads key project files (`pyproject.toml`, `Makefile`, `requirements.txt`, source files, etc.) and rewrites `README.md` with accurate, up-to-date content.

---

### Interactive mode *(no arguments)*

```bash
bash cli.sh
```

Launches `llama-cli` in conversation mode — full multi-turn chat with history maintained internally. Press `Ctrl+C` to quit.

> **Tip:** For log analysis and summarisation inside an interactive session, exit and use the dedicated CLI flags — they produce cleaner, structured output.

---

## Models

All models are Q4\_K\_M quantised GGUFs from the `bartowski` collection on Hugging Face, downloaded and cached automatically on first use.

| Alias | HuggingFace Repo | Notes |
|---|---|---|
| `1b` | `bartowski/Llama-3.2-1B-Instruct-GGUF` | Fastest; ideal for quick questions |
| `3b` | `bartowski/Llama-3.2-3B-Instruct-GGUF` | Best balance of speed and quality — **default** |
| `8b` | `bartowski/Meta-Llama-3.1-8B-Instruct-GGUF` | Higher quality, more VRAM/RAM required |
| `deepseek` | `bartowski/DeepSeek-R1-Distill-Llama-8B-GGUF` | Deep reasoning variant |

---

## Project Structure

```
cli-tools/
├── cli.sh                          # Main CLI agent (pure bash)
├── install.sh                      # Install cli.sh to ~/.local/bin/
├── scripts/
│   └── install-llama-global.sh     # llama.cpp global install helper
├── Makefile                        # make start-server (llama-server on :8080)
└── README.md
```

---

## Makefile

```bash
make start-server   # start llama-server on port 8080 (for other tools / API access)
```