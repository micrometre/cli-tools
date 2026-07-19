# CLI Agent

An AI-powered command-line assistant that uses local LLM models to help with terminal tasks, execute shell commands, and manage project documentation.

## Features

- **AI Shell Assistant**: Interactive chat interface with local Llama model
- **Command Execution**: AI can automatically run shell commands when needed
- **Directory Analysis**: Automatically analyzes current directory structure
- **README Management**: AI-powered README generation and updates
- **Local Processing**: Runs entirely on your machine with no external API calls

## Getting Started

### Prerequisites

- Python 3.12
- Virtual environment support

### Installation

1. Clone the repository:
```bash
git clone https://github.com/ubuntu/cli-agent.git
cd cli-agent
```

2. Run the setup script:
```bash
./setup.sh
```

This will:
- Create a Python virtual environment in `.venv/`
- Install required dependencies (llama-cpp, huggingface-hub, etc.)
- Download the Llama 3.2 3B model (quantized)

### Usage

#### Start the AI Shell Assistant

```bash
source .venv/bin/activate
python cli_tools.py
```

Once started, you can:
- Ask questions about your project
- Request command execution (AI will wrap commands in ```bash blocks)
- Type `/readme` to analyze and update the README.md file
- Type `quit` or `exit` to close

#### Example Interactions

```
You: What files are in this directory?
AI: I'll check that for you.

```bash
ls -la
```

You: /readme
AI: [Analyzes current README and suggests improvements]
```

## Tools

### cli_tools.py

Main AI shell assistant with the following capabilities:
- Interactive chat with Llama 3.2 3B model
- Automatic shell command execution
- Directory analysis at startup
- README.md analysis and updates

### hello_loop.sh

A benchmark script that prints "Hello, World!" 100 times with timing information.

Usage: `./hello_loop.sh`

### setup.sh

Automated setup script for the project environment.

Usage: `./setup.sh`

### Makefile

Provides targets for llama-server operations:
- `make start-server` - Start LLaMA server on port 8080
- `make list-files` - List files via API
- `make analyze-files` - Analyze files with LLaMA

## Scripts

### scripts/install-llama-global.sh

Script to install llama-cpp globally on the system.

## Model Information

- **Model**: Llama-3.2-3B-Instruct (quantized)
- **Quantization**: Q4_K_M
- **Context Window**: 2048 tokens
- **Source**: Hugging Face (bartowski/Llama-3.2-3B-Instruct-GGUF)

## Contributing

Pull requests are welcome. Please open an issue before submitting a pull request.

## License

This project is licensed under the MIT License.

* [Your Name](https://github.com/your-username)