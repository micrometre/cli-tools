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
git clone https://github.com/micrometre/cli-agent.git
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

## License

This project is licensed under the MIT License.

* [Your Name](https://github.com/your-username)