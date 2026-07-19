# CLI Agent

AI-powered command-line assistant that uses local LLM models to help with terminal tasks, execute shell commands, and manage project documentation.

## Overview

```bash
# Run the hello_loop.sh script and provide AI assistance during execution
cli-agent --run scripts/hello_loop.sh 

# Run the hello_loop.sh script in debug mode
cli-agent --debug scripts/hello_loop.sh

# Update the README.md file
cli-agent --readme README.md

```




## Prerequisites

Before installing the CLI agent, ensure you have the following installed:

- Python 3.12 or higher
- pip (Python package installer)
- pipx (for global installation)




## Installation

### Option 1: Global Installation

Install the project globally using pip:

```bash
pip install .
```

Or use pipx for isolated installation:

```bash
pipx install .
```

### Option 2: Virtual Environment Installation

#### Automated Setup

Run the setup script to create a virtual environment and install dependencies:

```bash
./setup.sh
```

#### Manual Setup

Create and activate a virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Install the project in development mode:

```bash
pip install -e .
```

## Running the App

### After Global Installation

Run the CLI agent directly:

```bash
cli-agent
```

### After Virtual Environment Installation

Activate the virtual environment first:

```bash
source .venv/bin/activate
cli-agent
```

## CLI Commands

- `analyze`: Analyzes project directory structure
- `readme`: Updates README content
- `help`: Displays help message

## Dependencies

- `llama-cpp-python`: Local LLM model
- `huggingface-hub`: Hugging Face API
- `shell-gpt`: Shell command execution
- `click`: CLI command handling

## Project Structure

- `cli_agent/`: CLI agent code
- `scripts/`: CLI scripts
- `setup.sh`: Automated setup script
- `pyproject.toml`: Project configuration
