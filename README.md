# CLI Agent
AI-powered command-line assistant that uses local LLM models to help with terminal tasks, execute shell commands, and manage project documentation.

## Features

*   Analyze directory structure and provide context for README updates
*   Execute shell commands automatically
*   Manage project documentation with LLaMA-powered chat completions
*   Provide short, concise answers to user queries

## Installation Steps

1.  Clone the repository: `git clone https://github.com/your-username/your-repo-name.git`
2.  Navigate to the project directory: `cd your-repo-name`
3.  Install dependencies: `pip install -r requirements.txt`
4.  Activate the virtual environment: `source .venv/bin/activate`
5.  Install the project globally: `pipx install . --force`

## Usage Examples

*   Run the project: `./cli_agent/cli.py`
*   Analyze the current directory: `./cli_agent/cli.py analyze`
*   Execute a shell command: `./cli_agent/cli.py execute_command "ls -l"`
*   Update the README: `./cli_agent/cli.py generate_readme`

## CLI Commands

*   `analyze`: Analyze the current directory and provide context for README updates
*   `execute_command`: Execute a shell command automatically
*   `generate_readme`: Generate an updated README based on the directory analysis and files present
*   `help`: Display this help message
*   `start-server`: Start the LLaMA server on port 8080

## Dependencies

*   `llama-cpp-python`: Local LLM model for chat completions
*   `huggingface-hub`: Hugging Face API for downloading models
*   `shell-gpt`: Shell command execution with LLaMA-powered chat completions
*   `click`: Command-line interface library
*   `setuptools`: Package installation and management library

## Project Structure

The project is structured into the following directories:

*   `cli_agent`: Contains the CLI agent code
*   `docs`: Contains project documentation
*   `scripts`: Contains script files for the project
*   `setup.sh`: Contains setup scripts for the project