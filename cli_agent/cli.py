from llama_cpp import Llama
from huggingface_hub import hf_hub_download
import subprocess
import re
import os
import sys


def _truncate_messages(messages: list, max_tokens: int = 3000) -> list:
    """Truncate conversation history to stay within context window."""
    if len(messages) <= 2:  # Only system message, no truncation needed
        return messages
    
    # Keep system message and last few exchanges
    # Approximate: 1 token ≈ 4 characters, so 3000 tokens ≈ 12000 chars
    total_chars = sum(len(msg.get('content', '')) for msg in messages)
    
    if total_chars < 12000:  # Safe margin
        return messages
    
    # Keep system message + last 6 exchanges (12 messages max)
    truncated = [messages[0]]  # Keep system message
    for msg in messages[-12:]:  # Keep last 6 exchanges
        truncated.append(msg)
    
    return truncated


def _truncate_content(text: str, max_chars: int = 7000) -> tuple[str, bool]:
    """Truncate content to fit within the model's context window.
    
    Returns (truncated_text, was_truncated).
    max_chars ≈ 2500 tokens, leaving headroom for prompt boilerplate and response.
    """
    if len(text) <= max_chars:
        return text, False
    # Keep the tail of the content — most recent lines are most useful for logs
    truncated = text[-max_chars:]
    # Don't cut mid-line
    newline_pos = truncated.find('\n')
    if newline_pos > 0:
        truncated = truncated[newline_pos + 1:]
    return truncated, True


def _read_log_tail(filepath: str, max_lines: int = 300) -> tuple[str, int]:
    """Read the last max_lines lines from a log file.
    
    Returns (content, total_line_count).
    """
    with open(filepath, 'r', errors='replace') as f:
        lines = f.readlines()
    total = len(lines)
    tail = lines[-max_lines:]
    return ''.join(tail), total


def _gather_project_context() -> str:
    """Read key project files and return them as a formatted context string."""
    context_parts = []

    # Ordered list of high-value files to read
    priority_files = [
        "pyproject.toml",
        "setup.py",
        "setup.cfg",
        "requirements.txt",
        "requirements-dev.txt",
        "Makefile",
        "setup.sh",
    ]

    for fname in priority_files:
        if os.path.exists(fname):
            try:
                with open(fname, "r") as f:
                    content = f.read(2000)  # cap at ~2 KB per config file
                context_parts.append(f"=== {fname} ===\n{content}")
            except Exception as e:
                context_parts.append(f"=== {fname} === (could not read: {e})")

    # Also read Python source files (up to 60 lines each, up to 4 files)
    try:
        py_files_result = subprocess.run(
            "find . -not -path '*/.venv/*' -not -path '*/.git/*' -name '*.py' | sort | head -10",
            shell=True, capture_output=True, text=True
        )
        py_files = [p.strip() for p in py_files_result.stdout.splitlines() if p.strip()]
        for py_file in py_files[:4]:
            try:
                with open(py_file, "r") as f:
                    lines = f.readlines()
                snippet = "".join(lines[:60])
                context_parts.append(f"=== {py_file} (first {min(60, len(lines))} lines) ===\n{snippet}")
            except Exception:
                pass
    except Exception:
        pass

    if context_parts:
        return "Key project files for context:\n\n" + "\n\n".join(context_parts)
    return "No additional project files could be read."


def _extract_markdown(response_text: str) -> str:
    """
    Extract the first ```markdown block from an AI response.
    Falls back to any fenced block whose content looks like markdown
    (starts with a heading or list), rather than blindly grabbing any block.
    Returns an empty string if nothing suitable is found.
    """
    # Preferred: explicit ```markdown block
    match = re.search(r'```markdown\n(.*?)```', response_text, re.DOTALL)
    if match:
        return match.group(1).strip()

    # Fallback: first fenced block that starts with a markdown heading or list
    for m in re.finditer(r'```[a-z]*\n(.*?)```', response_text, re.DOTALL):
        content = m.group(1).strip()
        if re.match(r'^#{1,6} |^\*|^-|^\d+\.', content):
            return content

    return ""


def main():
    # Download the model from Hugging Face
    model_path = hf_hub_download(
        repo_id="bartowski/Llama-3.2-3B-Instruct-GGUF",
        filename="Llama-3.2-3B-Instruct-Q4_K_M.gguf"
    )

    # 1. Load the model with OpenVINO backend
    llm = Llama(
        model_path=model_path,
        n_ctx=4096,   # Context window size
        n_gpu_layers=-1, # Use -1 to offload all layers to GPU if available
        verbose=False,
        n_batch=512,  # Batch size for prompt processing
    )

    # Analyze current directory (excluding .venv)
    try:
        dir_result = subprocess.run("find . -not -path '*/.venv/*' -not -path '*/.git/*' -type f | sort | head -100", shell=True, capture_output=True, text=True)
        current_dir_info = f"Project file listing (excluding .venv and .git):\n{dir_result.stdout}"
    except Exception as e:
        current_dir_info = f"Could not analyze current directory: {e}"

    # Initialize messages
    messages = [
        {"role": "system", "content": f"You are a helpful terminal assistant. Answer user questions directly and concisely. When you need to run a shell command, wrap it in ```bash code blocks and the output will be shown to you. Do NOT suggest or mention README commands unless the user explicitly asks about README or documentation.\n\n{current_dir_info}"}
    ]

    # Handle command-line arguments
    if len(sys.argv) > 1:
        if sys.argv[1] == "--readme":
            readme_path = "README.md"
            
            # Create README if it doesn't exist
            if not os.path.exists(readme_path):
                print(f"⚠️  README.md not found. Creating a new one...")
                with open(readme_path, 'w') as f:
                    f.write("# Project Name\n\nProject description goes here.\n")
                print(f"✅ Created empty README.md")
            
            with open(readme_path, 'r') as f:
                readme_content = f.read()
            print(f"--- Current README.md ---\n{readme_content}\n--- End of README.md ---")
            
            # Gather key project files to give the AI real context
            project_context = _gather_project_context()
            
            prompt = (
                f"Here is the current README.md:\n\n{readme_content}\n\n"
                f"{project_context}\n\n"
                "Rewrite the README.md completely so it accurately describes this project. "
                "Include: project name, description, features, installation steps, usage examples, "
                "available CLI commands, dependencies, and any other relevant sections. "
                "Output ONLY the finished README content inside a single ```markdown code block. "
                "Do not add any commentary outside the code block."
            )
            messages.append({"role": "user", "content": prompt})
            
            # Truncate messages to stay within context window
            messages = _truncate_messages(messages)
            
            response = llm.create_chat_completion(messages=messages)
            answer = response["choices"][0]["message"]["content"]
            print(f"AI: {answer}")
            
            new_readme = _extract_markdown(answer)
            if new_readme:
                with open(readme_path, 'w') as f:
                    f.write(new_readme)
                print(f"\n✅ README.md has been updated!")
                print(f"📝 Wrote {len(new_readme)} characters to README.md")
            else:
                print(f"\n⚠️  No markdown code block found in response. README not updated.")
                print(f"🔍 Raw response length: {len(answer)} characters")
            sys.exit(0)
        
        elif sys.argv[1] == "--chat":
            if len(sys.argv) < 3:
                print(f"\n⚠️  Please provide a message. Usage: cli-agent --chat <message>")
                sys.exit(1)
            user_message = " ".join(sys.argv[2:])
            messages.append({"role": "user", "content": user_message})
            messages = _truncate_messages(messages)
            response = llm.create_chat_completion(messages=messages)
            answer = response["choices"][0]["message"]["content"]
            print(answer)
            sys.exit(0)

        elif sys.argv[1] == "--summarise":
            # Use a lean system message — no directory listing needed for summarisation
            messages[0] = {"role": "system", "content": "You are a helpful assistant. Summarise content clearly and concisely."}

            if len(sys.argv) < 3:
                # Check if text is being piped via stdin
                if not sys.stdin.isatty():
                    raw_input = sys.stdin.read()
                else:
                    print("\n⚠️  Please provide text or a file path to summarise.")
                    print("Usage: cli-agent --summarise <text or file>")
                    print("       echo 'some text' | cli-agent --summarise")
                    sys.exit(1)
            else:
                raw_input = " ".join(sys.argv[2:])
            
            # If the argument looks like an existing file, read it
            if os.path.exists(raw_input.strip()):
                try:
                    with open(raw_input.strip(), "r") as f:
                        content_to_summarise = f.read()
                    print(f"--- Summarising file: {raw_input.strip()} ---")
                except Exception as e:
                    print(f"⚠️  Could not read file '{raw_input.strip()}': {e}")
                    sys.exit(1)
            else:
                content_to_summarise = raw_input
                print(f"--- Summarising provided text ---")
            
            # Truncate content to fit context window before building prompt
            content_to_summarise, was_truncated = _truncate_content(content_to_summarise)
            if was_truncated:
                print(f"⚠️  Input was very large; summarising the final portion only.")
            
            prompt = (
                "Summarise the following content concisely. "
                "Use clear bullet points highlighting the key points, main ideas, and any "
                "important details. Keep the summary brief but complete.\n\n"
                f"{content_to_summarise}"
            )
            messages.append({"role": "user", "content": prompt})
            messages = _truncate_messages(messages)
            
            response = llm.create_chat_completion(messages=messages)
            answer = response["choices"][0]["message"]["content"]
            print(f"\nSummary:\n{answer}")
            sys.exit(0)
        
        elif sys.argv[1] == "--logs":
            # Use a lean system message — directory listing wastes tokens and is irrelevant here
            messages[0] = {"role": "system", "content": "You are a Linux system expert. Analyse log files and provide clear, actionable insights."}

            # Default to syslog; allow custom path as next argument
            log_file = sys.argv[2] if len(sys.argv) > 2 else "/var/log/syslog"
            
            if not os.path.exists(log_file):
                print(f"⚠️  Log file not found: {log_file}")
                print("Usage: cli-agent --logs [/path/to/logfile]")
                sys.exit(1)
            
            print(f"--- Analysing log file: {log_file} ---")
            try:
                content, total_lines = _read_log_tail(log_file, max_lines=300)
            except PermissionError:
                print(f"⚠️  Permission denied reading {log_file}. Try: sudo cli-agent --logs {log_file}")
                sys.exit(1)
            except Exception as e:
                print(f"⚠️  Could not read log file: {e}")
                sys.exit(1)
            
            content, was_truncated = _truncate_content(content)
            shown_lines = content.count('\n')
            if total_lines > 300 or was_truncated:
                print(f"📋 File has {total_lines} lines total; analysing the most recent ~{shown_lines} lines.")
            
            prompt = (
                f"Analyse the following log file excerpt from '{log_file}' and provide clear insights.\n"
                "Structure your response with these sections:\n"
                "🔴 ERRORS & CRITICAL ISSUES — list any error or critical log entries\n"
                "⚠️  WARNINGS — notable warnings that may need attention\n"
                "📊 ACTIVITY SUMMARY — what the system was doing (services, processes, events)\n"
                "💡 RECOMMENDATIONS — any actions worth taking based on what you see\n\n"
                f"Log excerpt:\n{content}"
            )
            messages.append({"role": "user", "content": prompt})
            messages = _truncate_messages(messages)
            
            response = llm.create_chat_completion(messages=messages)
            answer = response["choices"][0]["message"]["content"]
            print(f"\n{answer}")
            sys.exit(0)
        
        else:
            print(f"\n⚠️  Unknown argument: {sys.argv[1]}")
            print("Usage: cli-agent [--readme] [--chat <message>] [--summarise <text or file>] [--logs [logfile]]")
            sys.exit(1)

    print("--- AI Shell Assistant Initialized (type 'quit' to exit) ---")
    print("--- The AI can execute shell commands automatically ---")
    print("--- Use '/readme' to read and update README.md ---")
    print("--- Use '/summarise <text or file>' to get an AI summary of any input ---")
    print("--- Use '/logs [logfile]' to analyse a log file (default: /var/log/syslog) ---")
    print("--- Use '/chat' to start a fresh chat session (clears conversation history) ---")
    print(f"\n{current_dir_info}")

    # 2. Chat loop
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in ["quit", "exit"]:
            break
        
        # Handle /chat command (fresh session)
        if user_input.strip() == "/chat":
            messages = [
                {"role": "system", "content": f"You are a helpful terminal assistant. Answer user questions directly and concisely. When you need to run a shell command, wrap it in ```bash code blocks and the output will be shown to you. Do NOT suggest or mention README commands unless the user explicitly asks about README or documentation.\n\n{current_dir_info}"}
            ]
            print(f"\n✅ Started fresh chat session. Conversation history cleared.")
            continue
        
        # Handle /readme command
        if user_input.strip() == "/readme":
            readme_path = "README.md"
            
            # Create README if it doesn't exist
            if not os.path.exists(readme_path):
                print(f"\n⚠️  README.md not found. Creating a new one...")
                with open(readme_path, 'w') as f:
                    f.write("# Project Name\n\nProject description goes here.\n")
                print(f"✅ Created empty README.md")
            
            with open(readme_path, 'r') as f:
                readme_content = f.read()
            print(f"\n--- Current README.md ---\n{readme_content}\n--- End of README.md ---")
            
            # Gather key project files to give the AI real context
            project_context = _gather_project_context()
            
            prompt = (
                f"Here is the current README.md:\n\n{readme_content}\n\n"
                f"{project_context}\n\n"
                "Rewrite the README.md completely so it accurately describes this project. "
                "Include: project name, description, features, installation steps, usage examples, "
                "available CLI commands, dependencies, and any other relevant sections. "
                "Output ONLY the finished README content inside a single ```markdown code block. "
                "Do not add any commentary outside the code block."
            )
            messages.append({"role": "user", "content": prompt})
            
            # Truncate messages to stay within context window
            messages = _truncate_messages(messages)
            
            response = llm.create_chat_completion(messages=messages)
            answer = response["choices"][0]["message"]["content"]
            print(f"AI: {answer}")
            
            messages.append({"role": "assistant", "content": answer})
            
            new_readme = _extract_markdown(answer)
            if new_readme:
                with open(readme_path, 'w') as f:
                    f.write(new_readme)
                print(f"\n✅ README.md has been updated!")
                print(f"📝 Wrote {len(new_readme)} characters to README.md")
            else:
                print(f"\n⚠️  No markdown code block found in response. README not updated.")
                print(f"🔍 Raw response length: {len(answer)} characters")
            continue
        
        # Handle /summarise command
        if user_input.strip().startswith("/summarise "):
            raw_input = user_input.strip()[11:].strip()
            if not raw_input:
                print(f"\n⚠️  Please provide text or a file path. Usage: /summarise <text or file>")
                continue
            
            # If the argument looks like an existing file, read it
            if os.path.exists(raw_input):
                try:
                    with open(raw_input, "r") as f:
                        content_to_summarise = f.read()
                    print(f"\n--- Summarising file: {raw_input} ---")
                except Exception as e:
                    print(f"\n⚠️  Could not read file '{raw_input}': {e}")
                    continue
            else:
                content_to_summarise = raw_input
                print(f"\n--- Summarising provided text ---")
            
            content_to_summarise, was_truncated = _truncate_content(content_to_summarise)
            if was_truncated:
                print(f"⚠️  Input was very large; summarising the final portion only.")
            
            prompt = (
                "Summarise the following content concisely. "
                "Use clear bullet points highlighting the key points, main ideas, and any "
                "important details. Keep the summary brief but complete.\n\n"
                f"{content_to_summarise}"
            )
            messages.append({"role": "user", "content": prompt})
            messages = _truncate_messages(messages)
            
            response = llm.create_chat_completion(messages=messages)
            answer = response["choices"][0]["message"]["content"]
            print(f"\nSummary:\n{answer}")
            messages.append({"role": "assistant", "content": answer})
            continue
        
        # Handle /logs command
        if user_input.strip().startswith("/logs"):
            parts = user_input.strip().split(maxsplit=1)
            log_file = parts[1] if len(parts) > 1 else "/var/log/syslog"
            
            if not os.path.exists(log_file):
                print(f"\n⚠️  Log file not found: {log_file}")
                continue
            
            print(f"\n--- Analysing log file: {log_file} ---")
            try:
                content, total_lines = _read_log_tail(log_file, max_lines=300)
            except PermissionError:
                print(f"⚠️  Permission denied. Try running with sudo.")
                continue
            except Exception as e:
                print(f"⚠️  Could not read log file: {e}")
                continue
            
            content, was_truncated = _truncate_content(content)
            shown_lines = content.count('\n')
            if total_lines > 300 or was_truncated:
                print(f"📋 File has {total_lines} lines total; analysing the most recent ~{shown_lines} lines.")
            
            prompt = (
                f"Analyse the following log file excerpt from '{log_file}' and provide clear insights.\n"
                "Structure your response with these sections:\n"
                "🔴 ERRORS & CRITICAL ISSUES — list any error or critical log entries\n"
                "⚠️  WARNINGS — notable warnings that may need attention\n"
                "📊 ACTIVITY SUMMARY — what the system was doing (services, processes, events)\n"
                "💡 RECOMMENDATIONS — any actions worth taking based on what you see\n\n"
                f"Log excerpt:\n{content}"
            )
            messages.append({"role": "user", "content": prompt})
            messages = _truncate_messages(messages)
            
            response = llm.create_chat_completion(messages=messages)
            answer = response["choices"][0]["message"]["content"]
            print(f"\n{answer}")
            messages.append({"role": "assistant", "content": answer})
            continue
        
        # Add user message to conversation
        messages.append({"role": "user", "content": user_input})
        
        # Truncate messages to stay within context window
        messages = _truncate_messages(messages)
        
        # 3. Generate response
        response = llm.create_chat_completion(messages=messages)
        answer = response["choices"][0]["message"]["content"]
        print(f"AI: {answer}")
        
        # Add AI response to conversation
        messages.append({"role": "assistant", "content": answer})
        
        # Check for bash code blocks and execute commands
        bash_blocks = re.findall(r'```bash\n(.*?)\n```', answer, re.DOTALL)
        for command in bash_blocks:
            command = command.strip()
            print(f"\nExecuting: {command}")
            try:
                result = subprocess.run(command, shell=True, capture_output=True, text=True)
                if result.stdout:
                    print(f"Output:\n{result.stdout}")
                if result.stderr:
                    print(f"Error:\n{result.stderr}")
                # Add command output to conversation context
                messages.append({
                    "role": "system", 
                    "content": f"Command '{command}' executed. Output: {result.stdout}. Error: {result.stderr if result.stderr else 'None'}"
                })
            except Exception as e:
                print(f"Error executing command: {e}")
                messages.append({
                    "role": "system",
                    "content": f"Command '{command}' failed with error: {e}"
                })


if __name__ == "__main__":
    main()