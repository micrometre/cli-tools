from huggingface_hub import hf_hub_download
import subprocess
import atexit
import signal
import socket
import time
import json
import re
import os
import sys
import urllib.request
import urllib.error


# ------------------------------------------------------------------ #
# llama-server subprocess backend                                      #
# The Python llama_cpp wheel has an upstream bug where llama_decode   #
# returns -3 (GGML_ABORT) when the OpenVINO ggml backend is active.  #
# Workaround: spawn llama-server (compiled with OpenVINO support) as  #
# a subprocess and talk to its OpenAI-compatible HTTP API.            #
# ------------------------------------------------------------------ #

_server_proc: "subprocess.Popen | None" = None
_server_port: int = 0


def _free_port() -> int:
    """Return an unused TCP port on localhost."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _start_server(model_path: str, device: str, n_ctx: int = 4096) -> int:
    """Launch llama-server and return the port it is listening on."""
    global _server_proc, _server_port
    port = _free_port()
    cmd = [
        "llama-server",
        "--model", model_path,
        "--device", device,
        "--ctx-size", str(n_ctx),
        "--port", str(port),
        "--host", "127.0.0.1",
        "--no-mmap",
        "--log-disable",
    ]
    _server_proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    _server_port = port

    # Register cleanup so the server is killed on exit
    atexit.register(_stop_server)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

    # Wait for the server to become ready (up to 60 s)
    deadline = time.time() + 60
    url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1) as r:
                if r.status == 200:
                    return port
        except Exception:
            pass
        if _server_proc.poll() is not None:
            raise RuntimeError("llama-server exited prematurely")
        time.sleep(0.5)

    raise RuntimeError("llama-server did not become ready in time")


def _stop_server() -> None:
    global _server_proc
    if _server_proc and _server_proc.poll() is None:
        _server_proc.terminate()
        try:
            _server_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _server_proc.kill()
        _server_proc = None


def _chat(messages: list, port: int, max_tokens: int = 1024) -> str:
    """Send a chat-completion request and return the assistant's reply text."""
    payload = json.dumps({
        "model": "llama",
        "messages": messages,
        "max_tokens": max_tokens,
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        body = json.loads(r.read())
    return body["choices"][0]["message"]["content"]


def _truncate_messages(messages: list, max_tokens: int = 3000) -> list:
    """Truncate conversation history to stay within context window."""
    if len(messages) <= 2:  # Only system message, no truncation needed
        return messages

    # Keep system message and last few exchanges
    # Approximate: 1 token ≈ 4 characters, so 3000 tokens ≈ 12000 chars
    total_chars = sum(len(msg.get("content", "")) for msg in messages)

    if total_chars < 12000:  # Safe margin
        return messages

    # Keep system message + last 6 exchanges (12 messages max)
    truncated = [messages[0]]  # Keep system message
    for msg in messages[-12:]:  # Keep last 6 exchanges
        truncated.append(msg)

    return truncated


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
    # ------------------------------------------------------------------ #
    # OpenVINO acceleration via llama-server subprocess                   #
    # The server binary was compiled with --device OPENVINO0 support.    #
    # Supported values: GPU (default), CPU, NPU                           #
    # Override: GGML_OPENVINO_DEVICE=CPU cli-agent                       #
    # ------------------------------------------------------------------ #
    openvino_device = os.environ.get("GGML_OPENVINO_DEVICE", "GPU")
    # Map env value to the device token llama-server --device expects
    device_map = {"GPU": "OPENVINO0", "CPU": "OPENVINO0", "NPU": "OPENVINO0"}
    # For CPU we still use OpenVINO backend but let the env var propagate
    os.environ["GGML_OPENVINO_DEVICE"] = openvino_device
    server_device = "OPENVINO0"  # single OpenVINO device on this machine

    # Download the model from Hugging Face
    model_path = hf_hub_download(
        repo_id="bartowski/Llama-3.2-3B-Instruct-GGUF",
        filename="Llama-3.2-3B-Instruct-Q4_K_M.gguf"
    )

    print(f"🔷 OpenVINO device: {openvino_device} → {server_device}  "
          f"(override with GGML_OPENVINO_DEVICE=CPU|GPU|NPU)")
    print("⏳ Starting llama-server with OpenVINO GPU backend...")

    port = _start_server(model_path, device=server_device, n_ctx=4096)
    print(f"✅ llama-server ready on port {port}")

    # Analyze current directory (excluding .venv)
    try:
        dir_result = subprocess.run(
            "find . -not -path '*/.venv/*' -not -path '*/.git/*' -type f | sort | head -100",
            shell=True, capture_output=True, text=True
        )
        current_dir_info = f"Project file listing (excluding .venv and .git):\n{dir_result.stdout}"
    except Exception as e:
        current_dir_info = f"Could not analyze current directory: {e}"

    # Initialize messages
    messages = [
        {"role": "system", "content": (
            "You are a helpful terminal assistant. Answer user questions directly and concisely. "
            "When you need to run a shell command, wrap it in ```bash code blocks and the output "
            "will be shown to you. Do NOT suggest or mention README commands unless the user "
            f"explicitly asks about README or documentation.\n\n{current_dir_info}"
        )}
    ]

    # ------------------------------------------------------------------ #
    # CLI argument handling                                               #
    # ------------------------------------------------------------------ #
    if len(sys.argv) > 1:
        if sys.argv[1] == "--readme":
            readme_path = "README.md"

            if not os.path.exists(readme_path):
                print("⚠️  README.md not found. Creating a new one...")
                with open(readme_path, "w") as f:
                    f.write("# Project Name\n\nProject description goes here.\n")
                print("✅ Created empty README.md")

            with open(readme_path, "r") as f:
                readme_content = f.read()
            print(f"--- Current README.md ---\n{readme_content}\n--- End of README.md ---")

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
            messages = _truncate_messages(messages)

            answer = _chat(messages, port)
            print(f"AI: {answer}")

            new_readme = _extract_markdown(answer)
            if new_readme:
                with open(readme_path, "w") as f:
                    f.write(new_readme)
                print(f"\n✅ README.md has been updated!")
                print(f"📝 Wrote {len(new_readme)} characters to README.md")
            else:
                print("\n⚠️  No markdown code block found in response. README not updated.")
                print(f"🔍 Raw response length: {len(answer)} characters")
            sys.exit(0)

        elif sys.argv[1] == "--run":
            if len(sys.argv) < 3:
                print("\n⚠️  Please specify a script to run. Usage: cli-agent --run <script>")
                sys.exit(1)
            script_name = sys.argv[2]
            if os.path.exists(script_name):
                print(f"--- Running {script_name} ---")
                try:
                    result = subprocess.run(script_name, shell=True, capture_output=True, text=True)
                    if result.stdout:
                        print(f"Output:\n{result.stdout}")
                    if result.stderr:
                        print(f"Error:\n{result.stderr}")
                    print(f"--- Exit code: {result.returncode} ---")
                except Exception as e:
                    print(f"Error running script: {e}")
            else:
                print(f"\n⚠️  Script '{script_name}' not found in current directory.")
            sys.exit(0)

        elif sys.argv[1] == "--debug":
            if len(sys.argv) < 3:
                print("\n⚠️  Please specify a script to debug. Usage: cli-agent --debug <script>")
                sys.exit(1)
            script_name = sys.argv[2]
            if os.path.exists(script_name):
                print(f"--- Debugging {script_name} (with bash -x) ---")
                try:
                    result = subprocess.run(f"bash -x {script_name}", shell=True, capture_output=True, text=True)
                    if result.stdout:
                        print(f"Output:\n{result.stdout}")
                    if result.stderr:
                        print(f"Debug Trace:\n{result.stderr}")
                    print(f"--- Exit code: {result.returncode} ---")
                except Exception as e:
                    print(f"Error debugging script: {e}")
            else:
                print(f"\n⚠️  Script '{script_name}' not found in current directory.")
            sys.exit(0)

        elif sys.argv[1] == "--summarise":
            if len(sys.argv) < 3:
                if not sys.stdin.isatty():
                    raw_input = sys.stdin.read()
                else:
                    print("\n⚠️  Please provide text or a file path to summarise.")
                    print("Usage: cli-agent --summarise <text or file>")
                    print("       echo 'some text' | cli-agent --summarise")
                    sys.exit(1)
            else:
                raw_input = " ".join(sys.argv[2:])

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
                print("--- Summarising provided text ---")

            prompt = (
                "Summarise the following content concisely. "
                "Use clear bullet points highlighting the key points, main ideas, and any "
                "important details. Keep the summary brief but complete.\n\n"
                f"{content_to_summarise}"
            )
            messages.append({"role": "user", "content": prompt})
            messages = _truncate_messages(messages)

            answer = _chat(messages, port)
            print(f"\nSummary:\n{answer}")
            sys.exit(0)

        else:
            print(f"\n⚠️  Unknown argument: {sys.argv[1]}")
            print("Usage: cli-agent [--readme] [--run <script>] [--debug <script>] [--summarise <text or file>]")
            sys.exit(1)

    # ------------------------------------------------------------------ #
    # Interactive chat loop                                               #
    # ------------------------------------------------------------------ #
    print("--- AI Shell Assistant Initialized (type 'quit' to exit) ---")
    print("--- The AI can execute shell commands automatically ---")
    print("--- Use '/readme' to read and update README.md ---")
    print("--- Use '/run <script>' to execute a script and display output ---")
    print("--- Use '/debug <script>' to execute a script with debugging enabled ---")
    print("--- Use '/summarise <text or file>' to get an AI summary of any input ---")
    print("--- Use '/chat' to start a fresh chat session (clears conversation history) ---")
    print(f"\n{current_dir_info}")

    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in ["quit", "exit"]:
            break

        # /chat — fresh session
        if user_input.strip() == "/chat":
            messages = [
                {"role": "system", "content": (
                    "You are a helpful terminal assistant. Answer user questions directly and concisely. "
                    "When you need to run a shell command, wrap it in ```bash code blocks and the output "
                    "will be shown to you. Do NOT suggest or mention README commands unless the user "
                    f"explicitly asks about README or documentation.\n\n{current_dir_info}"
                )}
            ]
            print("\n✅ Started fresh chat session. Conversation history cleared.")
            continue

        # /readme
        if user_input.strip() == "/readme":
            readme_path = "README.md"
            if not os.path.exists(readme_path):
                print("\n⚠️  README.md not found. Creating a new one...")
                with open(readme_path, "w") as f:
                    f.write("# Project Name\n\nProject description goes here.\n")
                print("✅ Created empty README.md")
            with open(readme_path, "r") as f:
                readme_content = f.read()
            print(f"\n--- Current README.md ---\n{readme_content}\n--- End of README.md ---")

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
            messages = _truncate_messages(messages)

            answer = _chat(messages, port)
            print(f"AI: {answer}")
            messages.append({"role": "assistant", "content": answer})

            new_readme = _extract_markdown(answer)
            if new_readme:
                with open(readme_path, "w") as f:
                    f.write(new_readme)
                print("\n✅ README.md has been updated!")
                print(f"📝 Wrote {len(new_readme)} characters to README.md")
            else:
                print("\n⚠️  No markdown code block found in response. README not updated.")
                print(f"🔍 Raw response length: {len(answer)} characters")
            continue

        # /run <script>
        if user_input.strip().startswith("/run "):
            script_name = user_input.strip()[5:].strip()
            if not script_name:
                print("\n⚠️  Please specify a script to run. Usage: /run <script>")
                continue
            if os.path.exists(script_name):
                print(f"\n--- Running {script_name} ---")
                try:
                    result = subprocess.run(script_name, shell=True, capture_output=True, text=True)
                    if result.stdout:
                        print(f"Output:\n{result.stdout}")
                    if result.stderr:
                        print(f"Error:\n{result.stderr}")
                    print(f"--- Exit code: {result.returncode} ---")
                except Exception as e:
                    print(f"Error running script: {e}")
            else:
                print(f"\n⚠️  Script '{script_name}' not found in current directory.")
            continue

        # /debug <script>
        if user_input.strip().startswith("/debug "):
            script_name = user_input.strip()[7:].strip()
            if not script_name:
                print("\n⚠️  Please specify a script to debug. Usage: /debug <script>")
                continue
            if os.path.exists(script_name):
                print(f"\n--- Debugging {script_name} (with bash -x) ---")
                try:
                    result = subprocess.run(f"bash -x {script_name}", shell=True, capture_output=True, text=True)
                    if result.stdout:
                        print(f"Output:\n{result.stdout}")
                    if result.stderr:
                        print(f"Debug Trace:\n{result.stderr}")
                    print(f"--- Exit code: {result.returncode} ---")
                except Exception as e:
                    print(f"Error debugging script: {e}")
            else:
                print(f"\n⚠️  Script '{script_name}' not found in current directory.")
            continue

        # /summarise <text or file>
        if user_input.strip().startswith("/summarise "):
            raw_input = user_input.strip()[11:].strip()
            if not raw_input:
                print("\n⚠️  Please provide text or a file path. Usage: /summarise <text or file>")
                continue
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
                print("\n--- Summarising provided text ---")

            prompt = (
                "Summarise the following content concisely. "
                "Use clear bullet points highlighting the key points, main ideas, and any "
                "important details. Keep the summary brief but complete.\n\n"
                f"{content_to_summarise}"
            )
            messages.append({"role": "user", "content": prompt})
            messages = _truncate_messages(messages)

            answer = _chat(messages, port)
            print(f"\nSummary:\n{answer}")
            messages.append({"role": "assistant", "content": answer})
            continue

        # Regular chat
        messages.append({"role": "user", "content": user_input})
        messages = _truncate_messages(messages)

        answer = _chat(messages, port)
        print(f"AI: {answer}")
        messages.append({"role": "assistant", "content": answer})

        # Execute any bash blocks the AI returned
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
                messages.append({
                    "role": "system",
                    "content": (
                        f"Command '{command}' executed. "
                        f"Output: {result.stdout}. "
                        f"Error: {result.stderr if result.stderr else 'None'}"
                    ),
                })
            except Exception as e:
                print(f"Error executing command: {e}")
                messages.append({
                    "role": "system",
                    "content": f"Command '{command}' failed with error: {e}",
                })


if __name__ == "__main__":
    main()
