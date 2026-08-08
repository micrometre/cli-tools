from llama_cpp import Llama
from huggingface_hub import hf_hub_download
import subprocess
import re
import os
import sys

# Download the model from Hugging Face
model_path = hf_hub_download(
    repo_id="bartowski/Llama-3.2-3B-Instruct-GGUF",
    filename="Llama-3.2-3B-Instruct-Q4_K_M.gguf"
)

# 1. Load the model
llm = Llama(
    model_path=model_path,
    n_ctx=2048,   # Context window size
    n_gpu_layers=-1 # Use -1 to offload all layers to GPU if available
)

# Analyze current directory (excluding .venv)
try:
    dir_result = subprocess.run("find . -not -path '*/.venv/*' -not -path '*/.git/*' -type f -o -type d | head -100", shell=True, capture_output=True, text=True)
    current_dir_info = f"Project structure (excluding .venv and .git):\n{dir_result.stdout}"
except Exception as e:
    current_dir_info = f"Could not analyze current directory: {e}"

# Initialize messages
messages = [
    {"role": "system", "content": f"You are a helpful terminal assistant. When you need to run a shell command, wrap it in ```bash code blocks. The command will be executed automatically and the output will be shown to you. Provide short, concise answers.\n\n{current_dir_info}"}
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
        
        messages.append({"role": "user", "content": f"Here is the current README.md content:\n\n{readme_content}\n\nBased on the directory analysis and files present, please suggest improvements to this README. Provide your suggested updated README content wrapped in ```markdown code blocks."})
        
        response = llm.create_chat_completion(messages=messages)
        answer = response["choices"][0]["message"]["content"]
        print(f"AI: {answer}")
        
        markdown_blocks = re.findall(r'```markdown\n(.*?)\n```', answer, re.DOTALL)
        if markdown_blocks:
            new_readme = markdown_blocks[0].strip()
            with open(readme_path, 'w') as f:
                f.write(new_readme)
            print(f"\n✅ README.md has been updated!")
        else:
            print(f"\n⚠️  No markdown code block found in response. README not updated.")
        sys.exit(0)
    
    elif sys.argv[1] == "--run":
        if len(sys.argv) < 3:
            print(f"\n⚠️  Please specify a script to run. Usage: python cli_tools.py --run <script>")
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
            print(f"\n⚠️  Please specify a script to debug. Usage: python cli_tools.py --debug <script>")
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
    
    else:
        print(f"\n⚠️  Unknown argument: {sys.argv[1]}")
        print("Usage: python cli_tools.py [--readme] [--run <script>] [--debug <script>]")
        sys.exit(1)

print("--- AI Shell Assistant Initialized (type 'quit' to exit) ---")
print("--- The AI can execute shell commands automatically ---")
print("--- Use '/readme' to read and update README.md ---")
print("--- Use '/run <script>' to execute a script and display output ---")
print("--- Use '/debug <script>' to execute a script with debugging enabled ---")
print(f"\n{current_dir_info}")

# 2. Chat loop

while True:
    user_input = input("\nYou: ")
    if user_input.lower() in ["quit", "exit"]:
        break
    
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
        
        # Ask AI to analyze and update
        messages.append({"role": "user", "content": f"Here is the current README.md content:\n\n{readme_content}\n\nBased on the directory analysis and files present, please suggest improvements to this README. Provide your suggested updated README content wrapped in ```markdown code blocks."})
        
        response = llm.create_chat_completion(messages=messages)
        answer = response["choices"][0]["message"]["content"]
        print(f"AI: {answer}")
        
        messages.append({"role": "assistant", "content": answer})
        
        # Extract markdown code block and update README
        markdown_blocks = re.findall(r'```markdown\n(.*?)\n```', answer, re.DOTALL)
        if markdown_blocks:
            new_readme = markdown_blocks[0].strip()
            with open(readme_path, 'w') as f:
                f.write(new_readme)
            print(f"\n✅ README.md has been updated!")
        else:
            print(f"\n⚠️  No markdown code block found in response. README not updated.")
        continue
    
    # Handle /run command
    if user_input.strip().startswith("/run "):
        script_name = user_input.strip()[5:].strip()
        if not script_name:
            print(f"\n⚠️  Please specify a script to run. Usage: /run <script>")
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
    
    # Handle /debug command
    if user_input.strip().startswith("/debug "):
        script_name = user_input.strip()[7:].strip()
        if not script_name:
            print(f"\n⚠️  Please specify a script to debug. Usage: /debug <script>")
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
    
    # Add user message to conversation
    messages.append({"role": "user", "content": user_input})
    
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