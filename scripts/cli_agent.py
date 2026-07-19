import os
import subprocess
import re
from llama_cpp import Llama
from huggingface_hub import hf_hub_download

model_path = hf_hub_download(
    repo_id="bartowski/Llama-3.2-3B-Instruct-GGUF",
    filename="Llama-3.2-3B-Instruct-Q4_K_M.gguf"
)


class CliAgent:
    def __init__(self):
        # Load LLM model
        self.model = Llama(
            model_path=model_path,
            n_ctx=2048,
            n_gpu_layers=-1
        )

        # Get current directory
        self.current_dir = os.getcwd()

        # Load README file
        self.readme = self.load_readme()

        # Initialize conversation
        self.messages = [
            {"role": "system", "content": "You are a helpful terminal assistant. Provide short, concise answers."}
        ]

    def load_readme(self):
        try:
            with open("README.md", "r") as f:
                return f.read()
        except FileNotFoundError:
            return ""

    def analyze_directory(self):
        result = subprocess.run("ls -la", shell=True, capture_output=True, text=True)
        return result.stdout

    def generate_readme(self):
        dir_info = self.analyze_directory()
        prompt = f"Based on this directory structure:\n{dir_info}\n\nAnd current README:\n{self.readme}\n\nPlease suggest an updated README. Provide the full updated content in ```markdown code blocks."
        
        self.messages.append({"role": "user", "content": prompt})
        response = self.model.create_chat_completion(messages=self.messages)
        answer = response["choices"][0]["message"]["content"]
        self.messages.append({"role": "assistant", "content": answer})
        
        # Extract markdown code block
        markdown_blocks = re.findall(r'```markdown\n(.*?)\n```', answer, re.DOTALL)
        if markdown_blocks:
            return markdown_blocks[0].strip()
        return answer

    def execute_command(self, command):
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        return result.stdout, result.stderr, result.returncode

    def ask_question(self, question):
        self.messages.append({"role": "user", "content": question})
        response = self.model.create_chat_completion(messages=self.messages)
        answer = response["choices"][0]["message"]["content"]
        self.messages.append({"role": "assistant", "content": answer})
        return answer

    def update_readme(self, changes):
        with open("README.md", "w") as f:
            f.write(changes)
        print("README updated")

def main():
    agent = CliAgent()

    while True:
        user_input = input("> ")
        if user_input.lower() == "quit":
            break

        elif user_input.startswith("/readme"):
            new_readme = agent.generate_readme()
            agent.update_readme(new_readme)

        elif user_input.startswith("ls"):
            dir_info = agent.analyze_directory()
            print(dir_info)

        elif user_input.startswith("run "):
            command = user_input[4:]
            stdout, stderr, exit_code = agent.execute_command(command)
            if stdout:
                print(f"Output:\n{stdout}")
            if stderr:
                print(f"Error:\n{stderr}")
            print(f"Exit code: {exit_code}")

        elif user_input.startswith("?"):
            question = user_input[2:]
            print(agent.ask_question(question))

        else:
            # Treat as a general question
            print(agent.ask_question(user_input))

if __name__ == "__main__":
    main()
