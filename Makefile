.PHONY: help list-files create-readme read-files analyze-files

help:
	@echo "llamacpp commands via rest api"

list-files:
	@echo "Listing files in workspace directory:"
	curl -X POST http://127.0.0.1:8080/tools -H "Content-Type: application/json" -d '{"tool":"exec_shell_command","params":{"command":"ls"}}' | jq

create-readme:
	@echo "Creating README.md file:"
	curl -X POST http://127.0.0.1:8080/tools -H "Content-Type: application/json" -d '{"tool":"exec_shell_command","params":{"command":"touch README.md"}}' | jq

analyze-files:
	@echo "Analyzing files in current folder with llama:"
	@find . -maxdepth 1 -type f -exec cat {} \; | jq -Rs '{messages: [{role: "user", content: "Analyze these files: " + .}], max_tokens: 500}' > /tmp/analyze_request.json
	@curl -X POST http://localhost:8080/chat/completions -H "Content-Type: application/json" -d @/tmp/analyze_request.json | jq
start-server:
	@echo "Starting  LLaMA server on port 8080..."
	@bash -c "llama-server \
  	-hf bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M \
  	--port 8080 \
  	--ctx-size 4096 \
 	 --jinja"