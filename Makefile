.PHONY: help analyze-files start-server install

help:
	@echo "llamacpp commands via rest api"
start-server:
	@echo "Starting  LLaMA server on port 8080..."
	@bash -c "llama-server \
  	-hf bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M --tools --all\
  	--port 8080 \
  	--ctx-size 4096 \
 	 --jinja"
install-global:	 

