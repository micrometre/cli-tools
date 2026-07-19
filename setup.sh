#!/bin/bash

set -e

echo "🖥️  Setting up "
echo "=================================================================="


# Create virtual environment
echo "📦 Creating virtual environment..."
python3.12 -m venv .venv
echo "✅ Virtual environment created in .venv/"

# Activate virtual environment
source .venv/bin/activate
echo "✅ Virtual environment activated"

# Upgrade pip
echo "⬆️  Upgrading pip..."
pip install --upgrade pip
pip install setuptools

# Install requirements 
pip install shell-gpt click huggingface-hub llama-cpp-python




echo ""
echo "🎉 Setup completed successfully "
echo "=================================================================="
echo ""