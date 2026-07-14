#!/bin/bash

set -e

# Get the repository root directory
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cd "$ROOT_DIR"

echo "Starting pre-trained language model training..."

python src/roberta_base_train_EN.py

echo "Training completed."