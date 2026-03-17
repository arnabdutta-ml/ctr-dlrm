#!/bin/bash
# Download Criteo Kaggle dataset
# Option 1: From Kaggle (requires kaggle CLI + API key)
# kaggle competitions download -c criteo-display-ad-challenge -p data/raw/

# Option 2: Direct download
set -e

DATA_DIR="data/raw"
mkdir -p "$DATA_DIR"

echo "Downloading Criteo Display Advertising dataset..."
wget https://s3-eu-west-1.amazonaws.com/criteo-labs/dac.tar.gz -P "$DATA_DIR"

echo "Extracting..."
tar -xzf "$DATA_DIR/dac.tar.gz" -C "$DATA_DIR"

echo "Done! Dataset saved to $DATA_DIR/"
