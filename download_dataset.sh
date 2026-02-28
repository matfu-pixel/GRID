#!/bin/bash

# Download the pre-processed Amazon dataset (beauty, sports, toys) from Google Drive
# Source: https://drive.google.com/file/d/1B5_q_MT3GYxmHLrMK0-lAqgpbAuikKEz/view?usp=sharing

set -e

FILE_ID="1B5_q_MT3GYxmHLrMK0-lAqgpbAuikKEz"
OUTPUT_DIR="data"
OUTPUT_FILE="${OUTPUT_DIR}/amazon_data.zip"

# Check if gdown is installed
if ! command -v gdown &> /dev/null; then
    echo "gdown is not installed. Installing..."
    pip install gdown
fi

# Create data directory
mkdir -p "$OUTPUT_DIR"

echo "Downloading Amazon dataset from Google Drive..."
gdown "$FILE_ID" -O "$OUTPUT_FILE"

echo "Extracting dataset..."
unzip -o "$OUTPUT_FILE" -d "$OUTPUT_DIR"

echo "Cleaning up..."
rm "$OUTPUT_FILE"

echo "Done! Dataset is available in ${OUTPUT_DIR}/"
ls -R "$OUTPUT_DIR"
