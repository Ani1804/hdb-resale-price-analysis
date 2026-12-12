#!/usr/bin/env bash
# Runs the full pipeline: download -> clean -> EDA -> models
set -e
python src/download_data.py
python src/prepare.py
python src/eda.py
python src/train.py
