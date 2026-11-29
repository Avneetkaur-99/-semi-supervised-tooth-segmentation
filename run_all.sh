#!/usr/bin/env bash
set -euo pipefail
python -m pip install -r requirements.txt
python src/train.py --epochs 5 --ss-epochs 3 --batch-size 4
