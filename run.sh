#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
  python3 -m venv .venv
fi
source .venv/bin/activate

if ! python -c "import streamlit, plotly, pandas, numpy, sklearn, joblib, xgboost, shap" >/dev/null 2>&1; then
  python -m pip install --upgrade pip
  python -m pip install -r requirements.txt
fi

if ! python -c "import torch" >/dev/null 2>&1; then
  echo "PyTorch not found; attempting to enable the GRU temporal signal..."
  python -m pip install -r requirements-deep.txt || echo "Warning: GRU disabled. Core ensemble remains available."
fi

python -m streamlit run app.py
