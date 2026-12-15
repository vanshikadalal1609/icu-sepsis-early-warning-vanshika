#!/usr/bin/env bash
set -euo pipefail

DATA_PATH="${1:-data/raw/Dataset.csv}"
OUTPUT_DIR="${OUTPUT_DIR:-artifacts}"
PATIENTS="${PATIENTS:-15000}"
BOOTSTRAP_REPS="${BOOTSTRAP_REPS:-200}"
OPTUNA_TRIALS="${OPTUNA_TRIALS:-20}"

if [[ ! -f "$DATA_PATH" ]]; then
  echo "Dataset not found: $DATA_PATH" >&2
  echo "Place the authorized CSV at data/raw/Dataset.csv or pass its path as argument." >&2
  exit 1
fi

if [[ "${RUN_TUNING:-0}" == "1" ]]; then
  echo "[1/6] Running Optuna with patient-grouped cross-validation on training patients only..."
  python scripts/tune_model.py --data "$DATA_PATH" --output "$OUTPUT_DIR" \\
    --patients "$PATIENTS" --trials "$OPTUNA_TRIALS"
fi

echo "[1/5] Training LightGBM and baseline models..."
python scripts/train_and_score.py --data "$DATA_PATH" --output "$OUTPUT_DIR" \
  --patients "$PATIENTS" --bootstrap-reps "$BOOTSTRAP_REPS"

echo "[2/5] Generating exploratory data analysis..."
python scripts/run_eda.py --data "$DATA_PATH" --output reports/figures

echo "[3/5] Auditing held-out age and gender subgroups..."
python scripts/bias_audit.py --data "$DATA_PATH" \
  --predictions "$OUTPUT_DIR/test_predictions.csv" \
  --metrics "$OUTPUT_DIR/metrics.json"

echo "[4/5] Generating top-risk patient-hour explanations..."
python scripts/explain_model.py --data "$DATA_PATH" \
  --artifacts "$OUTPUT_DIR" --predictions "$OUTPUT_DIR/test_predictions.csv"

echo "[5/5] Running automated tests..."
pytest -q

echo
echo "Pipeline complete. Start the retrospective research console with:"
echo "streamlit run dashboard/app.py"
echo "Review $OUTPUT_DIR/metrics.json before quoting any performance numbers."
