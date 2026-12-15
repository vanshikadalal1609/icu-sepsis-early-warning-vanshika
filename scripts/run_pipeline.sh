#!/usr/bin/env bash
set -euo pipefail

DATA_PATH="${1:-data/raw/Dataset.csv}"
OUTPUT_DIR="${OUTPUT_DIR:-artifacts}"
PATIENTS="${PATIENTS:-15000}"
BOOTSTRAP_REPS="${BOOTSTRAP_REPS:-200}"
OPTUNA_TRIALS="${OPTUNA_TRIALS:-10}"
TUNING_PATIENTS="${TUNING_PATIENTS:-5000}"

if [[ ! -f "$DATA_PATH" ]]; then
  echo "Dataset not found: $DATA_PATH" >&2
  echo "Place the authorized CSV at data/raw/Dataset.csv or pass its path as argument." >&2
  exit 1
fi

if [[ "${RUN_TUNING:-0}" == "1" ]]; then
  echo "Running Optuna with patient-grouped cross-validation on training patients only..."
  python scripts/tune_model.py --data "$DATA_PATH" --output "$OUTPUT_DIR" \
    --patients "$PATIENTS" --tuning-patients "$TUNING_PATIENTS" \
    --trials "$OPTUNA_TRIALS"
fi

echo "Training LightGBM and baseline models..."
python scripts/train_and_score.py --data "$DATA_PATH" --output "$OUTPUT_DIR" \
  --patients "$PATIENTS" --bootstrap-reps "$BOOTSTRAP_REPS"

echo "Generating exploratory data analysis..."
python scripts/run_eda.py --data "$DATA_PATH" --output reports/figures

echo "Generating held-out ROC/PR, calibration, threshold and lead-time figures F7-F10..."
python scripts/build_prd_figures.py --artifacts "$OUTPUT_DIR" --figures reports/figures

echo "Auditing held-out age, gender and ICU-unit subgroups (patient bootstrap)..."
python scripts/bias_audit.py --data "$DATA_PATH" \
  --predictions "$OUTPUT_DIR/test_predictions.csv" \
  --metrics "$OUTPUT_DIR/metrics.json"

echo "Generating top-risk patient-hour explanations..."
python scripts/explain_model.py --data "$DATA_PATH" \
  --artifacts "$OUTPUT_DIR" --predictions "$OUTPUT_DIR/test_predictions.csv"

echo "Validating required project artifacts and PRD figures..."
python scripts/validate_artifacts.py --artifacts "$OUTPUT_DIR" --figures reports/figures

echo "Running automated tests..."
pytest -q

echo
echo "Pipeline complete. Start the retrospective research console with:"
echo "streamlit run dashboard/app.py"
echo "Review $OUTPUT_DIR/metrics.json before quoting any performance numbers."
