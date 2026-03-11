#!/bin/bash
# MIA Evaluation Pipeline - Complete Experiment Runner
# This script runs the full pipeline from Stage 0 (precomputation) to Stage 3 (evaluation)
#
# Usage:
#   ./run_exp.sh --model-path PATH --model-key KEY [OPTIONS]
#
# Example:
#   ./run_exp.sh --model-path /path/to/model --model-key my_model
#
# Demutated dataset mode:
#   ./run_exp.sh --model-path PATH --model-key KEY --demut

set -e  # Exit on error

# ============================================
# Configuration
# ============================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$SCRIPT_DIR"
cd "$PROJECT_ROOT"

# Log directory
LOG_DIR="$PROJECT_ROOT/logs"
mkdir -p "$LOG_DIR"

# Timestamp
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
MAIN_LOG="$LOG_DIR/run_exp_${TIMESTAMP}.log"

# ============================================
# Helper Functions
# ============================================

log() {
    local level="$1"
    shift
    local msg="[$(date '+%Y-%m-%d %H:%M:%S')] [$level] $*"
    echo "$msg" | tee -a "$MAIN_LOG"
}

log_info() { log "INFO" "$@"; }
log_warn() { log "WARN" "$@"; }
log_error() { log "ERROR" "$@"; }

print_header() {
    local title="$1"
    echo ""
    echo "========================================" | tee -a "$MAIN_LOG"
    echo "  $title" | tee -a "$MAIN_LOG"
    echo "========================================" | tee -a "$MAIN_LOG"
}

print_section() {
    local title="$1"
    echo "" | tee -a "$MAIN_LOG"
    echo ">>> $title <<<" | tee -a "$MAIN_LOG"
}

# ============================================
# Argument Parsing
# ============================================

MODEL_PATH=""
MODEL_KEY=""
MODEL_DIR_NAME=""
LENGTH_RANGES=("50,100" "100,200" "200,400" "400,800" "800,1600")
SIZE_PER_LEVEL=100
SEED=42
ATTEMPT_ID=1
SAMPLE_PER_LABEL=100
SKIP_STAGE0=false
SKIP_STAGE1=false
SKIP_STAGE2=false
SKIP_STAGE3=false
DRY_RUN=false
SKIP_NB=false
USE_DEMUT=false

print_usage() {
    cat <<EOF
Usage: $0 --model-path PATH --model-key KEY [OPTIONS]

Required Arguments:
    --model-path PATH       Path to the HuggingFace model directory
    --model-key KEY         Model key identifier (e.g., starcoder2_7b)

Optional Arguments:
    --model-dir NAME        Output directory name for precomputed data
                            (default: derived from model-key)
    --length-ranges RANGES  Comma-separated list of "lb,rb" pairs
                            (default: "50,100,100,200,200,400,400,800,800,1600")
    --size N                Number of samples per level (default: 100)
    --sample-per-label N    Samples per label for Stage 2 (default: 100)
    --seed N                Random seed (default: 42)
    --attempt-id N          Attempt ID (default: 1)
    --skip-nb               Skip neighborhood data precomputation
    --skip-stage0           Skip Stage 0 (precomputation)
    --skip-stage1           Skip Stage 1 (baseset creation)
    --skip-stage2           Skip Stage 2 (dataset creation)
    --skip-stage3           Skip Stage 3 (evaluation)
    --demut                 Use demutated dataset (source/dataset_demut) instead of
                            the default mutated dataset (source/dataset)
    --dry-run               Show what would be done without executing
    --help                  Show this help message

Examples:
    # Single length range
    $0 --model-path /path/to/model --model-key my_model \\
        --length-ranges "100,200"

    # Multiple length ranges (default 5 ranges)
    $0 --model-path /path/to/model --model-key my_model

    # With custom size
    $0 --model-path /path/to/model --model-key my_model \\
        --size 50 --sample-per-label 50

    # Using demutated dataset
    $0 --model-path /path/to/model --model-key my_model --demut

EOF
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --model-path)
            MODEL_PATH="$2"
            shift 2
            ;;
        --model-key)
            MODEL_KEY="$2"
            shift 2
            ;;
        --model-dir)
            MODEL_DIR_NAME="$2"
            shift 2
            ;;
        --length-ranges)
            LENGTH_RANGES=()
            IFS=',' read -ra PAIRS <<< "$2"
            i=0
            while [[ $i -lt ${#PAIRS[@]} ]]; do
                if [[ $((i + 1)) -lt ${#PAIRS[@]} ]]; then
                    LENGTH_RANGES+=("${PAIRS[$i]},${PAIRS[$((i+1))]}")
                fi
                i=$((i + 2))
            done
            shift 2
            ;;
        --size)
            SIZE_PER_LEVEL="$2"
            shift 2
            ;;
        --sample-per-label)
            SAMPLE_PER_LABEL="$2"
            shift 2
            ;;
        --seed)
            SEED="$2"
            shift 2
            ;;
        --attempt-id)
            ATTEMPT_ID="$2"
            shift 2
            ;;
        --skip-nb)
            SKIP_NB=true
            shift
            ;;
        --skip-stage0)
            SKIP_STAGE0=true
            shift
            ;;
        --skip-stage1)
            SKIP_STAGE1=true
            shift
            ;;
        --skip-stage2)
            SKIP_STAGE2=true
            shift
            ;;
        --skip-stage3)
            SKIP_STAGE3=true
            shift
            ;;
        --demut)
            USE_DEMUT=true
            shift
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        --help|-h)
            print_usage
            exit 0
            ;;
        *)
            log_error "Unknown option: $1"
            print_usage
            exit 1
            ;;
    esac
done

# Validate required arguments
if [[ -z "$MODEL_PATH" ]]; then
    log_error "Missing required argument: --model-path"
    print_usage
    exit 1
fi

if [[ -z "$MODEL_KEY" ]]; then
    log_error "Missing required argument: --model-key"
    print_usage
    exit 1
fi

# Derive model directory name if not provided
if [[ -z "$MODEL_DIR_NAME" ]]; then
    MODEL_DIR_NAME="${MODEL_KEY//_/-}"
fi

# ============================================
# Pre-flight Checks
# ============================================

print_header "MIA Complete Experiment Pipeline"

# Export USE_DEMUT for Python scripts
if [[ "$USE_DEMUT" = true ]]; then
    export USE_DEMUT="true"
    DATASET_MODE="demutated (source/dataset_demut)"
else
    export USE_DEMUT=""
    DATASET_MODE="mutated (source/dataset)"
fi

log_info "Configuration:"
log_info "  Model Path:    $MODEL_PATH"
log_info "  Model Key:     $MODEL_KEY"
log_info "  Model Dir:     $MODEL_DIR_NAME"
log_info "  Dataset Mode:  $DATASET_MODE"
log_info "  Length Ranges: ${LENGTH_RANGES[*]}"
log_info "  Size/Level:    $SIZE_PER_LEVEL"
log_info "  Sample/Label:  $SAMPLE_PER_LABEL"
log_info "  Seed:          $SEED"
log_info "  Log File:      $MAIN_LOG"

# Check model path exists
if [[ ! -d "$MODEL_PATH" ]]; then
    log_error "Model path does not exist: $MODEL_PATH"
    exit 1
fi

# Check Python dependencies
log_info "Checking Python dependencies..."
python3 -c "
import torch
import transformers
import tqdm
import numpy
import sklearn
print('All dependencies OK')
" 2>&1 | tee -a "$MAIN_LOG"

# Check GPU
GPU_AVAILABLE=$(python3 -c "import torch; print(torch.cuda.is_available())")
if [[ "$GPU_AVAILABLE" == "True" ]]; then
    GPU_COUNT=$(python3 -c "import torch; print(torch.cuda.device_count())")
    GPU_NAME=$(python3 -c "import torch; print(torch.cuda.get_device_name(0))")
    log_info "GPU: $GPU_COUNT GPU(s) found, primary: $GPU_NAME"
else
    log_warn "No GPU found - Stage 0 will be very slow!"
fi

# ============================================
# Stage 0: Model Configuration Update
# ============================================

print_section "Stage 0: Model Configuration"

log_info "Adding model to config/settings.py..."

# Use environment variables to pass to Python
export UPDATE_MODEL_KEY="$MODEL_KEY"
export UPDATE_MODEL_DIR="$MODEL_DIR_NAME"

# Python script to update settings.py
python3 << 'PYEOF'
import os
import re

model_key = os.environ.get('UPDATE_MODEL_KEY')
model_dir = os.environ.get('UPDATE_MODEL_DIR')

settings_file = "config/settings.py"

with open(settings_file, 'r') as file_handle:
    content = file_handle.read()

# Check if model key exists
search_key = '"' + model_key + '"'
if search_key in content:
    # Update existing model directory
    pattern = r'("' + re.escape(model_key) + r'"\s*:\s*)"[^"]*"'
    replacement = r'\1"' + model_dir + r'"'
    content = re.sub(pattern, replacement, content)
    print(f"Updated existing model: {model_key} -> {model_dir}")
else:
    # Add new model - find the MODEL_DIRS dictionary and add before closing brace
    pattern = r'(MODEL_DIRS.*?field\(default_factory=lambda.*?\{)'
    replacement = r'\1\n        "' + model_key + r'": "' + model_dir + r'",'

    if search_key not in content:
        content = re.sub(pattern, replacement, content, flags=re.DOTALL)
        print(f"Added new model: {model_key} -> {model_dir}")
    else:
        print(f"Model {model_key} already exists")

with open(settings_file, 'w') as file_handle:
    file_handle.write(content)
PYEOF

# ============================================
# Stage 1: Precomputation
# ============================================

if [[ "$SKIP_STAGE0" = false ]]; then
    print_section "Stage 1: Precomputation (logprobs)"

    STAGE0_LOG="$LOG_DIR/stage0_${TIMESTAMP}.log"

    # Set dataset path based on USE_DEMUT flag
    if [[ "$USE_DEMUT" = true ]]; then
        DATASET_PATH="source/dataset_demut"
        log_info "Using demutated dataset: source/dataset_demut"
    else
        DATASET_PATH="source/dataset"
        log_info "Using mutated dataset: source/dataset"
    fi

    PRECOMPUTE_CMD="python3 pre_computed/compute.py \
        --model_path \"$MODEL_PATH\" \
        --dataset_path \"$DATASET_PATH\" \
        --output_path \"source/$MODEL_DIR_NAME\" \
        --prefix_path source/dataset/prefix_ID.txt"

    if [[ "$SKIP_NB" = true ]]; then
        PRECOMPUTE_CMD="$PRECOMPUTE_CMD --skip_nb"
        log_info "Skipping neighborhood data precomputation (--skip_nb)"
    fi

    log_info "Running precomputation..."
    log_info "Command: $PRECOMPUTE_CMD"
    log_info "Log: $STAGE0_LOG"

    if [[ "$DRY_RUN" = true ]]; then
        log_info "[DRY RUN] Would run precomputation"
    else
        eval "$PRECOMPUTE_CMD" 2>&1 | tee "$STAGE0_LOG"

        # Check if precomputation was successful
        if [[ ${PIPESTATUS[0]} -eq 0 ]]; then
            log_info "Precomputation completed successfully!"
        else
            log_error "Precomputation failed!"
            exit 1
        fi
    fi
else
    log_info "Skipping Stage 0 (precomputation)"
fi

# ============================================
# Verify Precomputed Data
# ============================================

if [[ "$DRY_RUN" = false ]]; then
    log_info "Verifying precomputed data..."

    VERIFY_MODEL_KEY="$MODEL_KEY" python3 << 'PYEOF'
import os
import sys
sys.path.insert(0, '.')

model_key = os.environ.get('VERIFY_MODEL_KEY')

from config.settings import get_settings
s = get_settings()
models = s.get_available_models()

if model_key in models:
    print("OK: Model '" + model_key + "' verified with complete data")
    sys.exit(0)
else:
    print("FAIL: Model '" + model_key + "' not found or incomplete")
    available = list(models.keys())
    if available:
        print("Available models: " + ', '.join(available))
    sys.exit(1)
PYEOF

    if [[ $? -ne 0 ]]; then
        log_error "Precomputed data verification failed for model '$MODEL_KEY'"
        log_error "Please check the precomputation logs: $STAGE0_LOG"
        exit 1
    fi

    log_info "Model '$MODEL_KEY' precomputed data verified!"
else
    log_info "[DRY RUN] Skipping precomputed data verification"
fi

# ============================================
# Stage 2: Create Basesets
# ============================================

if [[ "$SKIP_STAGE1" = false ]]; then
    print_section "Stage 2: Creating Basesets"

    TOTAL_RANGES=${#LENGTH_RANGES[@]}
    CURRENT=0

    for range in "${LENGTH_RANGES[@]}"; do
        CURRENT=$((CURRENT + 1))
        IFS=',' read -r LB RB <<< "$range"

        # Generate experiment name
        EXP_NAME="exp_len${LB}"

        log_info "[$CURRENT/$TOTAL_RANGES] Creating baseset: $EXP_NAME (length range: $LB-$RB)"

        BASESET_LOG="$LOG_DIR/stage1_${EXP_NAME}_${TIMESTAMP}.log"

        if [[ "$DRY_RUN" = true ]]; then
            log_info "[DRY RUN] Would create baseset: $EXP_NAME"
        else
            python3 runs/baseset_maker.py \
                --exp_name "$EXP_NAME" \
                --size "$SIZE_PER_LEVEL" \
                --lb "$LB" \
                --rb "$RB" \
                --seed "$SEED" \
                --force 2>&1 | tee "$BASESET_LOG"

            if [[ ${PIPESTATUS[0]} -eq 0 ]]; then
                log_info "Baseset '$EXP_NAME' created successfully!"
            else
                log_error "Failed to create baseset '$EXP_NAME'"
                exit 1
            fi
        fi
    done
else
    log_info "Skipping Stage 1 (baseset creation)"
fi

# ============================================
# Stage 3: Create Datasets
# ============================================

if [[ "$SKIP_STAGE2" = false ]]; then
    print_section "Stage 3: Creating Datasets"

    TOTAL_RANGES=${#LENGTH_RANGES[@]}
    CURRENT=0

    for range in "${LENGTH_RANGES[@]}"; do
        CURRENT=$((CURRENT + 1))
        IFS=',' read -r LB RB <<< "$range"
        EXP_NAME="exp_len${LB}"

        log_info "[$CURRENT/$TOTAL_RANGES] Creating dataset: $EXP_NAME"

        DATASET_LOG="$LOG_DIR/stage2_${EXP_NAME}_${TIMESTAMP}.log"

        if [[ "$DRY_RUN" = true ]]; then
            log_info "[DRY RUN] Would create dataset: $EXP_NAME"
        else
            python3 runs/dataset_maker.py \
                --exp_name "$EXP_NAME" \
                --attempt_id "$ATTEMPT_ID" \
                --sample_per_label "$SAMPLE_PER_LABEL" \
                --no_skip_existing 2>&1 | tee "$DATASET_LOG"

            if [[ ${PIPESTATUS[0]} -eq 0 ]]; then
                log_info "Dataset '$EXP_NAME' created successfully!"
            else
                log_error "Failed to create dataset '$EXP_NAME'"
                exit 1
            fi
        fi
    done
else
    log_info "Skipping Stage 2 (dataset creation)"
fi

# ============================================
# Stage 4: Evaluation
# ============================================

if [[ "$SKIP_STAGE3" = false ]]; then
    print_section "Stage 4: Running Evaluation"

    TOTAL_RANGES=${#LENGTH_RANGES[@]}
    CURRENT=0

    for range in "${LENGTH_RANGES[@]}"; do
        CURRENT=$((CURRENT + 1))
        IFS=',' read -r LB RB <<< "$range"
        EXP_NAME="exp_len${LB}"

        log_info "[$CURRENT/$TOTAL_RANGES] Evaluating: $EXP_NAME"

        EVAL_LOG="$LOG_DIR/stage3_${EXP_NAME}_${TIMESTAMP}.log"

        if [[ "$DRY_RUN" = true ]]; then
            log_info "[DRY RUN] Would evaluate: $EXP_NAME"
        else
            python3 runs/eval_maker.py \
                --exp_name "$EXP_NAME" \
                --attempt_id "$ATTEMPT_ID" 2>&1 | tee "$EVAL_LOG"

            if [[ ${PIPESTATUS[0]} -eq 0 ]]; then
                log_info "Evaluation '$EXP_NAME' completed successfully!"
            else
                log_error "Failed to evaluate '$EXP_NAME'"
                exit 1
            fi
        fi
    done
else
    log_info "Skipping Stage 3 (evaluation)"
fi

# ============================================
# Results Summary
# ============================================

print_section "Results Summary"

log_info "Results Location: result/"
log_info ""

SUMMARY_MODEL_KEY="$MODEL_KEY" \
SUMMARY_ATTEMPT_ID="$ATTEMPT_ID" \
SUMMARY_LENGTH_RANGES="${LENGTH_RANGES[*]}" \
python3 << 'PYEOF'
import os
import sys

model_key = os.environ.get('SUMMARY_MODEL_KEY')
attempt_id = os.environ.get('SUMMARY_ATTEMPT_ID')
length_ranges_str = os.environ.get('SUMMARY_LENGTH_RANGES', '')

if length_ranges_str:
    length_ranges = length_ranges_str.split()
else:
    length_ranges = ['50,100', '100,200', '200,400', '400,800', '800,1600']

print("Results Summary:")
print("")

for range_str in length_ranges:
    parts = range_str.split(',')
    if len(parts) != 2:
        continue
    lb = parts[0]
    rb = parts[1]
    exp_name = "exp_len" + lb
    result_dir = "result/" + exp_name + "/attempt" + attempt_id

    if os.path.isdir(result_dir):
        print("=== " + exp_name + " ===")

        for root, dirs, files in os.walk(result_dir):
            if "auc.txt" in files:
                rel_path = os.path.relpath(root, result_dir)
                print("  " + rel_path + "/:")
                auc_file = os.path.join(root, "auc.txt")
                with open(auc_file, 'r') as file_handle:
                    for line in file_handle:
                        if model_key in line:
                            print("    " + line.strip())
        print("")
PYEOF

# ============================================
# Final Summary
# ============================================

print_header "Experiment Complete!"

log_info "Summary:"
log_info "  Model Key:     $MODEL_KEY"
log_info "  Model Dir:     $MODEL_DIR_NAME"
log_info "  Experiments:   ${#LENGTH_RANGES[@]} length range(s)"
log_info "  Main Log:      $MAIN_LOG"
log_info "  Stage Logs:    $LOG_DIR/"

log_info ""
log_info "Next Steps:"
log_info "  1. Review results in result/ directory"
log_info "  2. Check logs in $LOG_DIR/ for any issues"
log_info "  3. Analyze AUC scores in individual auc.txt files"

log_info ""
log_info "To run additional experiments with different parameters:"
log_info "  $0 --model-path \"$MODEL_PATH\" --model-key \"$MODEL_KEY\" \\"
log_info "     --length-ranges \"100,200\" --size 50"

echo ""
echo "========================================" | tee -a "$MAIN_LOG"
