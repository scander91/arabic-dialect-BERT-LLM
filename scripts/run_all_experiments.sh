#!/bin/bash
# =============================================================================
# Master Runner Script for Sudanese Arabic Dialect Classification
# =============================================================================
# This script orchestrates all experiments across multiple GPUs
# Uses tmux for background execution - experiments continue even if you disconnect
#
# Usage:
#   ./run_all_experiments.sh           # Run all experiments
#   ./run_all_experiments.sh --phase 1 # Run specific phase
#   ./run_all_experiments.sh --status  # Check experiment status
# =============================================================================

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
LOG_DIR="$PROJECT_DIR/logs"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# Create log directory
mkdir -p "$LOG_DIR"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# =============================================================================
# Functions
# =============================================================================

print_header() {
    echo ""
    echo -e "${BLUE}======================================================================${NC}"
    echo -e "${BLUE}  $1${NC}"
    echo -e "${BLUE}======================================================================${NC}"
    echo ""
}

print_success() {
    echo -e "${GREEN}✅ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠️  $1${NC}"
}

print_error() {
    echo -e "${RED}❌ $1${NC}"
}

check_gpu() {
    print_header "GPU Status"
    nvidia-smi --query-gpu=index,name,memory.total,memory.free,memory.used --format=csv
    echo ""
}

check_tmux() {
    if ! command -v tmux &> /dev/null; then
        print_error "tmux is not installed. Installing..."
        sudo apt-get update && sudo apt-get install -y tmux
    fi
    print_success "tmux is available"
}

setup_environment() {
    print_header "Setting up Environment"
    
    cd "$PROJECT_DIR"
    
    if [ ! -d "venv" ]; then
        print_warning "Virtual environment not found. Running setup..."
        bash scripts/setup_environment.sh
    fi
    
    source venv/bin/activate
    print_success "Environment activated"
}

run_in_tmux() {
    local session_name=$1
    local gpu_id=$2
    local command=$3
    local log_file=$4
    
    # Kill existing session if exists
    tmux kill-session -t "$session_name" 2>/dev/null || true
    
    # Create new session and run command
    tmux new-session -d -s "$session_name" "cd $PROJECT_DIR && source venv/bin/activate && CUDA_VISIBLE_DEVICES=$gpu_id $command 2>&1 | tee $log_file"
    
    print_success "Started '$session_name' on GPU $gpu_id (log: $log_file)"
}

check_status() {
    print_header "Experiment Status"
    
    echo "Active tmux sessions:"
    tmux list-sessions 2>/dev/null || echo "No active sessions"
    
    echo ""
    echo "GPU Usage:"
    nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv
    
    echo ""
    echo "Recent logs:"
    for log in "$LOG_DIR"/*.log; do
        if [ -f "$log" ]; then
            echo ""
            echo "=== $(basename $log) ==="
            tail -5 "$log" 2>/dev/null || echo "Empty"
        fi
    done
}

# =============================================================================
# Phase 1: Data Preparation
# =============================================================================

run_phase_1() {
    print_header "Phase 1: Data Preparation"
    
    LOG_FILE="$LOG_DIR/phase1_data_prep_$TIMESTAMP.log"
    
    echo "Running data preparation..."
    cd "$PROJECT_DIR"
    source venv/bin/activate
    
    python scripts/01_data_preparation.py 2>&1 | tee "$LOG_FILE"
    
    print_success "Phase 1 complete. Log: $LOG_FILE"
}

# =============================================================================
# Phase 2: ML Baselines (Single GPU, fast)
# =============================================================================

run_phase_2() {
    print_header "Phase 2: ML Baselines"
    
    LOG_FILE="$LOG_DIR/phase2_ml_baselines_$TIMESTAMP.log"
    
    run_in_tmux "ml_baselines" 0 "python scripts/03_ml_baselines.py --dataset all" "$LOG_FILE"
    
    print_success "Phase 2 started in background"
}

# =============================================================================
# Phase 3: BERT Experiments (Parallel on 2 GPUs)
# =============================================================================

run_phase_3() {
    print_header "Phase 3: BERT Experiments"
    
    echo "Starting BERT experiments on both GPUs..."
    echo ""
    
    # GPU 0: SudaBERT and MARBERT
    run_in_tmux "bert_gpu0_sudabert" 0 \
        "python scripts/05_bert_experiments.py --gpu 0 --model sudabert --imbalance all" \
        "$LOG_DIR/phase3_bert_sudabert_$TIMESTAMP.log"
    
    sleep 5  # Brief delay between launches
    
    run_in_tmux "bert_gpu0_marbert" 0 \
        "python scripts/05_bert_experiments.py --gpu 0 --model marbert --imbalance all" \
        "$LOG_DIR/phase3_bert_marbert_$TIMESTAMP.log"
    
    # GPU 1: CAMeLBERT and AraBERT
    run_in_tmux "bert_gpu1_camelbert" 1 \
        "python scripts/05_bert_experiments.py --gpu 1 --model camelbert --imbalance all" \
        "$LOG_DIR/phase3_bert_camelbert_$TIMESTAMP.log"
    
    sleep 5
    
    run_in_tmux "bert_gpu1_arabert" 1 \
        "python scripts/05_bert_experiments.py --gpu 1 --model arabert --imbalance all" \
        "$LOG_DIR/phase3_bert_arabert_$TIMESTAMP.log"
    
    print_success "Phase 3 BERT experiments started on both GPUs"
    echo ""
    echo "Monitor progress with:"
    echo "  tmux attach -t bert_gpu0_sudabert"
    echo "  tmux attach -t bert_gpu1_camelbert"
    echo ""
    echo "Or check all sessions:"
    echo "  tmux list-sessions"
}

# =============================================================================
# Phase 4: Full Pipeline (Sequential)
# =============================================================================

run_full_pipeline() {
    print_header "Running Full Experiment Pipeline"
    
    # Phase 1: Data Preparation (must complete first)
    run_phase_1
    
    # Check if data was created
    if [ ! -d "$PROJECT_DIR/data/splits" ]; then
        print_error "Data preparation failed. Check logs."
        exit 1
    fi
    
    # Phase 2: ML Baselines (background)
    run_phase_2
    
    # Phase 3: BERT Experiments (parallel on both GPUs)
    run_phase_3
    
    print_header "All Experiments Launched"
    echo ""
    echo "Experiments are running in the background using tmux."
    echo ""
    echo "You can safely disconnect from the server."
    echo ""
    echo "Commands:"
    echo "  Check status:     $0 --status"
    echo "  View GPU usage:   nvidia-smi -l 5"
    echo "  Attach to session: tmux attach -t <session_name>"
    echo "  List sessions:    tmux list-sessions"
    echo "  Kill all:         tmux kill-server"
    echo ""
}

# =============================================================================
# Generate Report
# =============================================================================

generate_report() {
    print_header "Generating Final Report"
    
    cd "$PROJECT_DIR"
    source venv/bin/activate
    
    python << 'EOF'
import json
import pandas as pd
from pathlib import Path
from datetime import datetime

results_dir = Path('results')
report_dir = Path('reports')
report_dir.mkdir(exist_ok=True)

all_results = []

# Collect ML results
ml_summary = results_dir / 'ml_baselines' / 'experiment_summary.json'
if ml_summary.exists():
    with open(ml_summary) as f:
        ml_data = json.load(f)
    for r in ml_data['results']:
        r['category'] = 'ML'
        all_results.append(r)

# Collect BERT results
bert_summary = results_dir / 'bert_experiments' / 'experiment_summary.json'
if bert_summary.exists():
    with open(bert_summary) as f:
        bert_data = json.load(f)
    for r in bert_data['results']:
        r['category'] = 'BERT'
        all_results.append(r)

if all_results:
    df = pd.DataFrame(all_results)
    
    # Sort by Macro F1
    df = df.sort_values('test_macro_f1', ascending=False)
    
    # Save to CSV
    df.to_csv(report_dir / 'all_results.csv', index=False)
    
    # Generate summary report
    report = {
        'generated_at': datetime.now().isoformat(),
        'total_experiments': len(df),
        'best_overall': {
            'experiment': df.iloc[0]['experiment'],
            'macro_f1': df.iloc[0]['test_macro_f1'],
            'sudan_f1': df.iloc[0].get('sudan_f1')
        },
        'best_by_category': {},
        'class_imbalance_comparison': {}
    }
    
    # Best by category
    for cat in df['category'].unique():
        cat_df = df[df['category'] == cat]
        best = cat_df.iloc[0]
        report['best_by_category'][cat] = {
            'experiment': best['experiment'],
            'macro_f1': best['test_macro_f1'],
            'sudan_f1': best.get('sudan_f1')
        }
    
    with open(report_dir / 'final_report.json', 'w') as f:
        json.dump(report, f, indent=2)
    
    print("\n" + "="*70)
    print("FINAL RESULTS SUMMARY")
    print("="*70)
    print(f"\nTotal Experiments: {len(df)}")
    print(f"\nBest Overall: {report['best_overall']['experiment']}")
    print(f"  Macro F1: {report['best_overall']['macro_f1']:.4f}")
    if report['best_overall']['sudan_f1']:
        print(f"  Sudan F1: {report['best_overall']['sudan_f1']:.4f}")
    
    print("\nTop 10 Results:")
    print(df[['experiment', 'test_macro_f1', 'sudan_f1', 'train_time']].head(10).to_string())
    
else:
    print("No results found yet. Run experiments first.")

EOF

    print_success "Report generated in reports/"
}

# =============================================================================
# Main
# =============================================================================

main() {
    cd "$PROJECT_DIR"
    
    print_header "Sudanese Arabic Dialect Classification - Experiment Runner"
    
    # Parse arguments
    case "${1:-}" in
        --status)
            check_status
            ;;
        --phase)
            setup_environment
            case "${2:-}" in
                1) run_phase_1 ;;
                2) run_phase_2 ;;
                3) run_phase_3 ;;
                *) echo "Usage: $0 --phase [1|2|3]" ;;
            esac
            ;;
        --report)
            generate_report
            ;;
        --help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  (no args)    Run full pipeline"
            echo "  --status     Check experiment status"
            echo "  --phase N    Run specific phase (1, 2, or 3)"
            echo "  --report     Generate final report"
            echo "  --help       Show this help"
            ;;
        *)
            check_tmux
            check_gpu
            setup_environment
            run_full_pipeline
            ;;
    esac
}

main "$@"
