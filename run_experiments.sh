#!/bin/bash

GPU_ID=${1:-0}  # Default to GPU 0 if not specified
export CUDA_VISIBLE_DEVICES=$GPU_ID
export TORCH_CUDA_ARCH_LIST="8.6"

# Following list is an example
configs=(
    "./config/chest_50_baseline.yaml"
    "./config/chest_50_rho_only.yaml" 
    "./config/chest_50_anatomy_only.yaml"
    "./config/chest_50_both_features.yaml"
    "./config/abdomen_50_baseline.yaml"
    "./config/abdomen_50_rho_only.yaml"
    "./config/abdomen_50_anatomy_only.yaml"
    "./config/abdomen_50_both_features.yaml"
)

# Log file with timestamp
timestamp=$(date +"%Y%m%d_%H%M%S")
log_file="experiment_batch_${timestamp}.log"

echo "Starting batch experiments on GPU $GPU_ID" | tee -a $log_file
echo "Logging to: $log_file" | tee -a $log_file
echo "Configs to run: ${#configs[@]}" | tee -a $log_file
echo "=================================" | tee -a $log_file

# Run each config
for i in "${!configs[@]}"; do
    config="${configs[$i]}"

    echo "" | tee -a $log_file
    echo "[$((i+1))/${#configs[@]}] Starting: $config" | tee -a $log_file
    echo "Time: $(date)" | tee -a $log_file
    echo "---------------------------------" | tee -a $log_file

    if [ ! -f "$config" ]; then
        echo "ERROR: Config file not found: $config" | tee -a $log_file
        continue
    fi

    start_time=$(date +%s)
    python train.py --config "$config" 2>&1 | tee -a $log_file
    exit_code=$?
    end_time=$(date +%s)
    duration=$((end_time - start_time))

    if [ $exit_code -eq 0 ]; then
        echo "✓ COMPLETED: $config (${duration}s)" | tee -a $log_file
    else
        echo "✗ FAILED: $config (exit code: $exit_code)" | tee -a $log_file
        echo "Continue with remaining experiments? (y/n): "
        read -r response
        if [[ ! "$response" =~ ^[Yy]$ ]]; then
            echo "Stopping batch execution." | tee -a $log_file
            break
        fi
    fi
done

# Wrapping up
echo "" | tee -a $log_file
echo "=================================" | tee -a $log_file
echo "Batch execution completed at $(date)" | tee -a $log_file
echo "Full log saved to: $log_file"
