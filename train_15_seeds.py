#!/usr/bin/env python3
"""
15-Seed Training Script

Local:
    python train_15_seeds.py
    -> runs all 15 seeds sequentially

Attention-type ablation (bridge_decoupled, everything else fixed):
    python train_15_seeds.py softmax     -> stride_bridge_decoupled_softmax
    python train_15_seeds.py none        -> stride_bridge_decoupled_noattn
    (default if no arg: softmax)

SLURM Array:
    #SBATCH --array=1-15
    -> each SLURM task runs exactly one seed

Mapping:
    Task 1  -> Seed 2021
    Task 2  -> Seed 2022
    ...
    Task 15 -> Seed 2035
"""

# ============================================================
# MKL THREADING FIX
# ============================================================

import os

os.environ['MKL_THREADING_LAYER'] = 'GNU'
os.environ['MKL_SERVICE_FORCE_INTEL'] = '1'

import subprocess
import json
import time
from datetime import datetime
import numpy as np
import sys


# ============================================================
# CONFIGURATION
# ============================================================

SEEDS = [
    2021, 2022, 2023, 2024, 2025,
    2026, 2027, 2028, 2029, 2030,
    2031, 2032, 2033, 2034, 2035
]

CONFIG = {
    'lr': 1.5e-4,
    'batch_size': 16,
    'dropout_rate': 0.3,
    'weight_decay': 0.3,
    'alpha': 0,
    'focal_gamma': 2.0,
    'mixup_alpha': 0.2,
    'label_smoothing': 0.1,
    'max_grad_norm': 1.0,
    'max_epoch': 100,
    'early_stop_patience': 20,
    'warmup': 2,
}

# variant -> (attn_type, tpp_levels, comment, output group)
VARIANTS = {
    'softmax': ('softmax',   '1,2,4,8',    'bridgedecoupled_softmax', 'ATTN'),
    'none':    ('none',      '1,2,4,8',    'bridgedecoupled_noattn',  'ATTN'),
    'tpp1':    ('performer', '1',          'bridgedecoupled_tpp1',    'TPP'),
    'tpp2':    ('performer', '1,2',        'bridgedecoupled_tpp2',    'TPP'),
    'tpp3':    ('performer', '1,2,4',      'bridgedecoupled_tpp3',    'TPP'),
    'tpp5':    ('performer', '1,2,4,8,16', 'bridgedecoupled_tpp5',    'TPP'),
    # ConvLSTM + SE, no bridge, alpha 0 (alpha comes from CONFIG above)
    'convlstm': ('performer', '1,2,4,8',   'convlstm_focal',          'RUNS'),
}
VARIANT = sys.argv[1] if len(sys.argv) > 1 else 'softmax'
assert VARIANT in VARIANTS, f"usage: train_15_seeds.py [{'|'.join(VARIANTS)}]"
ATTN_TYPE, TPP_LEVELS, COMMENT, GROUP = VARIANTS[VARIANT]
CKPT_ROOT = f"./{GROUP}/stride_{COMMENT.replace('bridgedecoupled', 'bridge_decoupled')}"
if VARIANT == 'convlstm':
    CKPT_ROOT = f"./runs/stride_{COMMENT}/ckpt1"      # layout rescore_stride.py / reports expect
    ARCH_FLAGS = ['--use_convlstm']                    # no --use_lstm (no bridge)
else:
    ARCH_FLAGS = ['--use_decoupled_lstm', '--use_lstm']
os.makedirs(CKPT_ROOT, exist_ok=True)


# ============================================================
# TRAINING
# ============================================================

def run_training(seed, config):
    """Run training for a single seed."""

    cmd = [
        sys.executable,
        'main_enhanced.py',

        '--lr', str(config['lr']),
        '--batch_size', str(config['batch_size']),
        '--dropout_rate', str(config['dropout_rate']),
        '--attn_dropout_rate', '0.1',

        '--weight_decay', str(config['weight_decay']),
        '--alpha', str(config['alpha']),
        '--focal_gamma', str(config['focal_gamma']),
        '--mixup_alpha', str(config['mixup_alpha']),
        '--label_smoothing', str(config['label_smoothing']),
        '--max_grad_norm', str(config['max_grad_norm']),

        '--use_focal',
        *ARCH_FLAGS,
        '--use_se',
        '--use_tpp',
        '--use_mixup',

        '--max_epoch', str(config['max_epoch']),
        '--early_stop_patience', str(config['early_stop_patience']),
        '--warmup', str(config['warmup']),

        '--seed', str(seed),

        '--model_arch', 'base',
        '--attn_heads', '16',
        '--lstm_hidden', '64',
        '--attn_type', ATTN_TYPE,
        '--tpp_levels', TPP_LEVELS,
        '--ckpt_root', CKPT_ROOT,
        '--comment', COMMENT,
    ]

    print(f"\n{'=' * 80}")
    print(f"Training Seed {seed}")
    print(f"{'=' * 80}\n")

    start_time = time.time()

    result = subprocess.run(
        cmd,
        capture_output=False,
        text=True
    )

    end_time = time.time()

    elapsed = end_time - start_time

    hours = int(elapsed // 3600)
    minutes = int((elapsed % 3600) // 60)

    success = result.returncode == 0

    if success:
        print(
            f"\nSeed {seed} completed successfully "
            f"in {hours}h {minutes}m"
        )
    else:
        print(
            f"\nSeed {seed} failed "
            f"(return code {result.returncode})"
        )

    return success, elapsed


# ============================================================
# RESULT EXTRACTION
# ============================================================

def get_results(seed, config):
    """Extract results for a seed."""

    ckpt_dir = (
        f"{CKPT_ROOT}/"
        f"{config['lr']}_{config['batch_size']}_"
        f"{COMMENT}_seed{seed}"
    )

    result_file = os.path.join(
        ckpt_dir,
        'results_summary.json'
    )

    if os.path.exists(result_file):

        with open(result_file, 'r') as f:
            data = json.load(f)

        return {
            'seed': seed,
            'best_auc': data['best_auc'],
            'best_pr_auc': data['best_pr_auc'],
            'best_epoch': data['best_auc_epoch'],
            'success': True
        }

    print(f"WARNING: Result file not found:")
    print(f"  {result_file}")

    return {
        'seed': seed,
        'best_auc': 0.0,
        'best_pr_auc': 0.0,
        'best_epoch': 0,
        'success': False
    }


# ============================================================
# MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # Determine which seed(s) to run
    # --------------------------------------------------------

    slurm_task_id = os.environ.get(
        'SLURM_ARRAY_TASK_ID'
    )

    if slurm_task_id is not None:

        array_id = int(slurm_task_id)

        # Expected SLURM array:
        #
        #   #SBATCH --array=1-15
        #
        # Mapping:
        #   1  -> 2021
        #   2  -> 2022
        #   ...
        #   15 -> 2035

        if 1 <= array_id <= len(SEEDS):

            run_seeds = [
                SEEDS[array_id - 1]
            ]

        # Also allow direct seed IDs if the cluster ever
        # supports --array=2021-2035
        elif array_id in SEEDS:

            run_seeds = [array_id]

        else:

            raise ValueError(
                f"Invalid SLURM_ARRAY_TASK_ID={array_id}. "
                f"Expected 1-{len(SEEDS)}."
            )

        print("=" * 80)
        print("SLURM ARRAY MODE")
        print("=" * 80)
        print(
            f"Array Task ID : "
            f"{slurm_task_id}"
        )
        print(
            f"Assigned Seed : "
            f"{run_seeds[0]}"
        )
        print(
            f"SLURM Job ID  : "
            f"{os.environ.get('SLURM_JOB_ID', 'N/A')}"
        )
        print("=" * 80)

    else:

        # Normal local execution:
        # run all 15 seeds sequentially.

        run_seeds = SEEDS.copy()

        print("=" * 80)
        print("NORMAL MODE")
        print("=" * 80)
        print(
            "No SLURM_ARRAY_TASK_ID detected."
        )
        print(
            "Running all 15 seeds sequentially."
        )
        print("=" * 80)


    # --------------------------------------------------------
    # Header
    # --------------------------------------------------------

    print("\n" + "=" * 80)
    print("ENHANCED MULTI-SEED TRAINING")
    print("=" * 80)

    print("\nConfiguration:")

    print(
        "  Architecture: "
        "DECOUPLED_LSTM (ConvBlocks) + "
        "BiLSTM (inter-stage)"
    )

    print(
        f"  Learning Rate: "
        f"{CONFIG['lr']}"
    )

    print(
        f"  Batch Size: "
        f"{CONFIG['batch_size']}"
    )

    print(
        f"  Max Epochs: "
        f"{CONFIG['max_epoch']}"
    )

    print(
        f"  Seeds to run: "
        f"{run_seeds}"
    )

    print(
        f"  Number of runs: "
        f"{len(run_seeds)}"
    )

    print(
        "\nExpected best AUC: 91.5-92.0%"
    )

    print(
        "Target to beat: 91.3%"
    )

    print("=" * 80)


    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------

    start_time = time.time()

    results = []

    success_count = 0

    total_runs = len(run_seeds)


    for i, seed in enumerate(
        run_seeds,
        1
    ):

        print(
            f"\n\n{'#' * 80}"
        )

        print(
            f"# Progress: "
            f"{i}/{total_runs}"
        )

        print(
            f"# Current seed: "
            f"{seed}"
        )

        print(
            f"{'#' * 80}\n"
        )


        success, elapsed = run_training(
            seed,
            CONFIG
        )


        if success:

            success_count += 1

            result = get_results(
                seed,
                CONFIG
            )

            results.append(result)


            if result['success']:

                print(
                    f"\nResults for seed {seed}:"
                )

                print(
                    f"  ROC-AUC: "
                    f"{result['best_auc']:.4f}"
                )

                print(
                    f"  PR-AUC:  "
                    f"{result['best_pr_auc']:.4f}"
                )

                print(
                    f"  Epoch:   "
                    f"{result['best_epoch']}"
                )

        else:

            # Record failed training as well
            results.append({
                'seed': seed,
                'best_auc': 0.0,
                'best_pr_auc': 0.0,
                'best_epoch': 0,
                'success': False
            })


        # ----------------------------------------------------
        # Progress estimate
        # ----------------------------------------------------

        elapsed_total = (
            time.time() - start_time
        )

        avg_time = (
            elapsed_total / i
        )

        remaining = (
            total_runs - i
        ) * avg_time

        remaining_hours = int(
            remaining // 3600
        )

        remaining_mins = int(
            (remaining % 3600) // 60
        )


        print(
            f"\nEstimated time remaining: "
            f"{remaining_hours}h "
            f"{remaining_mins}m"
        )

        print(
            f"Completed successfully: "
            f"{success_count}/{i}"
        )


    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    end_time = time.time()

    total_time = (
        end_time - start_time
    )

    total_hours = int(
        total_time // 3600
    )

    total_mins = int(
        (total_time % 3600) // 60
    )


    print(
        "\n\n" + "=" * 80
    )

    print(
        "TRAINING COMPLETE"
    )

    print(
        "=" * 80
    )


    print(
        "\nSUMMARY:"
    )

    print(
        f"  Total runs:      "
        f"{total_runs}"
    )

    print(
        f"  Successful:      "
        f"{success_count}"
    )

    print(
        f"  Failed:          "
        f"{total_runs - success_count}"
    )

    print(
        f"  Total time:      "
        f"{total_hours}h "
        f"{total_mins}m"
    )


    # Only use valid extracted results
    valid_results = [
        r for r in results
        if r['success']
    ]


    if valid_results:

        # ----------------------------------------------------
        # Best model
        # ----------------------------------------------------

        best = max(
            valid_results,
            key=lambda x: x['best_auc']
        )


        print(
            "\nBEST MODEL:"
        )

        print(
            f"  Seed:            "
            f"{best['seed']}"
        )

        print(
            f"  ROC-AUC:         "
            f"{best['best_auc']:.4f}"
        )

        print(
            f"  PR-AUC:          "
            f"{best['best_pr_auc']:.4f}"
        )

        print(
            f"  Epoch:           "
            f"{best['best_epoch']}"
        )


        # ----------------------------------------------------
        # Compare against 91.3%
        # ----------------------------------------------------

        if best['best_auc'] > 0.913:

            diff = (
                best['best_auc']
                - 0.913
            ) * 100

            print(
                f"\nSUCCESS! "
                f"Beat 91.3% by "
                f"{diff:.2f}%"
            )

        else:

            gap = (
                0.913
                - best['best_auc']
            ) * 100

            print(
                f"\nGap to 91.3%: "
                f"{gap:.2f}%"
            )


        # ----------------------------------------------------
        # Statistics
        # ----------------------------------------------------

        aucs = [
            r['best_auc']
            for r in valid_results
        ]

        pr_aucs = [
            r['best_pr_auc']
            for r in valid_results
        ]


        print(
            "\nSTATISTICS:"
        )

        print(
            "  ROC-AUC:"
        )

        print(
            f"    Mean:   "
            f"{np.mean(aucs):.4f} "
            f"± {np.std(aucs):.4f}"
        )

        print(
            f"    Best:   "
            f"{np.max(aucs):.4f}"
        )

        print(
            f"    Worst:  "
            f"{np.min(aucs):.4f}"
        )

        print(
            f"    Median: "
            f"{np.median(aucs):.4f}"
        )


        print(
            "\n  PR-AUC:"
        )

        print(
            f"    Mean:   "
            f"{np.mean(pr_aucs):.4f} "
            f"± {np.std(pr_aucs):.4f}"
        )

        print(
            f"    Best:   "
            f"{np.max(pr_aucs):.4f}"
        )


        # ----------------------------------------------------
        # All results
        # ----------------------------------------------------

        print(
            "\nALL RESULTS:"
        )

        print(
            f"{'Seed':<8} "
            f"{'ROC-AUC':<10} "
            f"{'PR-AUC':<10} "
            f"{'Epoch':<8} "
            f"{'Status'}"
        )

        print(
            "-" * 60
        )


        for result in sorted(
            results,
            key=lambda x: x['best_auc'],
            reverse=True
        ):

            marker = (
                "BEST"
                if (
                    result['success']
                    and
                    result['seed']
                    == best['seed']
                )
                else ""
            )


            if result['success']:

                print(
                    f"{result['seed']:<8} "
                    f"{result['best_auc']:<10.4f} "
                    f"{result['best_pr_auc']:<10.4f} "
                    f"{result['best_epoch']:<8} "
                    f"OK {marker}"
                )

            else:

                print(
                    f"{result['seed']:<8} "
                    f"{'N/A':<10} "
                    f"{'N/A':<10} "
                    f"{'N/A':<8} "
                    f"FAILED"
                )


        # ----------------------------------------------------
        # STEAD comparison
        # ----------------------------------------------------

        print(
            "\nCOMPARISON WITH STEAD:"
        )

        print(
            "  STEAD Baseline:  "
            "0.9130 (91.3%)"
        )

        print(
            f"  Your Best:       "
            f"{best['best_auc']:.4f} "
            f"({best['best_auc'] * 100:.2f}%)"
        )


        if best['best_auc'] > 0.913:

            diff = (
                best['best_auc']
                - 0.913
            ) * 100

            print(
                f"  SUCCESS:         "
                f"+{diff:.2f}%"
            )

        else:

            diff = (
                0.913
                - best['best_auc']
            ) * 100

            print(
                f"  Gap:             "
                f"-{diff:.2f}%"
            )


        print(
            "\nBest model location:"
        )

        print(
            f"  {CKPT_ROOT}/"
            f"{CONFIG['lr']}_"
            f"{CONFIG['batch_size']}_"
            f"{COMMENT}_"
            f"seed{best['seed']}/"
        )


    # ========================================================
    # SAVE RESULT JSON
    # ========================================================

    #
    # IMPORTANT:
    # Under SLURM, every task must have its OWN result file.
    #
    # Otherwise 15 parallel jobs would all overwrite:
    #
    # training_results_15seeds.json
    #

    if slurm_task_id is not None:

        seed = run_seeds[0]

        output_file = os.path.join(
            CKPT_ROOT, f"training_results_seed_{seed}.json"
        )

    else:

        output_file = os.path.join(
            CKPT_ROOT, 'training_results_15seeds.json'
        )


    with open(
        output_file,
        'w'
    ) as f:

        json.dump(
            {
                'config': CONFIG,
                'slurm_array_task_id': slurm_task_id,
                'seeds_run': run_seeds,
                'total_time': total_time,
                'success_count': success_count,
                'results': results,
                'timestamp': datetime.now().isoformat()
            },
            f,
            indent=4
        )


    print(
        "\n" + "=" * 80
    )

    print(
        "TRAINING COMPLETE"
    )

    print(
        "=" * 80
    )

    print(
        f"\nResults saved to: "
        f"{output_file}\n"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == '__main__':
    main()
