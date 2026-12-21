"""Baseline-activity tuning: surrogate-guided search of the synaptic parameters that give a cell
its target baseline firing rate.

    python main_surrogate_opt2.py --cell_id 16 --target_hz 10 --cores 32

Stages: Latin-hypercube exploration in chunks (stopped once a parameter set is close enough to the
target), then surrogate-guided local refinement. Every NEURON run uses the same synaptic seed. The best
parameter set is simulated again and saved as best_bioscore_metadata.json, which
simulation/Simulation_TIS_parallel.py reads.
"""

import os
import json
import argparse
import random
import numpy as np
import pandas as pd
import multiprocessing as mp

from surrogate_optimizer_opt2 import ParameterSpace, SurrogateOptimizer
from surrogate_neuron_integration_opt2 import (
    run_surrogate_with_neuron,
    run_final_best_simulation,
)
from neuron_helpers import validate_row

SIM_TIME_MS = 5000
BASE_SAVE_DIR = "SurrogateOptimizationResults_NN_opt4"
DEFAULT_SEED = 123


def build_parser():
    parser = argparse.ArgumentParser(
        description="Surrogate-guided tuning of the synaptic parameters.")
    

    # Core execution
    parser.add_argument("--cell_id", type=int, default=16)
    parser.add_argument("--cores", type=int,default=int(os.cpu_count()))
    parser.add_argument("--sim_ms", type=float, default=SIM_TIME_MS)
    parser.add_argument("--target_hz", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--save_root", type=str, default=BASE_SAVE_DIR)

    # Optimization sizes
    parser.add_argument("--n_initial", type=int, default=1000)
    parser.add_argument("--n_iterations", type=int, default=5)
    parser.add_argument("--n_batch", type=int, default=64)
    parser.add_argument("--initial_chunk", type=int, default=50)
    parser.add_argument("--min_train_size", type=int, default=64)
    parser.add_argument("--candidate_pool_size", type=int, default=10000)

    # Early-stop + local refinement
    parser.add_argument("--initial_stop_score", type=float, default=None)
    parser.add_argument(
        "--initial_switch_relax",
        type=float,
        default=0.10,
        help="Switch to local refinement at initial_stop_score x (1 + this)",
    )
    parser.add_argument("--local_frac", type=float, default=0.90)
    parser.add_argument("--local_sigma_start", type=float, default=0.12)
    parser.add_argument("--local_sigma_end", type=float, default=0.04)

    # Acquisition / surrogate
    parser.add_argument(
        "--acquisition",
        type=str,
        default="lcb",
        choices=["greedy", "lcb", "ei", "pi"],
    )
    parser.add_argument("--kappa", type=float, default=1.5)
    parser.add_argument("--xi", type=float, default=0.01)
    parser.add_argument("--mc_dropout_passes", type=int, default=20)

    return parser


def build_param_space():
    """Parameter bounds; 'log' parameters are sampled and encoded in log space."""
    param_bounds = {
        # total number of synapses
        "n_total": (100, 100000),

        # input rates (Hz)
        "freq_exc": (1.0, 30.0),
        "freq_inh": (1.0, 100.0),

        # synaptic weights
        "weight_exc": (0.00001, 0.001),
        "weight_inh": (0.00001, 0.001),
    }

    param_transform = {
        "n_total": "log",
        "freq_exc": "log",
        "freq_inh": "log",
        "weight_exc": "log",
        "weight_inh": "log",
    }

    return ParameterSpace(param_bounds, transform=param_transform), param_bounds, param_transform


def save_run_metadata(save_dir, args_dict, param_bounds, param_transform):
    metadata = {
        "run_arguments": args_dict,
        "parameter_bounds": param_bounds,
        "parameter_transform": param_transform,
    }
    out_json = os.path.join(save_dir, "run_config.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    return out_json


def print_run_summary(args, save_dir, optimizer_save_dir):
    print("\n============================================================")
    print("Surrogate optimization configuration")
    print("============================================================")
    print(f"cell_id             : {args.cell_id}")
    print(f"target_hz           : {args.target_hz}")
    print(f"sim_ms              : {args.sim_ms}")
    print(f"cores               : {args.cores}")
    print(f"seed                : {args.seed}")
    print(f"save_dir            : {save_dir}")
    print(f"optimizer_save_dir  : {optimizer_save_dir}")
    print(f"n_initial           : {args.n_initial}")
    print(f"initial_chunk       : {args.initial_chunk}")
    print(f"initial_stop_score  : {args.initial_stop_score}")
    print(f"initial_switch_relax: {args.initial_switch_relax}")
    print(f"n_iterations        : {args.n_iterations}")
    print(f"n_batch             : {args.n_batch}")
    print(f"min_train_size      : {args.min_train_size}")
    print(f"candidate_pool_size : {args.candidate_pool_size}")
    print(f"local_frac          : {args.local_frac}")
    print(f"local_sigma_start   : {args.local_sigma_start}")
    print(f"local_sigma_end     : {args.local_sigma_end}")
    print(f"acquisition         : {args.acquisition}")
    print(f"kappa               : {args.kappa}")
    print(f"xi                  : {args.xi}")
    print(f"mc_dropout_passes   : {args.mc_dropout_passes}")
    print("============================================================")


def report_best_result(df_results, target_rate):
    if df_results is None or len(df_results) == 0:
        print("No results were produced.")
        return

    if "bio_score" not in df_results.columns:
        print("Results dataframe does not contain 'bio_score'; skipping best-result summary.")
        return

    best_idx = df_results["bio_score"].astype(float).idxmin()
    best_row = df_results.loc[best_idx]

    print("\n============================================================")
    print("Best simulation found")
    print("============================================================")
    print(f"best bio_score      : {best_row['bio_score']}")
    if "firing_rate_Hz" in best_row.index:
        print(f"best firing_rate_Hz : {best_row['firing_rate_Hz']}")
        try:
            fr_err = abs(float(best_row["firing_rate_Hz"]) - float(target_rate))
            print(f"|FR - target|       : {fr_err}")
        except Exception:
            pass

    for key in ["n_total", "freq_exc", "freq_inh", "weight_exc", "weight_inh"]:
        if key in best_row.index:
            print(f"{key:18s}: {best_row[key]}")
    print("============================================================")


def main():
    parser = build_parser()
    args = parser.parse_args()

    # Reproducibility
    seed = int(args.seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass

    CELL_ID = int(args.cell_id)
    N_CORES = max(1, int(args.cores))
    SIM_MS = float(args.sim_ms)
    target_rate = float(args.target_hz)

    save_dir = os.path.join(args.save_root, f"Cell_{CELL_ID}", f"Target_{int(target_rate)}Hz")
    optimizer_save_dir = os.path.join(save_dir, "surrogate_logs")
    os.makedirs(optimizer_save_dir, exist_ok=True)

    # Search space
    space, param_bounds, param_transform = build_param_space()

    config_path = save_run_metadata(
        save_dir=save_dir,
        args_dict=vars(args),
        param_bounds=param_bounds,
        param_transform=param_transform,
    )

    optimizer = SurrogateOptimizer(
        param_space=space,
        target_rate=target_rate,
        validate_fn=validate_row,
        cell_id=CELL_ID,
        N_initial=int(args.n_initial),
        N_iterations=int(args.n_iterations),
        N_batch=int(args.n_batch),
        save_dir=optimizer_save_dir,
        initial_eval_chunk=int(args.initial_chunk),
        initial_stop_score=args.initial_stop_score,
        initial_stop_relax=float(args.initial_switch_relax),
        local_candidate_fraction=float(args.local_frac),
        local_sigma_start=float(args.local_sigma_start),
        local_sigma_end=float(args.local_sigma_end),
        min_train_size=int(args.min_train_size),
        candidate_pool_size=int(args.candidate_pool_size),
        acquisition=str(args.acquisition),
        kappa=float(args.kappa),
        xi=float(args.xi),
        mc_dropout_passes=int(args.mc_dropout_passes),
        random_state=seed,
    )

    print_run_summary(args, save_dir, optimizer_save_dir)
    print(f"Run configuration written to: {config_path}")

    df_results = run_surrogate_with_neuron(
        optimizer=optimizer,
        save_dir=save_dir,
        cell_id=CELL_ID,
        sim_time_ms=SIM_MS,
        n_cores=N_CORES,
        simulation_seed=seed,
    )

    final_csv = os.path.join(save_dir, "surrogate_results_final.csv")
    if isinstance(df_results, pd.DataFrame):
        df_results.to_csv(final_csv, index=False)

    try:
        optimizer.save_history_csv(os.path.join(save_dir, "all_simulations_with_scores.csv"))
    except Exception as exc:
        print(f"[warning] Could not save optimizer history CSV: {exc}")

    # simulate the best parameter set again and save it
    final_best_info = None
    try:
        final_best_info = run_final_best_simulation(
            optimizer=optimizer,
            save_dir=save_dir,
            cell_id=CELL_ID,
            sim_time_ms=SIM_MS,
            simulation_seed=seed,
        )
    except Exception as exc:
        print(f"[warning] Could not run/save final best-parameter simulation: {exc}")

    report_best_result(df_results, target_rate)

    print(f"\nFinal CSV saved to: {final_csv}")
    print(f"Optimizer logs saved to: {optimizer_save_dir}")

    if final_best_info is not None:
        print("\nBest-parameter simulation:")
        print(f"  Result summary : {final_best_info.get('result_summary_csv')}")
        print(f"  Vm trace CSV   : {final_best_info.get('trace_csv')}")
        print(f"  Vm plot        : {final_best_info.get('trace_plot')}")
        print(f"  Metadata JSON  : {final_best_info.get('metadata_json')}")


if __name__ == "__main__":
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    main()
