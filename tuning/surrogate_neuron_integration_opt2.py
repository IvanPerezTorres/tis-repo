"""Runs the surrogate optimization with NEURON: parallel simulation batches (results kept in input
order), chunked initial exploration, iterative refinement, and the final simulation of the best
parameter set (best_bioscore_metadata.json)."""

import os
import json
import numpy as np
import pandas as pd
import multiprocessing as mp
import matplotlib.pyplot as plt

from neuron_helpers import run_job
from surrogate_visualization import plot_surrogate_candidate_quality


_FIXED_SIMULATION_SEED = None


def set_fixed_simulation_seed(seed):
    """Synaptic seed used by every NEURON job built in this module."""
    global _FIXED_SIMULATION_SEED
    _FIXED_SIMULATION_SEED = None if seed is None else int(seed)


def build_neuron_jobs(param_dicts, save_dir, cell_id, sim_time_ms, seed_offset=0):
    """Parameter dicts -> job dicts for run_job(). Uses the seed set by set_fixed_simulation_seed()."""
    jobs = []
    for i, p in enumerate(param_dicts):
        p = p.copy()

        p["n_exc"] = p.get("n_exc", 0)
        p["n_inh"] = p.get("n_inh", 0)

        if _FIXED_SIMULATION_SEED is not None:
            p["seed"] = int(_FIXED_SIMULATION_SEED)
        else:
            p["seed"] = int(p.get("seed", 123))

        # one folder per simulation
        p["path"] = os.path.join(save_dir, f"surrogate_job_{seed_offset + i:06d}")
        os.makedirs(p["path"], exist_ok=True)

        jobs.append({
            "params": p,
            "save_dir": save_dir,
            "cell_id": cell_id,
            "sim_time_ms": sim_time_ms,
        })

    return jobs


def _run_indexed_job(payload):
    """Returns the job index with the result, so imap_unordered output can be reordered."""
    idx, job = payload
    result = run_job(job)
    return idx, result


def run_jobs_parallel(jobs, n_cores, ctx=None, progress_label=None):
    """Run jobs (neuron_helpers.run_job) on n_cores processes; results in input order."""
    if ctx is None:
        ctx = mp.get_context("spawn")

    if len(jobs) == 0:
        return []

    # single job or single core: run in this process
    if max(1, int(n_cores)) == 1 or len(jobs) == 1:
        ordered_results = []
        label = progress_label or "batch"
        for idx, job in enumerate(jobs, start=1):
            ordered_results.append(run_job(job))
            print(f"[{label}] completed {idx}/{len(jobs)} simulations")
        return ordered_results

    ordered_results = [None] * len(jobs)
    completed = 0
    label = progress_label or "batch"

    with ctx.Pool(processes=max(1, int(n_cores)), maxtasksperchild=1) as pool:
        for idx, res in pool.imap_unordered(_run_indexed_job, enumerate(jobs)):
            ordered_results[idx] = res
            completed += 1
            if completed == len(jobs) or completed % max(1, min(16, len(jobs))) == 0:
                print(f"[{label}] completed {completed}/{len(jobs)} simulations")

    return ordered_results


def _get_optimizer_history_df(optimizer):
    if hasattr(optimizer, "get_history_dataframe"):
        return optimizer.get_history_dataframe()

    rows = []
    params = getattr(optimizer, "history_params", [])
    metrics = getattr(optimizer, "history_metrics", [])
    scores = getattr(optimizer, "history_scores", [])
    for p, m, s in zip(params, metrics, scores):
        row = {}
        row.update(p)
        row.update(m)
        row["bio_score"] = s
        rows.append(row)
    return pd.DataFrame(rows)


def _save_running_results(optimizer, save_dir, filename="surrogate_results_running.csv"):
    os.makedirs(save_dir, exist_ok=True)
    df_running = _get_optimizer_history_df(optimizer)
    df_running.to_csv(os.path.join(save_dir, filename), index=False)
    return df_running


def _save_and_plot_iteration_outputs(optimizer, save_dir, iteration_number):
    """Iteration plots; errors are printed and skipped."""
    try:
        out_path = os.path.join(save_dir, f"nn_selected_real_bioscores_iter_{iteration_number}.png")
        optimizer.plot_selected_real_bioscores(out_path)
        print(f"Saved NN-selected real bioscore plot for iteration {iteration_number}")
    except Exception as exc:
        print(f"[warning] Could not save real bioscore plot for iteration {iteration_number}: {exc}")

    try:
        plot_surrogate_candidate_quality(
            optimizer,
            save_path=os.path.join(save_dir, f"surrogate_candidate_quality_iter_{iteration_number}.png"),
        )
    except Exception as exc:
        print(f"[warning] Could not save surrogate candidate quality plot for iteration {iteration_number}: {exc}")

    try:
        optimizer.plot_learning_progress(save_dir)
    except Exception as exc:
        print(f"[warning] Could not save optimization progress plot: {exc}")


def _to_1d_numeric_array(value):
    try:
        arr = np.asarray(value, dtype=float).squeeze()
    except Exception:
        return None

    if arr.ndim != 1 or arr.size < 2:
        return None
    return arr


def _extract_trace_from_result(result):
    """Time and Vm vectors from a run_job result (also searches nested dicts)."""
    if not isinstance(result, dict):
        return None, None

    time_keys = {"t", "time", "times", "time_ms", "t_ms"}
    vm_keys = {
        "v", "vm", "voltage", "voltages",
        "membrane_potential", "membrane_voltage",
        "v_m", "trace_v", "voltage_trace"
    }

    t_arr = None
    v_arr = None

    for k, v in result.items():
        kl = str(k).lower()
        if kl in time_keys and t_arr is None:
            t_arr = _to_1d_numeric_array(v)
        if kl in vm_keys and v_arr is None:
            v_arr = _to_1d_numeric_array(v)

    if t_arr is not None and v_arr is not None and len(t_arr) == len(v_arr):
        return t_arr, v_arr

    for _, v in result.items():
        if isinstance(v, dict):
            tt, vv = _extract_trace_from_result(v)
            if tt is not None and vv is not None and len(tt) == len(vv):
                return tt, vv

    return None, None


def _extract_trace_from_csv_files(search_dir):
    """Time and Vm columns from the first suitable CSV under search_dir."""
    if not os.path.isdir(search_dir):
        return None, None

    time_candidates = {"t", "time", "times", "time_ms", "t_ms"}
    vm_candidates = {
        "v", "vm", "voltage", "voltages",
        "membrane_potential", "membrane_voltage",
        "v_m", "trace_v", "voltage_trace"
    }

    for root, _, files in os.walk(search_dir):
        for fname in files:
            if not fname.lower().endswith(".csv"):
                continue
            csv_path = os.path.join(root, fname)
            try:
                df = pd.read_csv(csv_path)
            except Exception:
                continue

            cols_lower = {str(c).lower(): c for c in df.columns}
            t_col = None
            v_col = None

            for k in time_candidates:
                if k in cols_lower:
                    t_col = cols_lower[k]
                    break
            for k in vm_candidates:
                if k in cols_lower:
                    v_col = cols_lower[k]
                    break

            if t_col is None or v_col is None:
                continue

            try:
                t_arr = np.asarray(df[t_col], dtype=float)
                v_arr = np.asarray(df[v_col], dtype=float)
            except Exception:
                continue

            if t_arr.ndim == 1 and v_arr.ndim == 1 and len(t_arr) == len(v_arr) and len(t_arr) > 1:
                return t_arr, v_arr

    return None, None


def _save_membrane_trace_artifacts(time_ms, vm_mV, out_csv, out_png):
    df_trace = pd.DataFrame({
        "time_ms": np.asarray(time_ms, dtype=float),
        "membrane_potential_mV": np.asarray(vm_mV, dtype=float),
    })
    df_trace.to_csv(out_csv, index=False)

    plt.figure(figsize=(10, 4))
    plt.plot(df_trace["time_ms"], df_trace["membrane_potential_mV"])
    plt.xlabel("Time (ms)")
    plt.ylabel("Membrane potential (mV)")
    plt.title("Best bioscore simulation membrane potential")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()

    return df_trace


# Optimization loop
def run_surrogate_with_neuron(
    optimizer,
    save_dir,
    cell_id,
    sim_time_ms,
    n_cores=None,
    simulation_seed=None,
):
    """
    Surrogate optimization with NEURON simulations run in parallel batches.
    Stage 1: initial exploration in chunks, stopped early once the stop score is reached.
    Stage 2: N_iterations rounds of surrogate training and batch suggestion.
    """
    if n_cores is None:
        n_cores = max(1, int(os.cpu_count()))

    set_fixed_simulation_seed(simulation_seed)
    ctx = mp.get_context("spawn")
    os.makedirs(save_dir, exist_ok=True)

    print("\n============================================================")
    print("Starting surrogate optimization with parallel NEURON jobs")
    print(f"save_dir        : {save_dir}")
    print(f"cell_id         : {cell_id}")
    print(f"sim_time_ms     : {sim_time_ms}")
    print(f"n_cores         : {n_cores}")
    print(f"simulation_seed : {simulation_seed}")
    print("============================================================")

    # Stage 1: initial exploration
    print(f"\n=== Stage 1: Initial exploration (max {optimizer.N_initial} samples) ===")

    seed_offset = 0
    total_initial_completed = 0

    if hasattr(optimizer, "iter_initial_parameter_batches"):
        initial_batches = optimizer.iter_initial_parameter_batches()
    else:
        initial_batches = [optimizer.sample_initial_parameters()]

    for batch_idx, initial_params in enumerate(initial_batches, start=1):
        if len(initial_params) == 0:
            continue

        print(
            f"\n[Initial batch {batch_idx}] launching {len(initial_params)} simulations "
            f"(completed so far: {total_initial_completed})"
        )

        jobs = build_neuron_jobs(
            initial_params,
            save_dir,
            cell_id,
            sim_time_ms,
            seed_offset=seed_offset,
        )
        initial_metrics = run_jobs_parallel(
            jobs,
            n_cores=n_cores,
            ctx=ctx,
            progress_label=f"initial-{batch_idx}",
        )

        if hasattr(optimizer, "register_batch_results"):
            summary = optimizer.register_batch_results(initial_params, initial_metrics, source="initial")
        else:
            optimizer.update_after_simulation(initial_params, initial_metrics)
            summary = {"stop_initial_phase": False, "best_score": None, "best_params": None}

        total_initial_completed += len(initial_params)
        seed_offset += len(initial_params)

        best_score = summary.get("best_score", None)
        print(
            f"[Initial batch {batch_idx}] total completed: {total_initial_completed} | "
            f"best_score: {best_score}"
        )

        _save_running_results(optimizer, save_dir)

        if hasattr(optimizer, "can_train_surrogate") and optimizer.can_train_surrogate():
            optimizer.train_surrogate()

        if summary.get("stop_initial_phase", False):
            print("[Initial phase] early-stop criterion reached. Switching to local refinement.")
            break

    try:
        optimizer.train_surrogate()
    except Exception as exc:
        print(f"[warning] Surrogate training after initial stage failed/skipped: {exc}")

    # Stage 2: surrogate-guided refinement
    print(f"\n=== Stage 2: Iterative surrogate refinement ({optimizer.N_iterations} iterations) ===")

    for it in range(optimizer.N_iterations):
        print(f"\n=== Surrogate Iteration {it + 1}/{optimizer.N_iterations} ===")

        optimizer.train_surrogate()

        if hasattr(optimizer, "suggest_batch"):
            next_params = optimizer.suggest_batch(batch_size=getattr(optimizer, "N_batch", None))
        else:
            next_params = optimizer.select_next_batch()

        if not next_params:
            print("[Iterative phase] No candidates returned by optimizer. Stopping early.")
            break

        print(f"[Iteration {it + 1}] launching {len(next_params)} parallel simulations")
        jobs = build_neuron_jobs(
            next_params,
            save_dir,
            cell_id,
            sim_time_ms,
            seed_offset=seed_offset,
        )
        iter_metrics = run_jobs_parallel(
            jobs,
            n_cores=n_cores,
            ctx=ctx,
            progress_label=f"iter-{it + 1}",
        )

        if hasattr(optimizer, "register_batch_results"):
            summary = optimizer.register_batch_results(next_params, iter_metrics, source="iterative")
        else:
            summary = optimizer.update_after_simulation(next_params, iter_metrics)

        seed_offset += len(next_params)

        batch_scores = summary.get("batch_scores", []) if isinstance(summary, dict) else []
        best_score = summary.get("best_score", None) if isinstance(summary, dict) else None
        if batch_scores:
            print(
                f"[Iteration {it + 1}] batch best={min(batch_scores):.6f}, "
                f"batch mean={sum(batch_scores)/len(batch_scores):.6f}, overall best={best_score}"
            )
        else:
            print(f"[Iteration {it + 1}] overall best={best_score}")

        _save_running_results(optimizer, save_dir)
        _save_and_plot_iteration_outputs(optimizer, save_dir, it + 1)

    df_final = _get_optimizer_history_df(optimizer)
    final_csv = os.path.join(save_dir, "surrogate_results_final.csv")
    df_final.to_csv(final_csv, index=False)

    print("\n=== Surrogate Optimization Complete ===")
    print(f"Total simulations: {len(df_final)}")
    print(f"Final results saved to: {final_csv}")
    return df_final


def run_final_best_simulation(
    optimizer,
    save_dir,
    cell_id,
    sim_time_ms,
    simulation_seed=None,
):
    """
    Simulate the best parameter set again and save a summary CSV, the Vm trace (CSV, PNG) and
    best_bioscore_metadata.json.
    """
    os.makedirs(save_dir, exist_ok=True)
    set_fixed_simulation_seed(simulation_seed)

    best_params = None
    best_score = None

    try:
        best_params = optimizer.get_best_so_far()
    except Exception:
        best_params = None

    try:
        best_score = optimizer.get_best_score()
    except Exception:
        best_score = None

    if best_params is None:
        try:
            df_hist = _get_optimizer_history_df(optimizer)
            if df_hist is not None and len(df_hist) > 0 and "bio_score" in df_hist.columns:
                row = df_hist.loc[df_hist["bio_score"].astype(float).idxmin()]
                param_names = list(optimizer.param_space.bounds.keys())
                best_params = {k: float(row[k]) for k in param_names if k in row.index}
                best_score = float(row["bio_score"])
        except Exception:
            best_params = None

    if best_params is None:
        raise RuntimeError("Could not recover best parameters for final simulation.")

    final_dir = os.path.join(save_dir, "best_bioscore_final_simulation")
    os.makedirs(final_dir, exist_ok=True)

    jobs = build_neuron_jobs(
        [best_params],
        save_dir=final_dir,
        cell_id=cell_id,
        sim_time_ms=sim_time_ms,
        seed_offset=0,
    )

    results = run_jobs_parallel(
        jobs,
        n_cores=1,
        progress_label="Final best bioscore simulation",
    )

    if not results:
        raise RuntimeError("Final best simulation returned no result.")

    result = results[0]
    job_dir = jobs[0]["params"].get("path", final_dir)

    summary_csv = os.path.join(final_dir, "best_bioscore_result_summary.csv")
    try:
        if isinstance(result, dict):
            serializable_row = {}
            for k, v in result.items():
                if isinstance(v, (dict, list, tuple, np.ndarray)):
                    serializable_row[k] = repr(v)
                else:
                    serializable_row[k] = v
            pd.DataFrame([serializable_row]).to_csv(summary_csv, index=False)
        else:
            pd.DataFrame([{"result_repr": repr(result)}]).to_csv(summary_csv, index=False)
    except Exception:
        pd.DataFrame([{"result_repr": repr(result)}]).to_csv(summary_csv, index=False)

    t_arr, v_arr = _extract_trace_from_result(result)
    if t_arr is None or v_arr is None:
        t_arr, v_arr = _extract_trace_from_csv_files(job_dir)
    if (t_arr is None or v_arr is None) and os.path.isdir(final_dir):
        t_arr, v_arr = _extract_trace_from_csv_files(final_dir)

    trace_csv = os.path.join(final_dir, "best_bioscore_membrane_potential.csv")
    trace_png = os.path.join(final_dir, "best_bioscore_membrane_potential.png")

    if t_arr is not None and v_arr is not None and len(t_arr) == len(v_arr):
        _save_membrane_trace_artifacts(
            time_ms=t_arr,
            vm_mV=v_arr,
            out_csv=trace_csv,
            out_png=trace_png,
        )
    else:
        pd.DataFrame([
            {
                "message": "Membrane trace could not be extracted automatically from the final simulation output."
            }
        ]).to_csv(trace_csv, index=False)

    meta_path = os.path.join(final_dir, "best_bioscore_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_score": None if best_score is None else float(best_score),
                "best_parameters": {
                    k: (float(v) if isinstance(v, (int, float, np.number)) else repr(v))
                    for k, v in best_params.items()
                },
                "simulation_seed": None if simulation_seed is None else int(simulation_seed),
                "summary_csv": summary_csv,
                "trace_csv": trace_csv,
                "trace_plot": trace_png,
                "job_dir": job_dir,
            },
            f,
            indent=2,
        )

    return {
        "result_summary_csv": summary_csv,
        "trace_csv": trace_csv,
        "trace_plot": trace_png,
        "metadata_json": meta_path,
        "best_score": best_score,
        "best_parameters": best_params,
    }