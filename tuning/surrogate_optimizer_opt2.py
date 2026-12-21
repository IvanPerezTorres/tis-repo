
"""Surrogate optimizer: parameter space, biological score, neural-network surrogate with
MC-dropout uncertainty, and batch selection (chunked initial exploration, then local refinement)."""

import os
import math
import numpy as np
import pandas as pd
from scipy.stats.qmc import LatinHypercube
from scipy.stats import norm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader


# Parameter space
class ParameterSpace:
    """
    bounds = {name: (low, high)} in physical units; transform[name] is "linear" or "log".
    sample_*() returns physical parameter dicts (NEURON input); to_array() returns
    features in [0, 1] (surrogate input).
    """

    def __init__(self, bounds: dict, transform: dict = None):
        self.bounds = bounds
        self.names = list(bounds.keys())
        self.transform = transform or {n: "linear" for n in self.names}
        # lets SurrogateModel know that to_array() is already unit-scaled
        self.outputs_unit_features = True

    # unit <-> physical helpers (per-dimension)
    @staticmethod
    def _to_unit_linear(x, lo, hi):
        return (x - lo) / (hi - lo)

    @staticmethod
    def _from_unit_linear(u, lo, hi):
        return lo + u * (hi - lo)

    @staticmethod
    def _to_unit_log(x, lo, hi):
        lo_, hi_ = np.log10(lo), np.log10(hi)
        return (np.log10(x) - lo_) / (hi_ - lo_)

    @staticmethod
    def _from_unit_log(u, lo, hi):
        lo_, hi_ = np.log10(lo), np.log10(hi)
        return 10 ** (lo_ + u * (hi_ - lo_))

    def _from_unit_vec(self, uvec):
        out = {}
        for i, name in enumerate(self.names):
            lo, hi = self.bounds[name]
            tfm = self.transform.get(name, "linear")
            if tfm == "log":
                out[name] = float(self._from_unit_log(uvec[i], lo, hi))
            else:
                out[name] = float(self._from_unit_linear(uvec[i], lo, hi))
        return out

    def clip_physical(self, params: dict):
        """Clip a parameter dict to the bounds."""
        out = {}
        for name in self.names:
            lo, hi = self.bounds[name]
            x = float(params[name])
            if self.transform.get(name, "linear") == "log":
                x = max(x, max(lo, 1e-15))
            out[name] = float(np.clip(x, lo, hi))
        return out

    # candidate generation
    def sample_lhs(self, n=1, seed=123):
        """Latin hypercube sample in unit space, mapped to physical units."""
        sampler = LatinHypercube(d=len(self.names), seed=seed)
        U = sampler.random(n)
        return [self._from_unit_vec(u) for u in U]

    def sample_random(self, n=1, rng=None):
        """Uniform random sample in unit space, mapped to physical units."""
        if rng is None:
            U = np.random.rand(n, len(self.names))
        else:
            U = rng.random((n, len(self.names)))
        return [self._from_unit_vec(u) for u in U]

    def sample_local(self, center_params, n=1, sigma=0.10, rng=None):
        """Gaussian sample around `center` in unit space (sigma in unit coordinates)."""
        center_u = self.to_array([center_params])[0]
        if rng is None:
            U = np.random.normal(loc=center_u, scale=sigma, size=(n, len(self.names)))
        else:
            U = rng.normal(loc=center_u, scale=sigma, size=(n, len(self.names)))
        U = np.clip(U, 0.0, 1.0)
        return [self._from_unit_vec(u) for u in U]

    # features for surrogate
    def to_array(self, params_list):
        """Parameter dicts -> features in [0, 1]."""
        X = []
        for p in params_list:
            u = []
            for name in self.names:
                lo, hi = self.bounds[name]
                x = float(p[name])
                tfm = self.transform.get(name, "linear")
                if tfm == "log":
                    x = max(x, max(lo, 1e-15))
                    u.append(self._to_unit_log(x, lo, hi))
                else:
                    u.append(self._to_unit_linear(x, lo, hi))
            X.append(u)
        return np.array(X, dtype=np.float32)


# Biological score
# weight on |FR - target| (Hz); also used for the early-stop threshold
RATE_ERROR_WEIGHT = 10.0

# True  -> silent runs are always scored worse than any spiking run, with a
#          graded term (mean Vm), and very large rate errors are log-compressed.
# False -> silent runs score 50 + 5*|0 - target|.
USE_NEW_SILENT_PENALTY = True

SILENT_BASE_SCORE = 500.0    # must exceed the worst realistic spiking score
SILENT_VM_REF_MV = -50.0     # mean Vm at/above this adds no graded penalty
RATE_ERR_LINEAR_HZ = 20.0    # |FR-target| beyond this is log-compressed
RATE_ERR_LOG_SCALE = 40.0


def _rate_error_term(fr, target_rate):
    d = abs(fr - target_rate)
    if not USE_NEW_SILENT_PENALTY or d <= RATE_ERR_LINEAR_HZ:
        return RATE_ERROR_WEIGHT * d
    # continuous at d = RATE_ERR_LINEAR_HZ, then grows slowly
    return (RATE_ERROR_WEIGHT * RATE_ERR_LINEAR_HZ
            + RATE_ERR_LOG_SCALE * math.log(d / RATE_ERR_LINEAR_HZ))


def compute_bio_score(metrics_row, target_rate, validate_fn, cell_id):
    """
    Lower is better.
    Spiking run: RATE_ERROR_WEIGHT*|FR-target| + 5*(number of failed checks).
    Silent run:  SILENT_BASE_SCORE + (SILENT_VM_REF_MV - mean Vm), capped at 60.
    """
    fr = metrics_row.get("firing_rate_Hz", np.nan)

    # silent run
    if (not np.isfinite(fr)) or (fr <= 0.0):
        if not USE_NEW_SILENT_PENALTY:
            return 50.0 + 5 * abs((0.0 if not np.isfinite(fr) else fr) - target_rate)

        vm = metrics_row.get("vm_mean_mV", np.nan)
        try:
            vm = float(vm)
        except (TypeError, ValueError):
            vm = np.nan
        graded = max(0.0, SILENT_VM_REF_MV - vm) if np.isfinite(vm) else 40.0
        return SILENT_BASE_SCORE + min(graded, 60.0)

    rate_error = _rate_error_term(float(fr), float(target_rate))
    checks = validate_fn(metrics_row, target_rate, cell_id)

    penalty = 0
    for k, v in checks.items():
        if k == "VALID":
            continue
        if v is False:
            penalty += 5

    return rate_error + penalty


# Neural-network surrogate
class TorchSurrogateModel(nn.Module):
    """Feed-forward network predicting the bio score."""

    def __init__(self, input_dim, hidden_sizes=(128, 128, 64, 32), dropout=0.10):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class SurrogateModel:
    """fit/predict around SurrogateNN, with MC-dropout uncertainty."""

    def __init__(self, param_space, device=None):
        self.param_space = param_space
        self.input_dim = len(param_space.names)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = TorchSurrogateModel(self.input_dim).to(self.device)
        self.trained = False

        # training config
        self.lr = 5e-4
        self.batch_size = 64
        self.epochs = 400
        self.weight_decay = 1e-6
        self.train_losses = []

        # no extra scaling when the features are already in [0, 1]
        self._paramspace_outputs_unit = getattr(self.param_space, "outputs_unit_features", False)
        if not self._paramspace_outputs_unit:
            self.lows = np.array([param_space.bounds[n][0] for n in param_space.names], dtype=np.float32)
            self.highs = np.array([param_space.bounds[n][1] for n in param_space.names], dtype=np.float32)
            self.rng = np.clip(self.highs - self.lows, 1e-12, None)

    # utils
    def _to_unit(self, X: np.ndarray) -> np.ndarray:
        if self._paramspace_outputs_unit:
            return X
        return (X - self.lows) / self.rng

    # fit
    def fit(self, params_list, scores):
        if len(params_list) == 0:
            return

        X = self.param_space.to_array(params_list)
        X = self._to_unit(X)
        y = np.array(scores, dtype=np.float32).reshape(-1, 1)

        X_tensor = torch.tensor(X, device=self.device)
        y_tensor = torch.tensor(y, device=self.device)

        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=min(self.batch_size, len(dataset)), shuffle=True)

        optimizer = optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        criterion = nn.SmoothL1Loss()

        self.train_losses = []
        self.model.train()
        for _ in range(self.epochs):
            epoch_loss = 0.0
            for xb, yb in loader:
                optimizer.zero_grad(set_to_none=True)
                pred = self.model(xb)
                loss = criterion(pred, yb)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            epoch_loss /= max(1, len(loader))
            self.train_losses.append(epoch_loss)

        self.trained = True

    # predict
    def predict(self, params_list):
        """Predicted bio score (dropout off)."""
        if len(params_list) == 0:
            return np.array([], dtype=np.float32)
        X = self.param_space.to_array(params_list)
        X = self._to_unit(X)
        X_tensor = torch.tensor(X, device=self.device)
        self.model.eval()
        with torch.no_grad():
            preds = self.model(X_tensor).cpu().numpy().flatten()
        return preds

    def predict_mean_std(self, params_list, T: int = 20):
        """Mean and std over T forward passes with dropout on."""
        if len(params_list) == 0:
            return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

        X = self.param_space.to_array(params_list)
        X = self._to_unit(X)
        X_tensor = torch.tensor(X, device=self.device)

        preds = []
        self.model.train()  # keep dropout active
        with torch.no_grad():
            for _ in range(max(2, int(T))):
                preds.append(self.model(X_tensor).cpu().numpy().flatten())
        P = np.vstack(preds)
        mu = P.mean(axis=0)
        sigma = np.maximum(P.std(axis=0), 1e-8)
        return mu, sigma

    # diagnostics
    def plot_learning_curve(self, save_path):
        import matplotlib.pyplot as plt
        if not self.train_losses:
            print("No training losses to plot.")
            return
        plt.figure(figsize=(8, 4))
        plt.plot(self.train_losses, label="Training Loss", linewidth=2)
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Surrogate Model Training Curve")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
        plt.close()


# PCA (diagnostics)
from sklearn.decomposition import PCA


class PCAMapper:
    def __init__(self, n_components=3):
        self.pca = PCA(n_components=n_components)
        self.fitted = False

    def fit(self, params_list, param_space):
        X = param_space.to_array(params_list)
        self.pca.fit(X)
        self.fitted = True

    def transform(self, params_list, param_space):
        X = param_space.to_array(params_list)
        return self.pca.transform(X)


# Optimizer: chunked initial exploration, then local refinement around the best point
class SurrogateOptimizer:
    """
    Batch optimizer. It does not run simulations: it returns batches of parameter dicts, and the
    runner calls register_batch_results() once per completed batch.

    Initial exploration: up to N_initial points, evaluated in chunks of initial_eval_chunk and
    stopped once a point reaches the stop score.
    Iterative phase: train the surrogate and sample mostly around the current best point, with a
    small share of global candidates.
    """

    def __init__(
        self,
        param_space,
        target_rate,
        validate_fn,
        cell_id,
        N_initial=1000,
        N_iterations=15,
        N_batch=200,
        save_dir="surrogate_logs",
        # early stop of the initial exploration and local refinement
        initial_eval_chunk=32,
        initial_stop_score=None,
        initial_stop_relax=0.10,
        local_candidate_fraction=0.90,
        local_sigma_start=0.12,
        local_sigma_end=0.04,
        min_train_size=64,
        candidate_pool_size=10000,
        acquisition="lcb",
        kappa=1.5,
        xi=0.01,
        mc_dropout_passes=20,
        random_state=None,
    ):
        self.param_space = param_space
        self.target_rate = float(target_rate)
        self.validate_fn = validate_fn
        self.cell_id = cell_id

        self.N_initial = int(N_initial)
        self.N_iterations = int(N_iterations)
        self.N_batch = int(N_batch)
        self.save_dir = save_dir

        self.initial_eval_chunk = int(initial_eval_chunk)
        self.initial_stop_score = initial_stop_score
        self.initial_stop_relax = max(0.0, float(initial_stop_relax))
        self.local_candidate_fraction = float(local_candidate_fraction)
        self.local_sigma_start = float(local_sigma_start)
        self.local_sigma_end = float(local_sigma_end)
        self.min_train_size = int(min_train_size)
        self.candidate_pool_size = int(candidate_pool_size)
        self.acquisition = str(acquisition).lower()
        self.kappa = float(kappa)
        self.xi = float(xi)
        self.mc_dropout_passes = int(mc_dropout_passes)

        self.rng = np.random.default_rng(random_state)

        # histories / optimization state
        self.history_params = []
        self.history_scores = []
        self.history_metrics = []

        self.history_predicted_batch_scores = []
        self.history_predicted_batch_std = []
        self.history_suggested_candidates = []
        self.history_suggested_pred_scores = []
        self.history_selected_real_scores = []

        self.best_params = None
        self.best_score = np.inf
        self.best_metrics = None

        self.initial_candidates = None
        self.initial_phase_done = False
        self.stop_initial_phase = False
        self.completed_iterations = 0

        self.surrogate = SurrogateModel(param_space)

    # initial exploration
    def sample_initial_parameters(self):
        """Generate the full initial design (max size N_initial)."""
        if self.initial_candidates is None:
            self.initial_candidates = self.param_space.sample_lhs(self.N_initial)
        return list(self.initial_candidates)

    def iter_initial_parameter_batches(self):
        """Yield the initial design in chunks of initial_eval_chunk."""
        all_params = self.sample_initial_parameters()
        for start in range(0, len(all_params), self.initial_eval_chunk):
            if self.stop_initial_phase:
                break
            yield all_params[start : start + self.initial_eval_chunk]
        self.initial_phase_done = True

    def get_initial_batches(self):
        """The initial chunks as a list."""
        return list(self.iter_initial_parameter_batches())

    def get_initial_stop_score(self):
        """
        initial_stop_score if given, otherwise RATE_ERROR_WEIGHT * relative_tol * target_rate
        (the score of a run with that rate error and no failed checks).
        """
        if self.initial_stop_score is not None:
            return float(self.initial_stop_score)
    
        relative_tol = 0.1
        return RATE_ERROR_WEIGHT * (relative_tol * float(self.target_rate))


    def get_effective_initial_stop_score(self):
        """Stop score x (1 + initial_stop_relax)."""
        threshold = self.get_initial_stop_score()
        if threshold is None:
            return None

        threshold = float(threshold)
        if not np.isfinite(threshold):
            return None

        if threshold == 0.0:
            return 0.0

        return threshold * (1.0 + self.initial_stop_relax)


    # state accessors
    def get_best_so_far(self):
        if len(self.history_scores) == 0:
            return None
        return self.best_params

    def get_best_metrics(self):
        return self.best_metrics

    def get_best_score(self):
        if len(self.history_scores) == 0:
            return None
        return float(self.best_score)

    def can_train_surrogate(self):
        return len(self.history_scores) >= self.min_train_size

    def current_local_sigma(self):
        if self.N_iterations <= 1:
            return self.local_sigma_end
        t = min(1.0, self.completed_iterations / max(1, self.N_iterations - 1))
        return self.local_sigma_start + t * (self.local_sigma_end - self.local_sigma_start)

    def should_stop_initial_search(self):
        threshold = self.get_effective_initial_stop_score()
        if threshold is None:
            return False
        if self.stop_initial_phase:
            return True
        best_score = self.get_best_score()
        return (best_score is not None) and (best_score <= threshold)

    # bookkeeping after a parallel batch has completed
    def register_batch_results(self, param_dicts, metrics, source="iterative"):
        """
        Score a completed batch and add it to the history. source is "initial" or "iterative".
        Returns {best_score, best_params, stop_initial_phase, batch_scores}.
        """
        batch_scores = []
        stop_threshold = self.get_effective_initial_stop_score()

        for p, m in zip(param_dicts, metrics):
            score = float(compute_bio_score(m, self.target_rate, self.validate_fn, self.cell_id))
            self.history_params.append(dict(p))
            self.history_scores.append(score)
            self.history_metrics.append(dict(m))
            batch_scores.append(score)

            if score < self.best_score:
                self.best_score = score
                self.best_params = dict(p)
                self.best_metrics = dict(m)

            if source == "initial" and score <= stop_threshold:
                self.stop_initial_phase = True

        if source != "initial":
            self.history_selected_real_scores.append(batch_scores)
            self.completed_iterations += 1

        return {
            "best_score": self.get_best_score(),
            "best_params": self.get_best_so_far(),
            "stop_initial_phase": self.stop_initial_phase,
            "batch_scores": batch_scores,
        }

    # alias
    def update_after_simulation(self, param_dicts, metrics):
        return self.register_batch_results(param_dicts, metrics, source="iterative")

    # candidate generation (global + local)
    def propose_exploitation_candidates(self, n):
        """Candidates around the current best point (unit space)."""
        if self.best_params is None or n <= 0:
            return [] if n <= 0 else self.param_space.sample_random(n, rng=self.rng)
        sigma = self.current_local_sigma()
        return self.param_space.sample_local(self.best_params, n=n, sigma=sigma, rng=self.rng)

    def propose_candidates_hybrid(self, N_candidates=10000, exploration_ratio=None):
        """Global + local candidates; exploration_ratio defaults to 1 - local_candidate_fraction."""
        if exploration_ratio is None:
            exploration_ratio = max(0.0, 1.0 - self.local_candidate_fraction)

        n_explore = int(N_candidates * exploration_ratio)
        n_exploit = max(0, N_candidates - n_explore)
        return (
            self.param_space.sample_random(n_explore, rng=self.rng)
            + self.propose_exploitation_candidates(n_exploit)
        )

    def generate_candidate_pool(self, n_candidates=None):
        """Mostly global before a good point is found, mostly local afterwards."""
        if n_candidates is None:
            n_candidates = self.candidate_pool_size

        if self.best_params is None:
            return self.param_space.sample_random(n_candidates, rng=self.rng)

        n_local = int(self.local_candidate_fraction * n_candidates)
        n_global = max(0, n_candidates - n_local)
        sigma = self.current_local_sigma()

        local_candidates = self.param_space.sample_local(
            self.best_params, n=n_local, sigma=sigma, rng=self.rng
        )
        global_candidates = self.param_space.sample_random(n_global, rng=self.rng)
        return local_candidates + global_candidates

    # acquisition
    def _acquisition_values(self, mu, sigma):
        """Acquisition values (lower is better): greedy, lcb, ei or pi."""
        mode = self.acquisition
        mu = np.asarray(mu, dtype=float)
        sigma = np.maximum(np.asarray(sigma, dtype=float), 1e-8)

        if mode == "greedy":
            return mu

        if mode == "lcb":
            return mu - self.kappa * sigma

        # incumbent for improvement-based rules
        if np.isfinite(self.best_score):
            f_best = float(self.best_score)
        elif len(self.history_scores) > 0:
            f_best = float(np.min(self.history_scores))
        else:
            f_best = float(np.min(mu))

        improvement = f_best - mu - self.xi
        z = improvement / sigma

        if mode == "ei":
            ei = improvement * norm.cdf(z) + sigma * norm.pdf(z)
            return -ei  # minimize negative EI => maximize EI

        if mode == "pi":
            pi = norm.cdf(z)
            return -pi  # minimize negative PI => maximize PI

        return mu - self.kappa * sigma

    def select_batch_from_pool(self, candidate_pool, batch_size=None, return_predictions=False):
        """Next batch from a candidate pool."""
        if batch_size is None:
            batch_size = self.N_batch

        if len(candidate_pool) == 0:
            return [] if not return_predictions else ([], np.array([]), np.array([]))

        # no surrogate yet -> random subset
        if (not self.can_train_surrogate()) or (not self.surrogate.trained):
            idx = np.arange(len(candidate_pool))
            self.rng.shuffle(idx)
            idx = idx[: min(batch_size, len(candidate_pool))]
            batch = [candidate_pool[i] for i in idx]
            if return_predictions:
                mu = np.full(len(batch), np.nan)
                sigma = np.full(len(batch), np.nan)
                return batch, mu, sigma
            return batch

        mu, sigma = self.surrogate.predict_mean_std(candidate_pool, T=self.mc_dropout_passes)
        acq = self._acquisition_values(mu, sigma)
        order = np.argsort(acq)[: min(batch_size, len(candidate_pool))]
        batch = [candidate_pool[i] for i in order]
        batch_mu = mu[order]
        batch_sigma = sigma[order]

        if return_predictions:
            return batch, batch_mu, batch_sigma
        return batch

    def suggest_batch(self, candidate_pool_size=None, batch_size=None):
        """Next batch of parameter dicts in the iterative phase."""
        pool = self.generate_candidate_pool(candidate_pool_size)
        batch, batch_mu, batch_sigma = self.select_batch_from_pool(
            pool, batch_size=batch_size, return_predictions=True
        )

        self.history_suggested_candidates.append(batch)
        self.history_suggested_pred_scores.append(list(batch_mu))
        self.history_predicted_batch_scores.append(list(batch_mu))
        self.history_predicted_batch_std.append(list(batch_sigma))
        return batch

    # training / diagnostics
    def train_surrogate(self):
        """Train once at least min_train_size simulations are available."""
        if not self.can_train_surrogate():
            print(
                f"[SurrogateOptimizer] Skipping surrogate training: "
                f"need at least {self.min_train_size} completed simulations, "
                f"have {len(self.history_scores)}."
            )
            return

        self.surrogate.fit(self.history_params, self.history_scores)
        curve_path = os.path.join(self.save_dir, "surrogate_training_curve.png")
        self.surrogate.plot_learning_curve(curve_path)

    def plot_learning_progress(self, save_dir=None):
        import matplotlib.pyplot as plt

        if save_dir is None:
            save_dir = self.save_dir
        os.makedirs(save_dir, exist_ok=True)

        if len(self.history_scores) == 0:
            return

        scores = np.asarray(self.history_scores, dtype=float)
        best_so_far = np.minimum.accumulate(scores)

        plt.figure(figsize=(8, 4))
        plt.plot(np.arange(1, len(scores) + 1), scores, alpha=0.35, label="Real bioscore")
        plt.plot(np.arange(1, len(best_so_far) + 1), best_so_far, linewidth=2.0, label="Best so far")
        plt.xlabel("Completed simulations")
        plt.ylabel("Bioscore")
        plt.title("Optimization progress")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "optimization_progress.png"))
        plt.close()

    def plot_selected_real_bioscores(self, save_path):
        import matplotlib.pyplot as plt

        if not self.history_selected_real_scores:
            print("No iterative batches recorded yet.")
            return

        means = [float(np.mean(scores)) for scores in self.history_selected_real_scores]
        mins = [float(np.min(scores)) for scores in self.history_selected_real_scores]
        x = np.arange(1, len(means) + 1)

        plt.figure(figsize=(8, 4))
        plt.plot(x, means, marker="o", label="Batch mean real bioscore")
        plt.plot(x, mins, marker="s", label="Batch best real bioscore")
        plt.xlabel("Iteration")
        plt.ylabel("Bioscore")
        plt.title("Real bioscores for selected batches")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
        plt.close()

    # export helpers
    def get_history_dataframe(self):
        rows = []
        for p, m, s in zip(self.history_params, self.history_metrics, self.history_scores):
            row = {**p, **m}
            row["bio_score"] = s
            rows.append(row)
        return pd.DataFrame(rows)

    def save_history_csv(self, save_path=None):
        if save_path is None:
            save_path = os.path.join(self.save_dir, "all_simulations.csv")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        df = self.get_history_dataframe()
        df.to_csv(save_path, index=False)
        return save_path
