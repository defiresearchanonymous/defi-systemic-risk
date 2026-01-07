from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Callable, Dict, Hashable, Iterable, List, Optional, Tuple
import math
sys.path.append(str(Path(__file__).resolve().parents[1]))
from constants import DATA_PATH, RESULTS_PATH

def _to_numpy_and_labels(
    W: np.ndarray | pd.DataFrame,
    node_labels: Optional[Iterable[str]] = None,
) -> Tuple[np.ndarray, List[str]]:
    if isinstance(W, pd.DataFrame):
        arr = W.values.astype(float)
        labels = list(W.index)
    else:
        arr = np.asarray(W, dtype=float)
        n = arr.shape[0]
        if node_labels is not None:
            labels = list(node_labels)
            if len(labels) != n:
                raise ValueError(
                    f"Length of node_labels ({len(labels)}) "
                    f"does not match W.shape[0] ({n})."
                )
        else:
            labels = [f"node_{i}" for i in range(n)]
    if arr.shape[0] != arr.shape[1]:
        raise ValueError(f"W must be square; got shape {arr.shape}")
    return arr, labels


def _symmetrize(W: np.ndarray) -> np.ndarray:
    return 0.5 * (W + W.T)

def compute_eigenvector_sis(
    W: np.ndarray | pd.DataFrame,
    node_labels: Optional[Iterable[str]] = None,
    positive_only: bool = True,
    normalize: bool = True,
) -> pd.Series:

    W_arr, labels = _to_numpy_and_labels(W, node_labels)
    W_sym = _symmetrize(W_arr)

    if positive_only:
        W_eff = np.where(W_sym > 0, W_sym, 0.0)
    else:
        W_eff = W_sym

    if np.allclose(W_eff, 0.0):
        return pd.Series(0.0, index=labels, name="RCS_eigenvector")

    vals, vecs = np.linalg.eigh(W_eff)
    idx_max = np.argmax(vals)
    v = np.abs(vecs[:, idx_max]) 

    if normalize:
        s = v.sum()
        if s > 0:
            v = v / s

    return pd.Series(v, index=labels, name="RCS_eigenvector")

def compute_strong_degree_sis(
    W: np.ndarray | pd.DataFrame,
    node_labels: Optional[Iterable[str]] = None,
    threshold: float = 0.5,
    use_abs: bool = True,
    normalize: bool = True,
) -> pd.Series:
  
    W_arr, labels = _to_numpy_and_labels(W, node_labels)
    W_sym = _symmetrize(W_arr)

    if use_abs:
        mask = np.abs(W_sym) > threshold
    else:
        mask = W_sym > threshold

    np.fill_diagonal(mask, False)

    strong_deg = mask.sum(axis=1).astype(float)

    if normalize:
        total = strong_deg.sum()
        if total > 0:
            strong_deg = strong_deg / total

    return pd.Series(strong_deg, index=labels, name="RCS_strong_degree")

def compute_strength_sis(
    W: np.ndarray | pd.DataFrame,
    node_labels: Optional[Iterable[str]] = None,
    positive_only: bool = False,
    use_abs: bool = True,
    normalize: bool = True,
) -> pd.Series:

    W_arr, labels = _to_numpy_and_labels(W, node_labels)
    W_sym = _symmetrize(W_arr)

    if positive_only:
        W_eff = np.where(W_sym > 0, W_sym, 0.0)
    else:
        W_eff = W_sym

    if use_abs:
        W_eff = np.abs(W_eff)

    np.fill_diagonal(W_eff, 0.0)
    strength = W_eff.sum(axis=1)

    if normalize:
        total = strength.sum()
        if total > 0:
            strength = strength / total

    return pd.Series(strength, index=labels, name="RCS_strength")

def compute_delta_sri_sis(
    W: np.ndarray | pd.DataFrame,
    sri_func: Callable[[np.ndarray], float],
    node_labels: Optional[Iterable[str]] = None,
    normalize: bool = True,
) -> pd.Series:

    W_arr, labels = _to_numpy_and_labels(W, node_labels)
    n = W_arr.shape[0]

    baseline_sri = float(sri_func(W_arr))
    sis = np.zeros(n, dtype=float)

    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        W_minus_i = W_arr[mask][:, mask]
        cfi_minus = float(sri_func(W_minus_i))

        diff = baseline_cfi - cfi_minus
        if normalize and abs(baseline_cfi) > 1e-12:
            rcs[i] = diff / baseline_cfi
        else:
            rcs[i] = diff

    return pd.Series(rcs, index=labels, name="RCS_delta_CFI")

@dataclass
class ShapleyConfig:
    n_samples: int = 200
    random_state: Optional[int] = 0

def compute_shapley_rcs(
    W: np.ndarray | pd.DataFrame,
    cfi_func: Callable[[np.ndarray], float],
    node_labels: Optional[Iterable[str]] = None,
    config: Optional[ShapleyConfig] = None,
) -> pd.Series:

    if config is None:
        config = ShapleyConfig()

    W_arr, labels = _to_numpy_and_labels(W, node_labels)
    n = W_arr.shape[0]

    rng = np.random.RandomState(config.random_state) if config.random_state is not None else np.random
    shapley = np.zeros(n, dtype=float)

    all_idx = np.arange(n)

    for s in range(config.n_samples):
        perm = rng.permutation(all_idx)
        prev_cfi = 0.0
        current_set_idx: List[int] = []

        for k in range(n):
            i = perm[k]
            current_set_idx.append(i)
            idx_array = np.array(current_set_idx, dtype=int)
            W_sub = W_arr[idx_array][:, idx_array]
            cfi_sub = float(sri_func(W_sub))
            contrib = cfi_sub - prev_cfi
            shapley[i] += contrib
            prev_cfi = cfi_sub

    shapley /= config.n_samples

    return pd.Series(shapley, index=labels, name="RCS_shapley")

def compute_delta_cfi_rcs_timeseries(
    W_dict: Dict[Hashable, np.ndarray | pd.DataFrame],
    cfi_func: Callable[[np.ndarray], float],
    node_labels: Optional[Iterable[str]] = None,
    normalize: bool = True,
) -> pd.DataFrame:

    first_key = next(iter(W_dict.keys()))
    W0 = W_dict[first_key]
    W0_arr, labels = _to_numpy_and_labels(W0, node_labels)

    records = []

    for t, W_t in W_dict.items():
        W_arr_t, _ = _to_numpy_and_labels(W_t, labels)
        rcs_t = compute_delta_sri_sis(W_arr_t, cfi_func, labels, normalize)
        rcs_t.name = t
        records.append(rcs_t)

    rcs_df = pd.DataFrame(records)
    rcs_df.index.name = "time"
    rcs_df = rcs_df.sort_index()

    return sis_df

def compute_eigenvector_rcs_timeseries(
    W_dict: Dict[Hashable, np.ndarray | pd.DataFrame],
    node_labels: Optional[Iterable[str]] = None,
    positive_only: bool = True,
    normalize: bool = True,
) -> pd.DataFrame:

    first_key = next(iter(W_dict.keys()))
    W0 = W_dict[first_key]
    W0_arr, labels = _to_numpy_and_labels(W0, node_labels)

    records = []
    for t, W_t in W_dict.items():
        W_arr_t, _ = _to_numpy_and_labels(W_t, labels)
        rcs_t = compute_eigenvector_sis(W_arr_t, labels, positive_only, normalize)
        rcs_t.name = t
        records.append(rcs_t)

    rcs_df = pd.DataFrame(records)
    rcs_df.index.name = "time"
    rcs_df = rcs_df.sort_index()
    return rcs_df

def compute_strong_degree_rcs_timeseries(
    W_dict: Dict[Hashable, np.ndarray | pd.DataFrame],
    node_labels: Optional[Iterable[str]] = None,
    threshold: float = 0.5,
    use_abs: bool = True,
    normalize: bool = True,
) -> pd.DataFrame:

    first_key = next(iter(W_dict.keys()))
    W0 = W_dict[first_key]
    W0_arr, labels = _to_numpy_and_labels(W0, node_labels)

    records = []
    for t, W_t in W_dict.items():
        W_arr_t, _ = _to_numpy_and_labels(W_t, labels)
        rcs_t = compute_strong_degree_sis(
            W_arr_t, labels, threshold=threshold, use_abs=use_abs, normalize=normalize
        )
        rcs_t.name = t
        records.append(rcs_t)

    rcs_df = pd.DataFrame(records)
    rcs_df.index.name = "time"
    rcs_df = rcs_df.sort_index()
    return rcs_df
