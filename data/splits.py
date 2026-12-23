import json
import os
import numpy as np


SPLIT_PATH = os.path.join(os.path.dirname(__file__), '..', 'configs', 'dataset_split.json')
SEED = 42
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15


def make_splits(run_ids: list, train_frac: float = TRAIN_FRAC, val_frac: float = VAL_FRAC, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    ids = sorted(run_ids)
    n = len(ids)
    perm = rng.permutation(n)
    n_train = max(1, int(n * train_frac))
    n_val = max(1, int(n * val_frac))
    n_test = n - n_train - n_val
    if n_test < 1:
        n_val = max(1, n_val - 1)
        n_test = n - n_train - n_val
    train_ids = [ids[i] for i in perm[:n_train]]
    val_ids = [ids[i] for i in perm[n_train:n_train + n_val]]
    test_ids = [ids[i] for i in perm[n_train + n_val:]]
    return {'train': train_ids, 'val': val_ids, 'test': test_ids}


def make_kfold_splits(run_ids: list, k: int = 5, seed: int = SEED) -> list:
    """Generate k folds. Each fold is a dict with 'train' (the k-1 folds used
    for training) and 'val' (the single held-out fold used for evaluation).
    Note: 'val' here is the held-out TEST fold for that round of k-fold
    evaluation, not a separate early-stopping validation set. Every run appears
    in exactly one held-out fold across the k folds, so all data is used for
    both training and evaluation exactly once."""
    rng = np.random.default_rng(seed)
    ids = sorted(run_ids)
    n = len(ids)
    perm = rng.permutation(n).tolist()
    folds = []
    for i in range(k):
        start = int(round(i * n / k))
        end = int(round((i + 1) * n / k))
        val_idx = perm[start:end]
        train_idx = perm[:start] + perm[end:]
        folds.append({
            'train': [ids[j] for j in train_idx],
            'val': [ids[j] for j in val_idx],
        })
    return folds


def save_splits(splits: dict, path: str = None):
    path = path or SPLIT_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(splits, f, indent=2)


def load_splits(path: str = None) -> dict:
    path = path or SPLIT_PATH
    with open(path, 'r') as f:
        return json.load(f)
