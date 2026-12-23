import os
import numpy as np
import torch
from torch.utils.data import Dataset

from data.adapters import ahmed_adapter, windsor_adapter, drivaer_adapter
from data.sampling.surface_sampler import sample_surface, center_and_scale
from data.normalization import Normalizer
from data.splits import make_splits, save_splits, load_splits

DATASETS = {
    'ahmed': {
        'adapter': ahmed_adapter,
        'root': os.path.join(os.path.dirname(__file__), 'ahmed'),
    },
    'windsor': {
        'adapter': windsor_adapter,
        'root': os.path.join(os.path.dirname(__file__), 'raw', 'windsor'),
    },
    'drivaer': {
        'adapter': drivaer_adapter,
        'root': os.path.join(os.path.dirname(__file__), 'raw', 'drivaer'),
    },
}

N_SURFACE_PTS = 2048


def discover_runs(dataset_name: str) -> list:
    cfg = DATASETS[dataset_name]
    root = cfg['root']
    if not os.path.isdir(root):
        return []
    return sorted([
        os.path.join(root, d)
        for d in os.listdir(root)
        if os.path.isdir(os.path.join(root, d)) and d.startswith('run_')
    ])


def load_all_runs(dataset_names: list = None) -> list:
    if dataset_names is None:
        dataset_names = list(DATASETS.keys())
    runs = []
    for name in dataset_names:
        cfg = DATASETS[name]
        adapter = cfg['adapter']
        for run_dir in discover_runs(name):
            try:
                r = adapter.load_run(run_dir)
                r = sample_surface(r, n=N_SURFACE_PTS, seed=42, method='fps')
                runs.append(r)
            except Exception as e:
                print(f"[WARN] Failed to load {run_dir}: {e}")
    return runs


def build_splits_and_normalizer(dataset_names=None, split_path=None, stats_path=None):
    runs = load_all_runs(dataset_names)
    run_ids = [r['run_id'] for r in runs]
    splits = make_splits(run_ids)
    save_splits(splits, split_path)

    train_runs = [r for r in runs if r['run_id'] in splits['train']]
    normalizer = Normalizer()
    normalizer.fit(train_runs)
    normalizer.save(stats_path)

    return runs, splits, normalizer


class AeroDataset(Dataset):
    def __init__(self, runs: list, split_ids: list, normalizer: Normalizer):
        self.normalizer = normalizer
        self.samples = [r for r in runs if r['run_id'] in set(split_ids)]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        r = self.samples[idx]

        surface_pts = center_and_scale(r['surface_pts'].copy())
        query_pts = self.normalizer.norm_coords(r['query_pts'])
        fields = self.normalizer.norm_fields(r['fields'])
        field_mask = np.array(r['fields_available'], dtype=np.float32)
        forces = np.array([r['forces'].get('cd', float('nan')), r['forces'].get('cl', float('nan')), r['forces'].get('cs', float('nan'))], dtype=np.float32)

        return {
            'surface_pts': torch.from_numpy(surface_pts),
            'query_pts': torch.from_numpy(query_pts),
            'fields': torch.from_numpy(fields),
            'field_mask': torch.from_numpy(field_mask),
            'dataset': r['dataset'],
            'run_id': r['run_id'],
            'surface_normals': torch.from_numpy(r['surface_normals']),
            'cell_areas': torch.from_numpy(r['cell_areas']),
            'full_surface_area': torch.tensor(r['full_surface_area'], dtype=torch.float32),
            'forces': torch.from_numpy(forces),
        }
