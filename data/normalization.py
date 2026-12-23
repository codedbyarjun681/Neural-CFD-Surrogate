import json
import os
import numpy as np


STATS_PATH = os.path.join(os.path.dirname(__file__), '..', 'configs', 'dataset_stats.json')


class Normalizer:
    def __init__(self):
        self.coord_mean = None
        self.coord_std = None
        self.field_mean = None
        self.field_std = None

    def fit(self, runs: list):
        all_coords = []
        all_fields = []
        for r in runs:
            all_coords.append(r['query_pts'])
            all_fields.append(r['fields'])
        all_coords = np.concatenate(all_coords, axis=0)
        all_fields = np.concatenate(all_fields, axis=0)
        self.coord_mean = all_coords.mean(axis=0).astype(np.float32)
        self.coord_std = (all_coords.std(axis=0) + 1e-8).astype(np.float32)
        self.field_mean = all_fields.mean(axis=0).astype(np.float32)
        self.field_std = (all_fields.std(axis=0) + 1e-8).astype(np.float32)

    def norm_coords(self, coords: np.ndarray) -> np.ndarray:
        return ((coords - self.coord_mean) / self.coord_std).astype(np.float32)

    def norm_fields(self, fields: np.ndarray) -> np.ndarray:
        return ((fields - self.field_mean) / self.field_std).astype(np.float32)

    def denorm_fields(self, fields: np.ndarray) -> np.ndarray:
        return (fields * self.field_std + self.field_mean).astype(np.float32)

    def norm_surface_pts(self, pts: np.ndarray) -> np.ndarray:
        return ((pts - self.coord_mean) / self.coord_std).astype(np.float32)

    def save(self, path: str = None):
        path = path or STATS_PATH
        os.makedirs(os.path.dirname(path), exist_ok=True)
        stats = {
            'coord_mean': self.coord_mean.tolist(),
            'coord_std': self.coord_std.tolist(),
            'field_mean': self.field_mean.tolist(),
            'field_std': self.field_std.tolist(),
        }
        with open(path, 'w') as f:
            json.dump(stats, f, indent=2)

    def load(self, path: str = None):
        path = path or STATS_PATH
        with open(path, 'r') as f:
            stats = json.load(f)
        self.coord_mean = np.array(stats['coord_mean'], dtype=np.float32)
        self.coord_std = np.array(stats['coord_std'], dtype=np.float32)
        self.field_mean = np.array(stats['field_mean'], dtype=np.float32)
        self.field_std = np.array(stats['field_std'], dtype=np.float32)
        return self
