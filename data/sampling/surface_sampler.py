import numpy as np


N_SURFACE_PTS = 2048


def farthest_point_sample(pts: np.ndarray, n: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    N = pts.shape[0]
    if N <= n:
        # Return existing points without padding to avoid duplicates
        return np.arange(N, dtype=np.int64)
    selected = np.zeros(n, dtype=np.int64)
    distances = np.full(N, np.inf)
    farthest = rng.integers(0, N)
    for i in range(n):
        selected[i] = farthest
        current = pts[farthest]
        dist = np.sum((pts - current) ** 2, axis=1)
        distances = np.minimum(distances, dist)
        farthest = int(np.argmax(distances))
    return selected


def uniform_random_sample(pts: np.ndarray, n: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    N = pts.shape[0]
    if N <= n:
        return np.arange(N, dtype=np.int64)
    return rng.choice(N, size=n, replace=False)


def sample_surface(run_data: dict, n: int = N_SURFACE_PTS, seed: int = 42, method: str = 'fps') -> dict:
    pts = run_data['surface_pts']
    query = run_data['query_pts']
    normals = run_data['surface_normals']
    areas = run_data['cell_areas']
    fields = run_data['fields']

    if method == 'fps':
        enc_idx = farthest_point_sample(pts, n, seed=seed)
    else:
        enc_idx = uniform_random_sample(pts, n, seed=seed)

    sampled_surface_pts = pts[enc_idx] if len(pts) > 0 else pts

    if query.shape[0] > n:
        query_idx = uniform_random_sample(query, n, seed=seed + 1)
    else:
        query_idx = np.arange(query.shape[0])

    return {
        'run_id': run_data['run_id'],
        'dataset': run_data['dataset'],
        'surface_pts': sampled_surface_pts.astype(np.float32),
        'query_pts': query[query_idx].astype(np.float32),
        'surface_normals': normals[query_idx].astype(np.float32),
        'cell_areas': areas[query_idx].astype(np.float32),
        'full_surface_area': run_data['full_surface_area'],
        'fields': fields[query_idx].astype(np.float32),
        'field_names': run_data['field_names'],
        'fields_available': run_data['fields_available'],
        'forces': run_data['forces'],
        'geo_meta': run_data['geo_meta'],
    }


def center_and_scale(pts: np.ndarray) -> np.ndarray:
    centroid = pts.mean(axis=0)
    pts = pts - centroid
    scale = np.abs(pts).max()
    if scale > 0:
        pts = pts / scale
    return pts.astype(np.float32)
