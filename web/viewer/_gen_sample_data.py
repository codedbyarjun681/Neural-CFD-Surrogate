import os, sys, json, torch, numpy as np

sys.path.insert(0, '/home/arjun/AR projects/pinn_1')

from data.dataset import load_all_runs, AeroDataset
from data.splits import load_splits
from data.normalization import Normalizer
from models.surrogate import AeroSurrogate
from validation.force_integration import integrate_forces

base = '/home/arjun/AR projects/pinn_1'
ckpt = os.path.join(base, 'models', 'checkpoints', 'pinn_deploy_20260910_165407.pth')

runs = load_all_runs(['ahmed'])
splits = load_splits(os.path.join(base, 'configs', 'dataset_split.json'))
normalizer = Normalizer().load(os.path.join(base, 'configs', 'dataset_stats.json'))

test_dataset = AeroDataset(runs, splits['test'], normalizer)
item = test_dataset[0]
run_id = item['run_id']
orig = next(r for r in runs if r['run_id'] == run_id)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = AeroSurrogate()
model.load_state_dict(torch.load(ckpt, map_location=device))
model.to(device)
model.eval()

sp = item['surface_pts'].unsqueeze(0).to(device)
qc = item['query_pts'].unsqueeze(0).to(device)
with torch.no_grad():
    pred = model(sp, qc)

pred_np = pred[0].cpu().numpy()
actual_np = item['fields'].cpu().numpy()
pred_cp = pred_np[:, 1] * normalizer.field_std[1] + normalizer.field_mean[1]
actual_cp = actual_np[:, 1] * normalizer.field_std[1] + normalizer.field_mean[1]
pts = item['query_pts'].cpu().numpy()

normals = item['surface_normals'].unsqueeze(0)
areas = item['cell_areas'].unsqueeze(0)
fsa = item['full_surface_area'].item()
res = integrate_forces(pred, normals, areas, normalizer, fsa)

def _f_or_none(v):
    v = float(v)
    return None if v != v else v

out = {
    'run_id': run_id,
    'n_points': int(pts.shape[0]),
    'points': pts.tolist(),
    'actual_cp': actual_cp.tolist(),
    'pred_cp': pred_cp.tolist(),
    'forces': {
        'actual': {'cd': _f_or_none(orig['forces']['cd']), 'cl': _f_or_none(orig['forces'].get('cl', float('nan'))), 'cs': _f_or_none(orig['forces'].get('cs', float('nan')))},
        'pred': {'cd': _f_or_none(res['cd_pred']), 'cl': _f_or_none(res['cl_pred']), 'cs': _f_or_none(res['cs_pred'])},
    },
    'coord_range': {
        'x': [float(pts[:, 0].min()), float(pts[:, 0].max())],
        'y': [float(pts[:, 1].min()), float(pts[:, 1].max())],
        'z': [float(pts[:, 2].min()), float(pts[:, 2].max())],
    },
}

os.makedirs(os.path.join(base, 'web', 'viewer'), exist_ok=True)
out_path = os.path.join(base, 'web', 'viewer', 'sample_data.json')
with open(out_path, 'w') as f:
    json.dump(out, f)

print('wrote', out_path, flush=True)
print('has NaN tokens:', 'NaN' in open(out_path).read(), flush=True)