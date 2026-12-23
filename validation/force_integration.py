import json
import os
import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from data.dataset import build_splits_and_normalizer, AeroDataset
from models.surrogate import AeroSurrogate

def integrate_forces(pred_fields: torch.Tensor, surface_normals: torch.Tensor, cell_areas: torch.Tensor, normalizer, full_surface_area: float = None) -> dict:
    # pred_fields is [B, N, 6] -> 0: pMean, 1: Cp, 2: yPlus, 3: wss_x, 4: wss_y, 5: wss_z
    
    # Denormalize predicted fields
    pred_fields_np = pred_fields.detach().cpu().numpy()
    cp = pred_fields_np[0, :, 1] * normalizer.field_std[1] + normalizer.field_mean[1]  # Cp channel
    wss = pred_fields_np[0, :, 3:6] * normalizer.field_std[3:6] + normalizer.field_mean[3:6]
    
    areas = cell_areas[0].detach().cpu().numpy()
    normals = surface_normals[0].detach().cpu().numpy()
    
    # Scale factor: areas here cover only the sampled subset (e.g. 2048 cells),
    # while full_surface_area is the true total surface area of the full mesh.
    # Both pressure and viscous force integrals are area-weighted, so both need
    # the same correction to reconstruct the full-surface integral.
    if full_surface_area is not None:
        sampled_area_sum = float(areas.sum())
        scale_factor = float(full_surface_area) / (sampled_area_sum + 1e-8) if sampled_area_sum > 0 else 1.0
    else:
        scale_factor = 1.0
    
    # Reference values from AhmedML paper (arxiv 2407.20801): U_inf = 1.0 m/s,
    # reference area = 0.112 m^2. rho = 1.225 (standard air) is kept.
    rho = 1.225
    u_ref = 1.0
    a_ref = 0.112
    
    # Cp is already non-dimensional (Cp = (p - p_inf) / q_inf), so the pressure
    # force in coefficient form is: sum(Cp * n * A) * scale / a_ref. No leading
    # minus and no division by q (that would double-count the normalization).
    pressure_coeff = np.sum(cp[:, np.newaxis] * normals * areas[:, np.newaxis], axis=0) * scale_factor / a_ref
    
    # WSS channels are a non-dimensional skin-friction coefficient (order 1e-3),
    # so the viscous force in coefficient form is likewise: sum(wss * A) * scale / a_ref.
    viscous_coeff = np.sum(wss * areas[:, np.newaxis], axis=0) * scale_factor / a_ref
    
    total_coeff = pressure_coeff + viscous_coeff
    
    return {
        'cd_pred': float(total_coeff[0]),
        'cs_pred': float(total_coeff[1]),
        'cl_pred': float(total_coeff[2])
    }

def validate_forces(model_path: str, output_csv: str = "validation/per_run_metrics.csv"):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    configs_dir = os.path.join(os.path.dirname(__file__), '..', 'configs')
    split_path = os.path.join(configs_dir, 'dataset_split.json')
    stats_path = os.path.join(configs_dir, 'dataset_stats.json')

    runs, splits, normalizer = build_splits_and_normalizer(dataset_names=['ahmed'], split_path=split_path, stats_path=stats_path)
    
    test_dataset = AeroDataset(runs, splits['test'], normalizer)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    model = AeroSurrogate()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    results = []
    
    with torch.no_grad():
        for batch in test_loader:
            surface_pts = batch['surface_pts'].to(device)
            query_coords = batch['query_pts'].to(device)
            surface_normals = batch['surface_normals'].to(device)
            cell_areas = batch['cell_areas'].to(device)
            dataset = batch['dataset'][0]
            run_id = batch['run_id'][0]
            
            # Find actual forces from original run data
            orig_run = next(r for r in runs if r['run_id'] == run_id and r['dataset'] == dataset)
            actual_forces = orig_run['forces']

            pred = model(surface_pts, query_coords)
            
            pred_forces = integrate_forces(pred, surface_normals, cell_areas, normalizer, batch['full_surface_area'][0])
            
            results.append({
                'dataset': dataset,
                'run_id': run_id,
                'cd_actual': actual_forces['cd'],
                'cl_actual': actual_forces['cl'],
                'cs_actual': actual_forces['cs'],
                'cd_pred': pred_forces['cd_pred'],
                'cl_pred': pred_forces['cl_pred'],
                'cs_pred': pred_forces['cs_pred']
            })

    df = pd.DataFrame(results)
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    df.to_csv(output_csv, index=False)
    
    metrics = {
        'cd_mae': np.nanmean(np.abs(df['cd_pred'] - df['cd_actual'])),
        'cl_mae': np.nanmean(np.abs(df['cl_pred'] - df['cl_actual'])),
        'cs_mae': np.nanmean(np.abs(df['cs_pred'] - df['cs_actual']))
    }
    
    json_path = output_csv.replace('per_run_metrics.csv', 'force_metrics.json')
    with open(json_path, 'w') as f:
        json.dump(metrics, f, indent=2)
        
    print(f"Force validation complete. Saved to {output_csv} and {json_path}")

if __name__ == '__main__':
    validate_forces("models/checkpoints/pinn_deploy_20260910_165407.pth")
