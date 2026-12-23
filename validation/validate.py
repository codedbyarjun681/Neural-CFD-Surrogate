import json
import os
import torch
import numpy as np
from torch.utils.data import DataLoader
from data.dataset import build_splits_and_normalizer, AeroDataset
from models.surrogate import AeroSurrogate

def validate_model(model_path: str, output_path: str = "validation/val_metrics.json"):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Validating on device: {device}")

    configs_dir = os.path.join(os.path.dirname(__file__), '..', 'configs')
    split_path = os.path.join(configs_dir, 'dataset_split.json')
    stats_path = os.path.join(configs_dir, 'dataset_stats.json')

    runs, splits, normalizer = build_splits_and_normalizer(split_path=split_path, stats_path=stats_path)
    
    test_dataset = AeroDataset(runs, splits['test'], normalizer)
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False)

    model = AeroSurrogate()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    total_mse = 0.0
    total_mae = 0.0
    total_samples = 0
    with torch.no_grad():
        for batch in test_loader:
            surface_pts = batch['surface_pts'].to(device)
            query_coords = batch['query_pts'].to(device)
            fields = batch['fields'].to(device)
            field_mask = batch['field_mask'].to(device)

            pred = model(surface_pts, query_coords)
            
            diff = (pred - fields) ** 2
            masked_mse = diff * field_mask.unsqueeze(1).unsqueeze(1)
            mse = masked_mse.sum() / (field_mask.unsqueeze(1).unsqueeze(1).sum() + 1e-8)
            
            abs_diff = torch.abs(pred - fields)
            masked_mae = abs_diff * field_mask.unsqueeze(1).unsqueeze(1)
            mae = masked_mae.sum() / (field_mask.unsqueeze(1).unsqueeze(1).sum() + 1e-8)

            batch_size = fields.size(0)
            total_mse += mse.item() * batch_size
            total_mae += mae.item() * batch_size
            total_samples += batch_size

    avg_mse = total_mse / total_samples
    avg_mae = total_mae / total_samples

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump({'test_mse': avg_mse, 'test_mae': avg_mae}, f, indent=2)
    
    print(f"Validation results saved to {output_path}")

if __name__ == '__main__':
    validate_model("models/checkpoints/baseline.pth")
