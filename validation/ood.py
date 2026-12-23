import os
import json
import torch
import numpy as np
from torch.utils.data import DataLoader
from data.dataset import build_splits_and_normalizer, AeroDataset
from models.surrogate import AeroSurrogate

def compute_ood_threshold(model_path: str, output_path: str = "validation/ood_metrics.json"):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    configs_dir = os.path.join(os.path.dirname(__file__), '..', 'configs')
    split_path = os.path.join(configs_dir, 'dataset_split.json')
    stats_path = os.path.join(configs_dir, 'dataset_stats.json')

    runs, splits, normalizer = build_splits_and_normalizer(split_path=split_path, stats_path=stats_path)
    
    train_dataset = AeroDataset(runs, splits['train'], normalizer)
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=False)
    
    val_dataset = AeroDataset(runs, splits['val'], normalizer)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

    model = AeroSurrogate()
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    train_embeddings = []
    
    with torch.no_grad():
        for batch in train_loader:
            surface_pts = batch['surface_pts'].to(device)
            emb = model.encode(surface_pts).cpu().numpy()[0]
            train_embeddings.append(emb)
            
    train_embeddings = np.array(train_embeddings)
    
    val_distances = []
    with torch.no_grad():
        for batch in val_loader:
            surface_pts = batch['surface_pts'].to(device)
            emb = model.encode(surface_pts).cpu().numpy()[0]
            
            # Distance to nearest training embedding
            dists = np.linalg.norm(train_embeddings - emb, axis=1)
            min_dist = np.min(dists)
            val_distances.append(min_dist)
            
    # Set threshold as 95th percentile of validation distances
    if len(val_distances) > 0:
        threshold = float(np.percentile(val_distances, 95))
    else:
        threshold = 1.0 # fallback

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump({
            'ood_threshold': threshold,
            'max_val_distance': float(np.max(val_distances)) if len(val_distances) > 0 else 0.0,
            'mean_val_distance': float(np.mean(val_distances)) if len(val_distances) > 0 else 0.0
        }, f, indent=2)
        
    print(f"OOD threshold computed: {threshold:.4f}. Saved to {output_path}")

if __name__ == '__main__':
    compute_ood_threshold("models/checkpoints/pinn.pth")
