import os
import sys
import torch
import yaml
from torch.utils.data import DataLoader
from data.dataset import build_splits_and_normalizer, load_all_runs, AeroDataset
from data.normalization import Normalizer
from models.surrogate import AeroSurrogate
from training.trainer import Trainer

def set_seed(seed=42):
    import random, numpy as np, torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def main():
    deploy = '--deploy' in sys.argv

    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    configs_dir = os.path.join(base_dir, '..', 'configs')
    os.makedirs(configs_dir, exist_ok=True)
    split_path = os.path.join(configs_dir, 'dataset_split.json')
    stats_path = os.path.join(configs_dir, 'dataset_stats.json')
    config_path = os.path.join(configs_dir, 'train_config.yaml')
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)

    if deploy:
        print("Deployment training: fitting on ALL runs (no 85/15 split, no held-out sanity set).")
        runs = load_all_runs(['ahmed'])
        all_ids = [r['run_id'] for r in runs]
        normalizer = Normalizer()
        normalizer.fit(runs)
        normalizer.save(stats_path)

        train_dataset = AeroDataset(runs, all_ids, normalizer)
        train_loader = DataLoader(train_dataset, batch_size=cfg['batch_size'], shuffle=True, num_workers=0)
        # Reuse train loader as val loader; early stopping disabled below.
        val_loader = train_loader
        early_stop_patience = cfg['epochs'] + 1
        model_name = "baseline_deploy"
        print(f"Train samples (all data): {len(train_dataset)}")
    else:
        print("Building splits and normalizer...")
        if os.path.exists(split_path) and os.path.exists(stats_path):
            from data.splits import load_splits
            splits = load_splits(split_path)
            normalizer = Normalizer().load(stats_path)
            runs = load_all_runs(['ahmed'])
        else:
            runs, splits, normalizer = build_splits_and_normalizer(dataset_names=['ahmed'], split_path=split_path, stats_path=stats_path)

        train_dataset = AeroDataset(runs, splits['train'], normalizer)
        val_dataset = AeroDataset(runs, splits['val'], normalizer)

        train_loader = DataLoader(train_dataset, batch_size=cfg['batch_size'], shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=cfg['batch_size'], shuffle=False, num_workers=0)
        early_stop_patience = 30
        model_name = "baseline"

        print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    model = AeroSurrogate()

    trainer = Trainer(model, train_loader, val_loader, device,
                      lr=cfg['lr'], weight_decay=cfg['weight_decay'],
                      checkpoint_dir=cfg['checkpoint_dir'], model_name=model_name,
                      early_stop_patience=early_stop_patience)

    print("Starting training...")
    trainer.fit(epochs=cfg['epochs'])
    print("Training complete.")

if __name__ == '__main__':
    main()