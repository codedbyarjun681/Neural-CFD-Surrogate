import os
import json
import torch
import numpy as np
from torch.utils.data import DataLoader

from data.dataset import load_all_runs, AeroDataset
from data.splits import make_kfold_splits
from data.normalization import Normalizer
from models.surrogate import AeroSurrogate
from validation.force_integration import integrate_forces
from training.trainer import Trainer


def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def eval_force_mae(model, dataset, normalizer, device):
    """Evaluate force-integrated Cd MAE over a dataset of single samples."""
    model.eval()
    errs = []
    with torch.no_grad():
        for i in range(len(dataset)):
            item = dataset[i]
            sp = item['surface_pts'].unsqueeze(0).to(device)
            qc = item['query_pts'].unsqueeze(0).to(device)
            pred = model(sp, qc)

            normals = item['surface_normals'].unsqueeze(0)
            areas = item['cell_areas'].unsqueeze(0)
            fsa = item['full_surface_area'].item()

            res = integrate_forces(pred, normals, areas, normalizer, fsa)
            cd_actual = item['forces'][0].item()
            errs.append(abs(res['cd_pred'] - cd_actual))
    return np.mean(errs)


def _build_normalizer_on_runs(runs, train_ids):
    train_runs = [r for r in runs if r['run_id'] in set(train_ids)]
    normalizer = Normalizer()
    normalizer.fit(train_runs)
    return normalizer


def main():
    set_seed(42)

    import yaml
    base_dir = os.path.dirname(os.path.abspath(__file__))
    configs_dir = os.path.join(base_dir, '..', 'configs')
    with open(os.path.join(configs_dir, 'train_config.yaml'), 'r') as f:
        cfg = yaml.safe_load(f)

    k = cfg.get('kfold_k', 5)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Running {k}-fold cross-validation (evaluation only)")

    print("Loading all Ahmed runs...")
    runs = load_all_runs(['ahmed'])
    run_ids = [r['run_id'] for r in runs]
    print(f"Loaded {len(runs)} runs")

    folds = make_kfold_splits(run_ids, k=k, seed=42)

    fold_maes = []
    fold_results = []

    for fold_idx, fold in enumerate(folds):
        print(f"\n=== Fold {fold_idx + 1}/{k} ===")
        print(f"  train runs: {len(fold['train'])}, held-out runs: {len(fold['val'])}")

        # Normalizer fit on this fold's training runs only (avoids leakage into
        # the held-out fold).
        normalizer = _build_normalizer_on_runs(runs, fold['train'])

        train_dataset = AeroDataset(runs, fold['train'], normalizer)
        val_dataset = AeroDataset(runs, fold['val'], normalizer)

        train_loader = DataLoader(train_dataset, batch_size=cfg['batch_size'], shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=cfg['batch_size'], shuffle=False, num_workers=0)

        model = AeroSurrogate()
        trainer = Trainer(
            model, train_loader, val_loader, device,
            lr=cfg['lr'], weight_decay=cfg['weight_decay'],
            checkpoint_dir=cfg['checkpoint_dir'],
            model_name=f"kfold_baseline_fold{fold_idx + 1}",
        )

        # Use the held-out fold as the "val" set; Trainer.val_epoch returns masked
        # MSE, but we over-ride evaluation here with force MAE below. Train using
        # the fold's own val_loader for early stopping via the data loss.
        best_val_loss = trainer.fit(epochs=cfg['epochs'])
        print(f"  fold {fold_idx + 1}: best val (masked MSE) loss = {best_val_loss:.6f}")

        # Evaluate force-integrated Cd MAE on the held-out fold using the FIXED
        # integrate_forces().
        mae = eval_force_mae(model, val_dataset, normalizer, device)
        fold_maes.append(mae)
        fold_results.append({
            'fold': fold_idx + 1,
            'held_out_runs': fold['val'],
            'best_val_loss': best_val_loss,
            'force_cd_mae': mae,
        })
        print(f"  fold {fold_idx + 1}: force Cd MAE = {mae:.6f}")

    fold_maes = np.array(fold_maes)
    print("\n================ k-fold summary ================")
    for fr in fold_results:
        print(f"  fold {fr['fold']}: Cd MAE = {fr['force_cd_mae']:.6f}")
    print(f"  Mean Cd MAE = {fold_maes.mean():.6f}")
    print(f"  Std  Cd MAE = {fold_maes.std():.6f}")
    print("=================================================")

    out_path = os.path.join(base_dir, '..', 'validation', 'kfold_results.json')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump({
            'k': k,
            'fold_results': fold_results,
            'mean_cd_mae': float(fold_maes.mean()),
            'std_cd_mae': float(fold_maes.std()),
        }, f, indent=2)
    print(f"\nSaved k-fold results to {out_path}")


if __name__ == '__main__':
    main()