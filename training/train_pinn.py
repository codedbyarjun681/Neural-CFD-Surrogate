import os
import sys
import torch
import yaml
from torch.utils.data import DataLoader
from models.surrogate import AeroSurrogate
from data.dataset import build_splits_and_normalizer, load_all_runs, AeroDataset
from data.normalization import Normalizer
from physics.losses import compute_physics_loss
from validation.force_integration import integrate_forces
from training.trainer import Trainer

class PINNTrainer(Trainer):
    def __init__(self, model, train_loader, val_loader, device, lambda_phys=0.01, lambda_force=0.05, normalizer=None, **kwargs):
        super().__init__(model, train_loader, val_loader, device, **kwargs)
        self.lambda_phys = lambda_phys
        self.lambda_force = lambda_force
        self.normalizer = normalizer

    def train_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0
        data_loss_sum = 0.0
        phys_loss_sum = 0.0
        force_loss_sum = 0.0
        num_batches = 0
        for batch in self.train_loader:
            self.optimizer.zero_grad()
            surface_pts = batch['surface_pts'].to(self.device)
            query_coords = batch['query_pts'].to(self.device)
            fields = batch['fields'].to(self.device)
            field_mask = batch['field_mask'].to(self.device)
            surface_normals = batch['surface_normals'].to(self.device)
            cell_areas = batch['cell_areas'].to(self.device)
            forces_gt = batch.get('forces', None)
            if forces_gt is not None:
                forces_gt = forces_gt.to(self.device)

            with torch.amp.autocast(device_type='cuda', enabled=self.device.type == 'cuda'):
                pred = self.model(surface_pts, query_coords)
                diff = (pred - fields) ** 2
                masked_diff = diff * field_mask.unsqueeze(1)
                data_loss = masked_diff.sum() / (field_mask.unsqueeze(1).expand_as(diff).sum() + 1e-8)

                phys_loss = compute_physics_loss(pred, surface_normals, field_mask)

                force_loss = torch.tensor(0.0, device=self.device)
                if self.normalizer is not None and forces_gt is not None:
                    batch_size = surface_pts.size(0)
                    force_errors = []
                    for i in range(batch_size):
                        pred_i = pred[i:i+1]
                        normals_i = surface_normals[i:i+1]
                        areas_i = cell_areas[i:i+1]
                        pred_forces = integrate_forces(pred_i, normals_i, areas_i, self.normalizer)
                        gt = forces_gt[i]
                        pred_vals = torch.tensor([pred_forces['cd_pred'], pred_forces['cl_pred'], pred_forces['cs_pred']], device=self.device, dtype=torch.float32)
                        # Mask NaNs in ground truth
                        mask = ~torch.isnan(gt)
                        if mask.any():
                            err = ((pred_vals[mask] - gt[mask]) ** 2).mean()
                            force_errors.append(err)
                    if force_errors:
                        force_loss = torch.stack(force_errors).mean()

                loss = data_loss + self.lambda_phys * phys_loss + self.lambda_force * force_loss

            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

            total_loss += loss.item()
            data_loss_sum += data_loss.item()
            phys_loss_sum += phys_loss.item()
            force_loss_sum += force_loss.item()
            num_batches += 1

        avg_total = total_loss / len(self.train_loader)
        return avg_total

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
    print(f"Using device for PINN: {device}")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    configs_dir = os.path.join(base_dir, '..', 'configs')
    split_path = os.path.join(configs_dir, 'dataset_split.json')
    stats_path = os.path.join(configs_dir, 'dataset_stats.json')
    config_path = os.path.join(configs_dir, 'train_config.yaml')
    os.makedirs(configs_dir, exist_ok=True)
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)

    if deploy:
        print("Deployment PINN training: fitting on ALL runs (no 85/15 split, no held-out sanity set).")
        runs = load_all_runs(['ahmed'])
        all_ids = [r['run_id'] for r in runs]
        normalizer = Normalizer()
        normalizer.fit(runs)
        normalizer.save(stats_path)

        train_dataset = AeroDataset(runs, all_ids, normalizer)
        train_loader = DataLoader(train_dataset, batch_size=cfg['batch_size'], shuffle=True, num_workers=0)
        val_loader = train_loader
        early_stop_patience = cfg['epochs'] + 1
        model_name = "pinn_deploy"
        print(f"Train samples (all data): {len(train_dataset)}")
    else:
        if os.path.exists(split_path) and os.path.exists(stats_path):
            from data.splits import load_splits
            runs = load_all_runs(['ahmed'])
            splits = load_splits(split_path)
            normalizer = Normalizer().load(stats_path)
        else:
            runs, splits, normalizer = build_splits_and_normalizer(dataset_names=['ahmed'], split_path=split_path, stats_path=stats_path)

        train_dataset = AeroDataset(runs, splits['train'], normalizer)
        val_dataset = AeroDataset(runs, splits['val'], normalizer)

        train_loader = DataLoader(train_dataset, batch_size=cfg['batch_size'], shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=cfg['batch_size'], shuffle=False, num_workers=0)
        early_stop_patience = 30
        model_name = "pinn"

        print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    model = AeroSurrogate()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    baseline_path = os.path.join(base_dir, '..', 'models', 'checkpoints', 'baseline_deploy.pth' if deploy else 'baseline.pth')
    if os.path.exists(baseline_path):
        print(f"Loading baseline model for fine-tuning with PINN ({os.path.basename(baseline_path)})...")
        model.load_state_dict(torch.load(baseline_path, map_location=device))

    trainer = PINNTrainer(model, train_loader, val_loader, device, model_name=model_name,
                          lambda_phys=cfg['lambda_phys'], lambda_force=cfg['lambda_force'],
                          normalizer=normalizer, lr=cfg['lr'], weight_decay=cfg['weight_decay'],
                          checkpoint_dir=cfg['checkpoint_dir'],
                          early_stop_patience=early_stop_patience)

    print("Starting PINN training...")
    trainer.fit(epochs=cfg['epochs'])
    print("PINN Training complete.")

if __name__ == '__main__':
    main()