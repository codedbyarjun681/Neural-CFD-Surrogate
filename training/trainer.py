import os
import torch
import torch.optim as optim
from datetime import datetime
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from models.surrogate import AeroSurrogate

class Trainer:
    def __init__(self, model: AeroSurrogate, train_loader: DataLoader, val_loader: DataLoader, device: torch.device, lr: float = 1e-3, weight_decay: float = 1e-4, checkpoint_dir: str = "models/checkpoints", model_name: str = "baseline", early_stop_patience: int = 30, warmup_epochs: int = 5):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.base_lr = lr
        self.optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, factor=0.5, patience=10)
        self.scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda') if device.type == 'cuda' else None
        self.checkpoint_dir = checkpoint_dir
        self.model_name = model_name
        self.best_val_loss = float('inf')
        self.early_stop_patience = early_stop_patience
        self.warmup_epochs = warmup_epochs
        self._epochs_no_improve = 0
        os.makedirs(checkpoint_dir, exist_ok=True)
        log_dir = os.path.join("runs", f"{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        self.writer = SummaryWriter(log_dir=log_dir)

    def train_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0
        for batch in self.train_loader:
            self.optimizer.zero_grad()
            surface_pts = batch['surface_pts'].to(self.device)
            query_coords = batch['query_pts'].to(self.device)
            fields = batch['fields'].to(self.device)
            field_mask = batch['field_mask'].to(self.device)

            with torch.amp.autocast(device_type='cuda', enabled=self.device.type == 'cuda'):
                pred = self.model(surface_pts, query_coords)
                diff = (pred - fields) ** 2
                masked_diff = diff * field_mask.unsqueeze(1)
                loss = masked_diff.sum() / (field_mask.unsqueeze(1).expand_as(diff).sum() + 1e-8)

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

        return total_loss / len(self.train_loader)

    def val_epoch(self) -> float:
        self.model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for batch in self.val_loader:
                surface_pts = batch['surface_pts'].to(self.device)
                query_coords = batch['query_pts'].to(self.device)
                fields = batch['fields'].to(self.device)
                field_mask = batch['field_mask'].to(self.device)

                with torch.amp.autocast(device_type='cuda', enabled=self.device.type == 'cuda'):
                    pred = self.model(surface_pts, query_coords)
                    diff = (pred - fields) ** 2
                    masked_diff = diff * field_mask.unsqueeze(1)
                    loss = masked_diff.sum() / (field_mask.unsqueeze(1).expand_as(diff).sum() + 1e-8)

                total_loss += loss.item()

        return total_loss / len(self.val_loader)

    def fit(self, epochs: int):
        for epoch in range(epochs):
            # Linear LR warmup for first warmup_epochs
            if epoch < self.warmup_epochs:
                warmup_lr = self.base_lr * 0.1 + self.base_lr * 0.9 * (epoch + 1) / self.warmup_epochs
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = warmup_lr
                # Skip scheduler during warmup
                train_loss = self.train_epoch()
                val_loss = self.val_epoch()
                # No scheduler step during warmup
                current_lr = warmup_lr
            else:
                train_loss = self.train_epoch()
                val_loss = self.val_epoch()
                self.scheduler.step(val_loss)
                current_lr = self.optimizer.param_groups[0]['lr']
            # TensorBoard logging
            self.writer.add_scalar('train/total_loss', train_loss, epoch + 1)
            self.writer.add_scalar('val/total_loss', val_loss, epoch + 1)
            self.writer.add_scalar('train/learning_rate', current_lr, epoch + 1)

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self._epochs_no_improve = 0
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                ckpt_name = f"{self.model_name}_{timestamp}.pth"
                ckpt_path = os.path.join(self.checkpoint_dir, ckpt_name)
                torch.save(self.model.state_dict(), ckpt_path)
                # Rotate: keep only 3 most recent best checkpoints
                ckpt_files = [f for f in os.listdir(self.checkpoint_dir) if f.startswith(f"{self.model_name}_") and f.endswith(".pth")]
                ckpt_files.sort(key=lambda x: os.path.getmtime(os.path.join(self.checkpoint_dir, x)), reverse=True)
                for old_file in ckpt_files[3:]:
                    try:
                        os.remove(os.path.join(self.checkpoint_dir, old_file))
                    except OSError:
                        pass
                print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} [Saved Best {ckpt_name}]")
            else:
                self._epochs_no_improve += 1
                print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
                if self._epochs_no_improve >= self.early_stop_patience:
                    print(f"Early stopping triggered at epoch {epoch+1}/{epochs} after {self.early_stop_patience} epochs without improvement")
                    break
        self.writer.close()
        return self.best_val_loss