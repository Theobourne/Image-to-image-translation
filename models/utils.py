import os
import random
import numpy as np
import torch


def save_checkpoint(model, optimizer, checkpoint_dir, filename):
    """Save model and optimizer state to a checkpoint file."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    path = os.path.join(checkpoint_dir, filename)
    torch.save({"state_dict": model.state_dict(), "optimizer": optimizer.state_dict()}, path)
    print(f"Checkpoint saved → {path}")


def load_checkpoint(checkpoint_dir, filename, model, optimizer, lr, device):
    """Load model and optimizer state from a checkpoint file.
    
    The LR is explicitly overridden after loading — without this, the optimizer
    would resume with whatever (possibly decayed) LR was saved in the checkpoint.
    """
    path = os.path.join(checkpoint_dir, filename)
    print(f"Loading checkpoint ← {path}")
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer"])

    for param_group in optimizer.param_groups:
        param_group["lr"] = lr


def seed_everything(seed=42):
    """Seed all relevant RNGs for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
