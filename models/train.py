import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")  # non-interactive backend, safe for training scripts
import matplotlib.pyplot as plt

from generator_model import Generator
from discriminator_model import Discriminator
from dataset import MapDataset
from utils import save_checkpoint, load_checkpoint, seed_everything

# ── Hyperparameters ────────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AMP_ENABLED = torch.cuda.is_available()  # mixed precision only makes sense on CUDA

if torch.cuda.is_available():
    print(f"Running on GPU: {torch.cuda.get_device_name(0)}")
else:
    print("Running on CPU")
LEARNING_RATE = 2e-4
BATCH_SIZE = 16
NUM_EPOCHS = 300
LR_DECAY_EPOCH = 100        # start linearly decaying LR after this epoch
L1_LAMBDA = 100          # weight for L1 loss (encourages output to match target)
DATASET_ROOT = os.path.join(os.path.dirname(__file__), "..", "dataset")
IMAGE_SIZE = 256
NUM_WORKERS = 0  # Windows multiprocessing with DataLoader requires 0
SAVE_MODEL = True
LOAD_MODEL = False  # set True to resume training from a checkpoint
CHECKPOINT_DIR = "checkpoints"
SAMPLE_DIR = "samples"
SAMPLE_EVERY = 10  # save sample images every N epochs
LABEL_SMOOTHING = 0.9       # real label value — reduces discriminator overconfidence
DISC_TRAIN_FREQ = 2         # train discriminator every N batches
DISC_NOISE_STD  = 0.05      # std of Gaussian noise added to discriminator inputs
# ──────────────────────────────────────────────────────────────────────────────

def train_one_epoch(generator, discriminator, loader, opt_gen, opt_disc, bce, l1, scaler_gen, scaler_disc):
    loop = tqdm(loader, leave=True)
    epoch_d_loss = 0.0
    epoch_g_loss = 0.0

    for batch_idx, (satellite, admin) in enumerate(loop):
        satellite = satellite.to(DEVICE)
        admin = admin.to(DEVICE)

        # ── Train Discriminator (every DISC_TRAIN_FREQ batches) ────────────────
        with torch.amp.autocast(DEVICE, enabled=AMP_ENABLED):
            fake_admin = generator(satellite)

            if batch_idx % DISC_TRAIN_FREQ == 0:
                # Add small noise to inputs to make discrimination harder
                noise = torch.randn_like(admin) * DISC_NOISE_STD
                disc_real = discriminator(satellite, admin + noise)
                disc_fake = discriminator(satellite, fake_admin.detach() + noise)

                # Label smoothing: use LABEL_SMOOTHING instead of 1.0 for real labels
                loss_disc_real = bce(disc_real, torch.full_like(disc_real, LABEL_SMOOTHING))
                loss_disc_fake = bce(disc_fake, torch.zeros_like(disc_fake))
                loss_disc = (loss_disc_real + loss_disc_fake) / 2

                opt_disc.zero_grad()
                scaler_disc.scale(loss_disc).backward()
                scaler_disc.step(opt_disc)
                scaler_disc.update()
            else:
                # Skip discriminator update — recompute loss for logging only
                with torch.no_grad():
                    noise = torch.randn_like(admin) * DISC_NOISE_STD
                    disc_real = discriminator(satellite, admin + noise)
                    disc_fake = discriminator(satellite, fake_admin.detach() + noise)
                    loss_disc = (
                        bce(disc_real, torch.full_like(disc_real, LABEL_SMOOTHING)) +
                        bce(disc_fake, torch.zeros_like(disc_fake))
                    ) / 2

        # ── Train Generator ────────────────────────────────────────────────────
        with torch.amp.autocast(DEVICE, enabled=AMP_ENABLED):
            disc_fake = discriminator(satellite, fake_admin)
            # Generator wants D to output 1 for fake images
            loss_gen_gan = bce(disc_fake, torch.ones_like(disc_fake))
            # L1 loss pushes generated image to be close to the real target
            loss_gen_l1 = l1(fake_admin, admin) * L1_LAMBDA
            loss_gen = loss_gen_gan + loss_gen_l1

        opt_gen.zero_grad()
        scaler_gen.scale(loss_gen).backward()
        scaler_gen.step(opt_gen)
        scaler_gen.update()

        epoch_d_loss += loss_disc.item()
        epoch_g_loss += loss_gen.item()
        loop.set_postfix(D_loss=loss_disc.item(), G_loss=loss_gen.item())

    num_batches = len(loader)
    return epoch_d_loss / num_batches, epoch_g_loss / num_batches


def plot_losses(d_losses, g_losses, val_g_losses, save_path="loss_plot.png"):
    plt.figure(figsize=(10, 5))
    plt.plot(d_losses,     label="Discriminator Loss (train)", color="crimson")
    plt.plot(g_losses,     label="Generator Loss (train)",     color="steelblue")
    plt.plot(val_g_losses, label="Generator Loss (val)",       color="orange", linestyle="--")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Losses")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def compute_val_loss(generator, val_loader, l1):
    """Compute average generator L1 loss on the validation set."""
    generator.eval()
    total_loss = 0.0
    with torch.no_grad():
        for satellite, admin in val_loader:
            satellite = satellite.to(DEVICE)
            admin     = admin.to(DEVICE)
            fake_admin = generator(satellite)
            total_loss += l1(fake_admin, admin).item()
    generator.train()
    return total_loss / len(val_loader)


def save_samples(generator, val_loader, epoch, num_samples=4):
    """Save a grid of: Satellite | Generated Map | Ground Truth"""
    os.makedirs(SAMPLE_DIR, exist_ok=True)
    generator.eval()
    with torch.no_grad():
        satellite, admin = next(iter(val_loader))
        satellite = satellite[:num_samples].to(DEVICE)
        admin     = admin[:num_samples].to(DEVICE)
        fake_admin = generator(satellite)

    # Denormalize from [-1, 1] back to [0, 1]
    def denorm(t):
        return (t * 0.5 + 0.5).clamp(0, 1)

    fig, axes = plt.subplots(num_samples, 3, figsize=(12, num_samples * 4))
    titles = ["Satellite (Input)", "Generated Map", "Ground Truth"]

    for i in range(num_samples):
        imgs = [denorm(satellite[i]), denorm(fake_admin[i]), denorm(admin[i])]
        for j, img in enumerate(imgs):
            axes[i, j].imshow(img.cpu().permute(1, 2, 0))
            axes[i, j].axis("off")
            if i == 0:
                axes[i, j].set_title(titles[j], fontsize=13)

    plt.suptitle(f"Epoch {epoch}", fontsize=15)
    plt.tight_layout()
    plt.savefig(os.path.join(SAMPLE_DIR, f"epoch_{epoch:04d}.png"))
    plt.close()
    generator.train()


def main():
    # ── Models ─────────────────────────────────────────────────────────────────
    generator     = Generator(in_channels=3, features=64).to(DEVICE)
    discriminator = Discriminator(in_channels=3).to(DEVICE)

    # ── Optimizers ─────────────────────────────────────────────────────────────
    opt_gen  = torch.optim.Adam(generator.parameters(),     lr=LEARNING_RATE, betas=(0.5, 0.999))
    opt_disc = torch.optim.Adam(discriminator.parameters(), lr=LEARNING_RATE, betas=(0.5, 0.999))

    # ── LR Schedulers: hold LR until LR_DECAY_EPOCH, then linearly decay to 0 ─
    def lr_lambda(epoch):
        if epoch < LR_DECAY_EPOCH:
            return 1.0
        return max(0.0, 1.0 - (epoch - LR_DECAY_EPOCH) / (NUM_EPOCHS - LR_DECAY_EPOCH))

    scheduler_gen  = torch.optim.lr_scheduler.LambdaLR(opt_gen,  lr_lambda)
    scheduler_disc = torch.optim.lr_scheduler.LambdaLR(opt_disc, lr_lambda)

    # ── Load checkpoints if resuming ───────────────────────────────────────────
    if LOAD_MODEL:
        load_checkpoint(CHECKPOINT_DIR, "generator.pth",     generator,     opt_gen,  LEARNING_RATE, DEVICE)
        load_checkpoint(CHECKPOINT_DIR, "discriminator.pth", discriminator, opt_disc, LEARNING_RATE, DEVICE)

    # ── Loss functions ─────────────────────────────────────────────────────────
    bce = nn.BCEWithLogitsLoss()
    l1  = nn.L1Loss()

    # ── Datasets & loaders ─────────────────────────────────────────────────────
    train_dataset = MapDataset(DATASET_ROOT, split="train", image_size=IMAGE_SIZE)
    val_dataset   = MapDataset(DATASET_ROOT, split="val",   image_size=IMAGE_SIZE)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=NUM_WORKERS)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    # ── Mixed precision scalers ────────────────────────────────────────────────
    scaler_gen  = torch.amp.GradScaler(DEVICE, enabled=AMP_ENABLED)
    scaler_disc = torch.amp.GradScaler(DEVICE, enabled=AMP_ENABLED)

    # ── Training loop ──────────────────────────────────────────────────────────
    d_losses, g_losses, val_g_losses = [], [], []
    best_val_loss = float("inf")

    for epoch in range(NUM_EPOCHS):
        tqdm.write(f"\nEpoch [{epoch+1}/{NUM_EPOCHS}]  LR: {scheduler_gen.get_last_lr()[0]:.6f}")
        generator.train()
        discriminator.train()
        d_loss, g_loss = train_one_epoch(generator, discriminator, train_loader, opt_gen, opt_disc, bce, l1, scaler_gen, scaler_disc)

        # ── Step LR schedulers ─────────────────────────────────────────────────
        scheduler_gen.step()
        scheduler_disc.step()

        # ── Validation loss ────────────────────────────────────────────────────
        val_loss = compute_val_loss(generator, val_loader, l1)
        tqdm.write(f"  Train G: {g_loss:.4f} | Val G: {val_loss:.4f}")

        d_losses.append(d_loss)
        g_losses.append(g_loss)
        val_g_losses.append(val_loss)
        plot_losses(d_losses, g_losses, val_g_losses)

        # ── Early stopping: save best model ────────────────────────────────────
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(generator, opt_gen, CHECKPOINT_DIR, "best_generator.pth")
            tqdm.write(f"  ★ New best val loss: {best_val_loss:.4f} — saved best_generator.pth")

        if (epoch + 1) % SAMPLE_EVERY == 0:
            save_samples(generator, val_loader, epoch + 1)

        if SAVE_MODEL and (epoch + 1) % 10 == 0:
            save_checkpoint(generator,     opt_gen,  CHECKPOINT_DIR, f"generator_epoch{epoch+1}.pth")
            save_checkpoint(discriminator, opt_disc, CHECKPOINT_DIR, f"discriminator_epoch{epoch+1}.pth")


if __name__ == "__main__":
    main()
