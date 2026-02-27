import torch
import sys
import os
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")  # non-interactive backend, safe for training scripts
import matplotlib.pyplot as plt

from dataset import MapDatasetUnpaired
from cycle_generator_model import Generator
from discriminator_model import Discriminator, CycleDiscriminator
from utils import save_checkpoint, load_checkpoint, seed_everything

# ── Hyperparameters ────────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AMP_ENABLED = torch.cuda.is_available()  # mixed precision only makes sense on CUDA

if torch.cuda.is_available():
    print(f"Running on GPU: {torch.cuda.get_device_name(0)}")
else:
    print("Running on CPU")
LEARNING_RATE = 2e-4
BATCH_SIZE = 2  # CycleGAN has 4 models in memory simultaneously — keep batch size small
NUM_EPOCHS = 300
LR_DECAY_EPOCH = 200        # hold LR for first 2/3 of training, then decay over final 1/3
L1_LAMBDA = 10           # standard CycleGAN value — was 100 which over-suppressed adversarial signal
LAMBDA_IDENTITY = 5      # standard CycleGAN value — half of L1_LAMBDA
DATASET_ROOT   = os.path.join(os.path.dirname(__file__), "..", "dataset")
OUTPUT_ROOT    = os.path.join(os.path.dirname(__file__), "..", "cycle_output")
IMAGE_SIZE = 256
NUM_WORKERS = 0  # Windows multiprocessing with DataLoader requires 0
SAVE_MODEL = True
LOAD_MODEL = False   # set True to resume training from a checkpoint
START_EPOCH = 0   # set to the last completed epoch when resuming, 0 for fresh start
CHECKPOINT_DIR = os.path.join(OUTPUT_ROOT, "checkpoints")
SAMPLE_DIR     = os.path.join(OUTPUT_ROOT, "samples")
LOSS_PLOT_PATH = os.path.join(OUTPUT_ROOT, "loss_plot.png")
SAMPLE_EVERY = 10  # save sample images every N epochs
LABEL_SMOOTHING = 1.0       # no smoothing — discriminator needs stronger real signal
DISC_TRAIN_FREQ = 1         # train discriminator every batch — it needs to catch up
DISC_NOISE_STD  = 0.0       # no noise — was making it too easy to fool discriminator
# ──────────────────────────────────────────────────────────────────────────────

def train_one_epoch(Discriminator_Admisintative, Discriminator_Satelite, Generator_Admisintative, Generator_Satelite, loader, optimizer_Discriminator, optimizer_Generator, L1, MSE, generator_scaler, discriminator_scaler):
    loop = tqdm(loader, leave=True)
    epoch_d_admin_loss = 0.0
    epoch_d_sat_loss   = 0.0
    epoch_g_admin_loss = 0.0
    epoch_g_sat_loss   = 0.0
    epoch_cycle_loss   = 0.0
    epoch_identity_loss = 0.0

    for idx, (admin_imgs, sat_imgs) in enumerate(loop):
        admin_imgs = admin_imgs.to(DEVICE)
        sat_imgs = sat_imgs.to(DEVICE)

        #Training the discriminators
        with torch.amp.autocast('cuda', enabled=AMP_ENABLED):
            #Calculating the discriminator losses for administrative discriminator:
            fake_admin = Generator_Satelite(sat_imgs + torch.randn_like(sat_imgs) * DISC_NOISE_STD)
            discriminator_admin_real = Discriminator_Admisintative(admin_imgs + torch.randn_like(admin_imgs) * DISC_NOISE_STD)
            discriminator_admin_fake = Discriminator_Admisintative(fake_admin.detach() + torch.randn_like(fake_admin) * DISC_NOISE_STD)
            discriminator_admin_real_loss = MSE(discriminator_admin_real, torch.ones_like(discriminator_admin_real) * LABEL_SMOOTHING)
            discriminator_admin_fake_loss = MSE(discriminator_admin_fake, torch.zeros_like(discriminator_admin_fake))
            discriminator_admin_loss = (discriminator_admin_real_loss + discriminator_admin_fake_loss) / 2
            #Calculating the discriminator losses for satellite discriminator:
            fake_sat = Generator_Admisintative(admin_imgs + torch.randn_like(admin_imgs) * DISC_NOISE_STD)
            discriminator_sat_real = Discriminator_Satelite(sat_imgs + torch.randn_like(sat_imgs) * DISC_NOISE_STD)
            discriminator_sat_fake = Discriminator_Satelite(fake_sat.detach() + torch.randn_like(fake_sat) * DISC_NOISE_STD)
            discriminator_sat_real_loss = MSE(discriminator_sat_real, torch.ones_like(discriminator_sat_real) * LABEL_SMOOTHING)
            discriminator_sat_fake_loss = MSE(discriminator_sat_fake, torch.zeros_like(discriminator_sat_fake))
            discriminator_sat_loss = (discriminator_sat_real_loss + discriminator_sat_fake_loss) / 2
            #Combined discriminator loss:
            discriminator_loss = (discriminator_admin_loss + discriminator_sat_loss) / 2

        optimizer_Discriminator.zero_grad()
        discriminator_scaler.scale(discriminator_loss).backward()
        discriminator_scaler.step(optimizer_Discriminator)
        discriminator_scaler.update()
        torch.cuda.empty_cache()  # free fragmented memory before generator forward passes
        #Training the generators
        with torch.amp.autocast('cuda', enabled=AMP_ENABLED):
            #Recompute fake images for generator loss (can't reuse from above since they were detached for discriminator training):
            fake_admin = Generator_Satelite(sat_imgs)
            fake_sat = Generator_Admisintative(admin_imgs)
            #Adversarial losses:
            generator_admin_loss = MSE(Discriminator_Admisintative(fake_admin), torch.ones_like(discriminator_admin_fake) * LABEL_SMOOTHING)
            generator_sat_loss = MSE(Discriminator_Satelite(fake_sat), torch.ones_like(discriminator_sat_fake) * LABEL_SMOOTHING)
            #Cycle consistency losses:
            cycle_admin = Generator_Satelite(fake_sat)
            cycle_sat = Generator_Admisintative(fake_admin)
            cycle_admin_loss = L1(cycle_admin, admin_imgs) * L1_LAMBDA
            cycle_sat_loss = L1(cycle_sat, sat_imgs) * L1_LAMBDA
            # Identity losses — feed image into generator of same domain
            # G_sat(admin) should return admin unchanged (already in target domain)
            # G_admin(sat) should return sat unchanged (already in target domain)
            identity_admin = Generator_Satelite(admin_imgs)
            identity_sat   = Generator_Admisintative(sat_imgs)
            identity_admin_loss = L1(identity_admin, admin_imgs) * LAMBDA_IDENTITY
            identity_sat_loss   = L1(identity_sat,   sat_imgs)   * LAMBDA_IDENTITY
            #Combined generator loss:
            generator_loss = (generator_admin_loss + generator_sat_loss
                            + cycle_admin_loss + cycle_sat_loss
                            + identity_admin_loss + identity_sat_loss)

        optimizer_Generator.zero_grad()
        generator_scaler.scale(generator_loss).backward()
        generator_scaler.step(optimizer_Generator)
        generator_scaler.update()

        epoch_d_admin_loss  += discriminator_admin_loss.item()
        epoch_d_sat_loss    += discriminator_sat_loss.item()
        epoch_g_admin_loss  += generator_admin_loss.item()
        epoch_g_sat_loss    += generator_sat_loss.item()
        epoch_cycle_loss    += (cycle_admin_loss + cycle_sat_loss).item()
        epoch_identity_loss += (identity_admin_loss + identity_sat_loss).item()
        loop.set_postfix(
            D_map=discriminator_admin_loss.item(),
            D_sat=discriminator_sat_loss.item(),
            G=generator_loss.item(),
        )

    n = len(loader)
    return (
        epoch_d_admin_loss  / n,
        epoch_d_sat_loss    / n,
        epoch_g_admin_loss  / n,
        epoch_g_sat_loss    / n,
        epoch_cycle_loss    / n,
        epoch_identity_loss / n,
    )


def save_samples(gen_sat2map, gen_map2sat, val_loader, epoch, num_samples=4):
    """Save a grid showing both translation directions:
       Row top:    Satellite | Sat→Map (generated) 
       Row bottom: Admin Map | Map→Sat (generated)
    """
    os.makedirs(SAMPLE_DIR, exist_ok=True)
    gen_sat2map.eval()
    gen_map2sat.eval()

    with torch.no_grad():
        admin_imgs, sat_imgs = next(iter(val_loader))
        # clamp num_samples to however many images the batch actually contains
        num_samples = min(num_samples, sat_imgs.size(0))
        sat_imgs   = sat_imgs[:num_samples].to(DEVICE)
        admin_imgs = admin_imgs[:num_samples].to(DEVICE)
        fake_admin = gen_sat2map(sat_imgs)
        fake_sat   = gen_map2sat(admin_imgs)

    def denorm(t):
        return (t * 0.5 + 0.5).clamp(0, 1)

    # Create subplots AFTER num_samples is clamped to actual batch size
    fig, axes = plt.subplots(num_samples * 2, 2, figsize=(8, num_samples * 8))

    for i in range(num_samples):
        # Top row pair: Satellite input → Generated map
        axes[i * 2,     0].imshow(denorm(sat_imgs[i]).cpu().permute(1, 2, 0))
        axes[i * 2,     0].set_title("Satellite (Input)" if i == 0 else "", fontsize=11)
        axes[i * 2,     1].imshow(denorm(fake_admin[i]).cpu().permute(1, 2, 0))
        axes[i * 2,     1].set_title("→ Generated Map" if i == 0 else "", fontsize=11)
        # Bottom row pair: Admin map input → Generated satellite
        axes[i * 2 + 1, 0].imshow(denorm(admin_imgs[i]).cpu().permute(1, 2, 0))
        axes[i * 2 + 1, 0].set_title("Admin Map (Input)" if i == 0 else "", fontsize=11)
        axes[i * 2 + 1, 1].imshow(denorm(fake_sat[i]).cpu().permute(1, 2, 0))
        axes[i * 2 + 1, 1].set_title("→ Generated Satellite" if i == 0 else "", fontsize=11)

        for ax in axes[i * 2: i * 2 + 2]:
            for a in ax:
                a.axis("off")

    plt.suptitle(f"Epoch {epoch}", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(SAMPLE_DIR, f"epoch_{epoch:04d}.png"))
    plt.close()

    gen_sat2map.train()
    gen_map2sat.train()


def plot_losses(history, save_path=LOSS_PLOT_PATH):
    """Plot all 6 tracked losses on two subplots — discriminators and generators."""
    epochs = range(1, len(history["d_admin"]) + 1)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # ── Discriminator losses ───────────────────────────────────────────────────
    ax1.plot(epochs, history["d_admin"], label="D Map (admin)",    color="crimson")
    ax1.plot(epochs, history["d_sat"],   label="D Satellite",      color="tomato", linestyle="--")
    ax1.set_ylabel("Loss")
    ax1.set_title("Discriminator Losses")
    ax1.legend()

    # ── Generator losses ───────────────────────────────────────────────────────
    ax2.plot(epochs, history["g_admin"],   label="G Sat→Map (adv)",   color="steelblue")
    ax2.plot(epochs, history["g_sat"],     label="G Map→Sat (adv)",   color="cornflowerblue", linestyle="--")
    ax2.plot(epochs, history["cycle"],     label="Cycle Loss",        color="seagreen")
    ax2.plot(epochs, history["identity"],  label="Identity Loss",     color="orange")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.set_title("Generator Losses")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def main():
    os.makedirs(OUTPUT_ROOT,    exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(SAMPLE_DIR,     exist_ok=True)
    Discriminator_Admisintative = CycleDiscriminator(in_channels=3).to(DEVICE)
    Discriminator_Satelite = CycleDiscriminator(in_channels=3).to(DEVICE)
    Generator_Admisintative = Generator(img_channels=3, num_residuals=9).to(DEVICE)
    Generator_Satelite = Generator(img_channels=3, num_residuals=9).to(DEVICE)
    optimizer_Discriminator = torch.optim.Adam(
        list(Discriminator_Admisintative.parameters()) + list(Discriminator_Satelite.parameters()),
        lr=LEARNING_RATE, betas=(0.5, 0.999)
    )
    optimizer_Generator = torch.optim.Adam(
        list(Generator_Admisintative.parameters()) + list(Generator_Satelite.parameters()),
        lr=LEARNING_RATE, betas=(0.5, 0.999)
    )

    L1 = nn.L1Loss()
    MSE = nn.MSELoss()

    # ── Load checkpoints if resuming ───────────────────────────────────────────
    if LOAD_MODEL:
        load_checkpoint(CHECKPOINT_DIR, f"gen_admin_epoch{START_EPOCH}.pth",  Generator_Admisintative,     optimizer_Generator,     LEARNING_RATE, DEVICE)
        load_checkpoint(CHECKPOINT_DIR, f"gen_sat_epoch{START_EPOCH}.pth",    Generator_Satelite,          optimizer_Generator,     LEARNING_RATE, DEVICE)
        load_checkpoint(CHECKPOINT_DIR, f"disc_admin_epoch{START_EPOCH}.pth", Discriminator_Admisintative, optimizer_Discriminator, LEARNING_RATE, DEVICE)
        load_checkpoint(CHECKPOINT_DIR, f"disc_sat_epoch{START_EPOCH}.pth",   Discriminator_Satelite,      optimizer_Discriminator, LEARNING_RATE, DEVICE)
    dataset     = MapDatasetUnpaired(root_dir=DATASET_ROOT, split="train", image_size=IMAGE_SIZE)
    val_dataset = MapDatasetUnpaired(root_dir=DATASET_ROOT, split="val",   image_size=IMAGE_SIZE)
    loader      = DataLoader(dataset,     batch_size=BATCH_SIZE, shuffle=True,  num_workers=NUM_WORKERS)
    val_loader  = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    generator_scaler     = torch.amp.GradScaler('cuda', enabled=AMP_ENABLED)
    discriminator_scaler = torch.amp.GradScaler('cuda', enabled=AMP_ENABLED)

    history = {"d_admin": [], "d_sat": [], "g_admin": [], "g_sat": [], "cycle": [], "identity": []}

    for epoch in range(START_EPOCH, NUM_EPOCHS):
        tqdm.write(f"\nEpoch [{epoch+1}/{NUM_EPOCHS}]")
        d_admin, d_sat, g_admin, g_sat, cycle, identity = train_one_epoch(
            Discriminator_Admisintative, Discriminator_Satelite,
            Generator_Admisintative, Generator_Satelite,
            loader, optimizer_Discriminator, optimizer_Generator,
            L1, MSE, generator_scaler, discriminator_scaler
        )
        tqdm.write(f"  D_map: {d_admin:.4f} | D_sat: {d_sat:.4f} | G_map: {g_admin:.4f} | G_sat: {g_sat:.4f} | Cycle: {cycle:.4f} | Identity: {identity:.4f}")

        history["d_admin"].append(d_admin)
        history["d_sat"].append(d_sat)
        history["g_admin"].append(g_admin)
        history["g_sat"].append(g_sat)
        history["cycle"].append(cycle)
        history["identity"].append(identity)
        plot_losses(history)

        if SAVE_MODEL and (epoch + 1) % 10 == 0:
            save_checkpoint(Generator_Admisintative,     optimizer_Generator,     CHECKPOINT_DIR, f"gen_admin_epoch{epoch+1}.pth")
            save_checkpoint(Generator_Satelite,          optimizer_Generator,     CHECKPOINT_DIR, f"gen_sat_epoch{epoch+1}.pth")
            save_checkpoint(Discriminator_Admisintative, optimizer_Discriminator, CHECKPOINT_DIR, f"disc_admin_epoch{epoch+1}.pth")
            save_checkpoint(Discriminator_Satelite,      optimizer_Discriminator, CHECKPOINT_DIR, f"disc_sat_epoch{epoch+1}.pth")

        if (epoch + 1) % SAMPLE_EVERY == 0:
            save_samples(Generator_Satelite, Generator_Admisintative, val_loader, epoch + 1)


if __name__ == "__main__":
    main()