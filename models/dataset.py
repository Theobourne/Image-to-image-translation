import os
import random
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF

class MapDataset(Dataset):
    def __init__(self, root_dir, split="train", image_size=256, augment=None):
        """
        Args:
            root_dir:   path to the dataset root (e.g. 'dataset')
            split:      'train' or 'val'
            image_size: size to resize images to
            augment:    if None, augmentation is applied for 'train' only
        """
        self.satellite_dir = os.path.join(root_dir, "Satelite", split)
        self.admin_dir = os.path.join(root_dir, "Administrative", split)
        self.image_files = sorted(os.listdir(self.satellite_dir))
        self.image_size = image_size
        self.augment = augment if augment is not None else (split == "train")

        self.base_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
        ])
        self.to_tensor_normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # normalize to [-1, 1]
        ])
        # Color jitter applied to satellite image only (lighting variation)
        self.color_jitter = transforms.ColorJitter(
            brightness=0.2, contrast=0.2, saturation=0.2
        )

    def _joint_augment(self, satellite, admin):
        """Apply identical spatial transforms to both images to keep them aligned."""

        # Random horizontal flip
        if random.random() > 0.5:
            satellite = TF.hflip(satellite)
            admin = TF.hflip(admin)

        # Random vertical flip
        if random.random() > 0.5:
            satellite = TF.vflip(satellite)
            admin = TF.vflip(admin)

        # Random crop: scale up slightly then crop back to image_size
        crop_size = self.image_size
        scale_size = int(self.image_size * 1.12)  # ~12% larger
        satellite = TF.resize(satellite, (scale_size, scale_size))
        admin = TF.resize(admin, (scale_size, scale_size))
        i, j, h, w = transforms.RandomCrop.get_params(satellite, output_size=(crop_size, crop_size))
        satellite = TF.crop(satellite, i, j, h, w)
        admin = TF.crop(admin, i, j, h, w)

        return satellite, admin

    def __len__(self):  
        return len(self.image_files)

    def __getitem__(self, idx):
        satellite_filename = self.image_files[idx]
        admin_filename = self.image_files[idx]

        satellite_img = Image.open(os.path.join(self.satellite_dir, satellite_filename)).convert("RGB")
        admin_img = Image.open(os.path.join(self.admin_dir, admin_filename)).convert("RGB")

        # Resize both to base size
        satellite_img = self.base_transform(satellite_img)
        admin_img = self.base_transform(admin_img)

        if self.augment:
            # Spatial augmentation applied identically to both images
            satellite_img, admin_img = self._joint_augment(satellite_img, admin_img)
            # Color jitter applied to satellite only
            satellite_img = self.color_jitter(satellite_img)

        satellite_img = self.to_tensor_normalize(satellite_img)
        admin_img = self.to_tensor_normalize(admin_img)

        return satellite_img, admin_img
    
class MapDatasetUnpaired(Dataset):
    def __init__(self, root_dir, split="train", image_size=256, augment=None):
        super().__init__()
        self.satellite_dir = os.path.join(root_dir, "Satelite", split)
        self.admin_dir = os.path.join(root_dir, "Administrative", split)
        self.satellite_files = sorted(os.listdir(self.satellite_dir))
        self.admin_files = sorted(os.listdir(self.admin_dir))
        self.image_size = image_size
        self.augment = augment if augment is not None else (split == "train")
        self.base_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
        ])
        self.to_tensor_normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # normalize to [-1, 1]
        ])
        # Color jitter applied to satellite image only (lighting variation)
        self.color_jitter = transforms.ColorJitter(
            brightness=0.2, contrast=0.2, saturation=0.2
        )
    def apply_augment(self, img):
        # Random horizontal flip
        if random.random() > 0.5:
            img = TF.hflip(img)
        # Random vertical flip
        if random.random() > 0.5:
            img = TF.vflip(img)
        # Random crop: scale up slightly then crop back to image_size
        crop_size = self.image_size
        scale_size = int(self.image_size * 1.12)  # ~12% larger
        img = TF.resize(img, (scale_size, scale_size))
        i, j, h, w = transforms.RandomCrop.get_params(img, output_size=(crop_size, crop_size))
        img = TF.crop(img, i, j, h, w)
        return img
    
    def __len__(self):
        return max(len(self.satellite_files), len(self.admin_files))
    
    def __getitem__(self, idx):
        sat_filename = self.satellite_files[idx % len(self.satellite_files)]
        admin_filename = self.admin_files[idx % len(self.admin_files)]  # independent index

        satellite_img = Image.open(os.path.join(self.satellite_dir, sat_filename)).convert("RGB")
        admin_img = Image.open(os.path.join(self.admin_dir, admin_filename)).convert("RGB")

        # Resize both to base size
        satellite_img = self.base_transform(satellite_img)
        admin_img = self.base_transform(admin_img)

        if self.augment:
            # Spatial augmentation applied identically to both images
            satellite_img, admin_img = self.apply_augment(satellite_img), self.apply_augment(admin_img)
            # Color jitter applied to satellite only
            satellite_img = self.color_jitter(satellite_img)

        satellite_img = self.to_tensor_normalize(satellite_img)
        admin_img = self.to_tensor_normalize(admin_img)

        return satellite_img, admin_img 