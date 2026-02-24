import argparse
from pathlib import Path
from PIL import Image

def split_image(image_path: Path, output_A: Path, output_B: Path):
    output_A.parent.mkdir(parents=True, exist_ok=True)
    output_B.parent.mkdir(parents=True, exist_ok=True)
    img = Image.open(image_path)
    width, height = img.size
    left_half = img.crop((0, 0, width // 2, height))
    right_half = img.crop((width // 2, 0, width, height))
    left_half.save(output_A)
    right_half.save(output_B)

def main():
    for split in ["train", "val"]:
        input_dir = Path("maps") / split
        out_a = Path("dataset/Satelite") / split
        out_b = Path("dataset/Administrative") / split
        for img_path in input_dir.glob("*.jpg"):
            split_image(img_path, out_a / img_path.name, out_b / img_path.name)


if __name__ == "__main__":
    main()