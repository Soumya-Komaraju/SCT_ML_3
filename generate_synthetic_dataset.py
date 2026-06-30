from pathlib import Path
import argparse
import cv2
import numpy as np


def make_dirs(root: Path) -> (Path, Path):
    base = root / "training_set"
    cats = base / "cats"
    dogs = base / "dogs"
    cats.mkdir(parents=True, exist_ok=True)
    dogs.mkdir(parents=True, exist_ok=True)
    return cats, dogs


def gen_cat(img_size: int, seed: int | None = None) -> np.ndarray:
    if seed is not None:
        np.random.seed(seed)
    img = np.zeros((img_size, img_size, 3), dtype=np.uint8) + 20
    # compute safe radius and center so drawing stays inside the image
    radius = max(1, img_size // 6)
    cx = img_size // 2 + np.random.randint(-6, 7)
    cy = img_size // 2 + np.random.randint(-6, 7)
    cx = int(np.clip(cx, radius, img_size - radius - 1))
    cy = int(np.clip(cy, radius, img_size - radius - 1))
    color = (0, int(200 + np.random.randint(0, 55)), 0)
    cv2.circle(img, (cx, cy), radius, color, -1)
    noise = np.random.randint(0, 40, (img_size, img_size, 3), dtype=np.uint8)
    img = cv2.add(img, noise)
    return img


def gen_dog(img_size: int, seed: int | None = None) -> np.ndarray:
    if seed is not None:
        np.random.seed(seed + 1)
    img = np.zeros((img_size, img_size, 3), dtype=np.uint8) + 20
    # rectangle size must be positive and within bounds
    pad = 8
    w = max(10, img_size - (pad * 2))
    h = max(10, img_size - (pad * 3))
    offset_x = np.random.randint(-6, 7)
    offset_y = np.random.randint(-6, 7)
    x1 = int(np.clip(pad + offset_x, 0, img_size - 2))
    y1 = int(np.clip(pad + offset_y, 0, img_size - 2))
    x2 = int(np.clip(x1 + w - 1, x1 + 1, img_size - 1))
    y2 = int(np.clip(y1 + h - 1, y1 + 1, img_size - 1))
    color = (int(200 + np.random.randint(0, 55)), 0, 0)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
    noise = np.random.randint(0, 40, (img_size, img_size, 3), dtype=np.uint8)
    img = cv2.add(img, noise)
    return img


def main():
    parser = argparse.ArgumentParser(description="Generate a small synthetic cat/dog dataset")
    parser.add_argument("--size", type=int, default=64, help="image size (pixels)")
    parser.add_argument("--num", type=int, default=60, help="images per class")
    parser.add_argument("--out", type=str, default=None, help="output folder (defaults to project training_set)")
    args = parser.parse_args()

    root = Path(args.out) if args.out else Path(__file__).parent
    cats_dir, dogs_dir = make_dirs(root)
    IMG_SIZE = args.size
    N = args.num

    print(f"Generating {N} images per class into {cats_dir.parent}...")
    for i in range(N):
        cat = gen_cat(IMG_SIZE, seed=i)
        dog = gen_dog(IMG_SIZE, seed=i)
        cat_path = cats_dir / f"cat_{i:03d}.jpg"
        dog_path = dogs_dir / f"dog_{i:03d}.jpg"
        if not cv2.imwrite(str(cat_path), cat):
            raise RuntimeError(f"Failed to write image {cat_path}")
        if not cv2.imwrite(str(dog_path), dog):
            raise RuntimeError(f"Failed to write image {dog_path}")
    print("Done generating dataset.")


if __name__ == '__main__':
    main()
