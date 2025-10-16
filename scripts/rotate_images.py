"""
Utility script to rotate images that are in wrong orientation.

Use this if you already extracted frames from vertical videos
and they came out horizontal.

Usage:
  # Rotate all landscape images to portrait in a folder
  python scripts/rotate_images.py --folder ./dataset/Abdullah --direction clockwise

  # Rotate entire dataset
  python scripts/rotate_images.py --dataset ./dataset --direction clockwise
  
  # Preview without saving
  python scripts/rotate_images.py --folder ./dataset/Abdullah --direction clockwise --preview
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rotate images that are in wrong orientation"
    )
    parser.add_argument(
        "--folder",
        type=str,
        default=None,
        help="Single folder to process",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Process all person folders in dataset directory",
    )
    parser.add_argument(
        "--direction",
        type=str,
        choices=["clockwise", "counterclockwise", "180"],
        default="clockwise",
        help="Rotation direction (clockwise = 90° right, counterclockwise = 90° left)",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Preview changes without saving",
    )
    parser.add_argument(
        "--only-landscape",
        action="store_true",
        help="Only rotate images that are wider than tall (landscape → portrait)",
    )
    return parser.parse_args()


def is_image_file(path: Path) -> bool:
    """Check if file is an image."""
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    return path.suffix.lower() in image_extensions


def rotate_image(image: np.ndarray, direction: str) -> np.ndarray:
    """Rotate image in specified direction."""
    if direction == "clockwise":
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    elif direction == "counterclockwise":
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif direction == "180":
        return cv2.rotate(image, cv2.ROTATE_180)
    else:
        return image


def process_folder(
    folder: Path,
    direction: str,
    preview: bool,
    only_landscape: bool,
) -> int:
    """Process all images in a folder."""
    if not folder.exists():
        print(f"[ERROR] Folder not found: {folder}")
        return 0
    
    image_files = [p for p in folder.rglob("*") if p.is_file() and is_image_file(p)]
    
    if not image_files:
        print(f"[INFO] No images found in: {folder}")
        return 0
    
    print(f"[INFO] Processing {len(image_files)} images in: {folder.name}")
    rotated_count = 0
    
    for img_path in image_files:
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[WARN] Could not read: {img_path.name}")
            continue
        
        height, width = img.shape[:2]
        
        # If only_landscape, skip portrait images
        if only_landscape and height > width:
            continue
        
        # Rotate
        rotated = rotate_image(img, direction)
        
        if preview:
            # Show side-by-side comparison
            combined = np.hstack([
                cv2.resize(img, (300, 400)) if height > width else cv2.resize(img, (400, 300)),
                cv2.resize(rotated, (300, 400)) if rotated.shape[0] > rotated.shape[1] else cv2.resize(rotated, (400, 300))
            ])
            cv2.imshow(f"Original (left) → Rotated (right): {img_path.name}", combined)
            key = cv2.waitKey(0)
            cv2.destroyAllWindows()
            
            if key == ord('q'):
                print("[INFO] Quitting preview...")
                break
        else:
            # Save rotated image
            cv2.imwrite(str(img_path), rotated, [cv2.IMWRITE_JPEG_QUALITY, 95])
            rotated_count += 1
    
    if not preview:
        print(f"[INFO] Rotated {rotated_count} images")
    
    return rotated_count


def main() -> None:
    args = parse_args()
    
    if not args.folder and not args.dataset:
        print("[ERROR] Please provide --folder or --dataset")
        sys.exit(1)
    
    direction = args.direction
    preview = args.preview
    only_landscape = args.only_landscape
    
    print("="*60)
    print("Image Rotation Tool")
    print("="*60)
    print(f"Direction: {direction}")
    print(f"Preview mode: {'ON' if preview else 'OFF'}")
    print(f"Only landscape: {'YES' if only_landscape else 'NO'}")
    print("="*60)
    
    if preview:
        print("[INFO] Preview mode: Press any key to continue, 'q' to quit")
    
    total_rotated = 0
    
    if args.folder:
        folder = Path(args.folder).resolve()
        total_rotated = process_folder(folder, direction, preview, only_landscape)
    
    elif args.dataset:
        dataset_dir = Path(args.dataset).resolve()
        if not dataset_dir.exists():
            print(f"[ERROR] Dataset directory not found: {dataset_dir}")
            sys.exit(1)
        
        person_dirs = [p for p in dataset_dir.iterdir() if p.is_dir()]
        if not person_dirs:
            print(f"[WARN] No person subfolders found in: {dataset_dir}")
            return
        
        for person_dir in sorted(person_dirs):
            count = process_folder(person_dir, direction, preview, only_landscape)
            total_rotated += count
    
    print("="*60)
    if preview:
        print("[INFO] Preview complete!")
    else:
        print(f"[INFO] Total images rotated: {total_rotated}")
        print("[INFO] Done!")
    print("="*60)


if __name__ == "__main__":
    main()

