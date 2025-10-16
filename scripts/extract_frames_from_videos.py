"""
Extract high-quality frames from videos in dataset folders for facial recognition.

This script:
- Scans all dataset subfolders for video files
- Extracts frames at regular intervals
- Filters out blurry frames using Laplacian variance
- Removes duplicate/very similar frames
- Saves only high-quality, diverse frames

Usage:
  python scripts/extract_frames_from_videos.py --dataset ./dataset --interval 10 --blur_threshold 100 --similarity_threshold 0.95

Video Recording Recommendations:
- Resolution: 1080p (1920x1080)
- FPS: 30 fps (60 fps creates too much redundancy)
- Duration: 10-20 seconds per video
- Instructions for subject:
  - Slowly turn head left to right
  - Look slightly up and down
  - Natural expressions (talk, smile, neutral)
  - Move slightly closer/farther from camera
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple, Optional

import cv2
import numpy as np

try:
    from PIL import Image, ExifTags
    PILLOW_AVAILABLE = True
except ImportError:
    PILLOW_AVAILABLE = False
    print("[WARN] Pillow not installed. Video rotation metadata will be ignored.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract high-quality frames from videos in dataset folders"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=str(Path.cwd() / "dataset"),
        help="Path to dataset directory with person subfolders",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=10,
        help="Extract every Nth frame (default: 10 = extract 1 frame per 10 frames)",
    )
    parser.add_argument(
        "--blur_threshold",
        type=float,
        default=100.0,
        help="Minimum Laplacian variance to accept frame (higher = sharper). Default: 100",
    )
    parser.add_argument(
        "--similarity_threshold",
        type=float,
        default=0.95,
        help="Skip frame if similarity to previous frame exceeds this (0-1). Default: 0.95",
    )
    parser.add_argument(
        "--min_frames",
        type=int,
        default=20,
        help="Minimum number of frames to extract per video (default: 20)",
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=50,
        help="Maximum number of frames to extract per video (default: 50)",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Show preview of extracted frames (press any key to continue)",
    )
    parser.add_argument(
        "--no-rotate",
        action="store_true",
        help="Disable auto-rotation of portrait videos (keep original orientation)",
    )
    return parser.parse_args()


def is_video_file(path: Path) -> bool:
    """Check if file is a common video format."""
    video_extensions = {
        ".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", 
        ".m4v", ".mpg", ".mpeg", ".3gp", ".webm"
    }
    return path.suffix.lower() in video_extensions


def auto_rotate_frame(frame: np.ndarray) -> np.ndarray:
    """
    Auto-rotate frame if it appears to be recorded in portrait mode.
    
    This handles the common issue where phones record vertical videos
    but store frames horizontally with rotation metadata that OpenCV ignores.
    
    Strategy: If frame is wider than tall, try rotating and check if
    the rotated version makes more sense (simple heuristic).
    """
    height, width = frame.shape[:2]
    
    # If already portrait (taller than wide), keep as-is
    if height > width:
        return frame
    
    # If landscape, it might need rotation
    # For phone videos, usually need 90° clockwise or counter-clockwise
    # We'll try 90° clockwise first (most common for portrait videos)
    rotated = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    
    # Return rotated version (portrait orientation)
    # User can add --no-rotate flag if they want landscape videos
    return rotated


def compute_blur_score(image: np.ndarray) -> float:
    """
    Compute blur score using Laplacian variance.
    Higher score = sharper image.
    Typical threshold: 100-200 (depends on image quality).
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    return float(laplacian_var)


def compute_frame_similarity(frame1: np.ndarray, frame2: np.ndarray) -> float:
    """
    Compute structural similarity between two frames.
    Returns value between 0 (completely different) and 1 (identical).
    Uses histogram comparison for efficiency.
    """
    # Resize to speed up comparison
    small1 = cv2.resize(frame1, (64, 64))
    small2 = cv2.resize(frame2, (64, 64))
    
    # Convert to grayscale
    gray1 = cv2.cvtColor(small1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(small2, cv2.COLOR_BGR2GRAY)
    
    # Compute histograms
    hist1 = cv2.calcHist([gray1], [0], None, [256], [0, 256])
    hist2 = cv2.calcHist([gray2], [0], None, [256], [0, 256])
    
    # Normalize histograms
    cv2.normalize(hist1, hist1, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    cv2.normalize(hist2, hist2, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    
    # Compute correlation
    similarity = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
    return float(similarity)


def extract_frames_from_video(
    video_path: Path,
    interval: int,
    blur_threshold: float,
    similarity_threshold: float,
    min_frames: int,
    max_frames: int,
    preview: bool = False,
    auto_rotate: bool = True,
) -> List[Tuple[np.ndarray, int, float]]:
    """
    Extract high-quality frames from video.
    
    Returns:
        List of tuples: (frame, frame_number, blur_score)
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[ERROR] Could not open video: {video_path}")
        return []
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = total_frames / fps if fps > 0 else 0
    
    print(f"[INFO] Video: {video_path.name}")
    print(f"[INFO]   Total frames: {total_frames}, FPS: {fps:.1f}, Duration: {duration:.1f}s")
    
    extracted_frames: List[Tuple[np.ndarray, int, float]] = []
    frame_idx = 0
    last_accepted_frame: Optional[np.ndarray] = None
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Auto-rotate if needed (handles portrait videos)
        if auto_rotate:
            frame = auto_rotate_frame(frame)
        
        # Only process frames at specified interval
        if frame_idx % interval != 0:
            frame_idx += 1
            continue
        
        # Check blur
        blur_score = compute_blur_score(frame)
        if blur_score < blur_threshold:
            frame_idx += 1
            continue
        
        # Check similarity to previous frame
        if last_accepted_frame is not None:
            similarity = compute_frame_similarity(frame, last_accepted_frame)
            if similarity > similarity_threshold:
                frame_idx += 1
                continue
        
        # Accept this frame
        extracted_frames.append((frame.copy(), frame_idx, blur_score))
        last_accepted_frame = frame.copy()
        
        if preview:
            preview_frame = frame.copy()
            cv2.putText(
                preview_frame,
                f"Frame {frame_idx} | Blur: {blur_score:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.imshow("Extracted Frame Preview", preview_frame)
            cv2.waitKey(1)
        
        # Stop if we've reached max frames
        if len(extracted_frames) >= max_frames:
            print(f"[INFO]   Reached maximum frame limit ({max_frames})")
            break
        
        frame_idx += 1
    
    cap.release()
    if preview:
        cv2.destroyAllWindows()
    
    # Check if we have enough frames
    if len(extracted_frames) < min_frames:
        print(f"[WARN]   Only extracted {len(extracted_frames)} frames (minimum: {min_frames})")
        print(f"[WARN]   Consider lowering --blur_threshold or --interval")
    
    print(f"[INFO]   Extracted {len(extracted_frames)} high-quality frames")
    return extracted_frames


def save_frames(
    frames: List[Tuple[np.ndarray, int, float]],
    video_path: Path,
    output_dir: Path,
) -> int:
    """
    Save extracted frames to output directory.
    
    Returns:
        Number of frames saved
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    video_name = video_path.stem  # filename without extension
    saved_count = 0
    
    for idx, (frame, frame_num, blur_score) in enumerate(frames):
        output_filename = f"{video_name}_frame{frame_num:05d}_blur{int(blur_score)}.jpg"
        output_path = output_dir / output_filename
        
        # Save with high quality
        cv2.imwrite(
            str(output_path),
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 95]
        )
        saved_count += 1
    
    print(f"[INFO]   Saved {saved_count} frames to: {output_dir}")
    return saved_count


def process_dataset(
    dataset_dir: Path,
    interval: int,
    blur_threshold: float,
    similarity_threshold: float,
    min_frames: int,
    max_frames: int,
    preview: bool,
    auto_rotate: bool = True,
) -> None:
    """
    Process all videos in dataset directory structure.
    """
    if not dataset_dir.exists():
        print(f"[ERROR] Dataset directory not found: {dataset_dir}")
        sys.exit(1)
    
    # Find all person directories
    person_dirs = [p for p in dataset_dir.iterdir() if p.is_dir()]
    if not person_dirs:
        print(f"[WARN] No person subfolders found in: {dataset_dir}")
        return
    
    total_videos = 0
    total_frames_extracted = 0
    
    for person_dir in sorted(person_dirs):
        person_name = person_dir.name
        print(f"\n[INFO] Processing person: {person_name}")
        
        # Find all video files in this person's directory (including subdirectories)
        video_files = [p for p in person_dir.rglob("*") if p.is_file() and is_video_file(p)]
        
        if not video_files:
            print(f"[INFO]   No video files found")
            continue
        
        print(f"[INFO]   Found {len(video_files)} video(s)")
        
        for video_path in sorted(video_files):
            total_videos += 1
            
            # Extract frames
            frames = extract_frames_from_video(
                video_path=video_path,
                interval=interval,
                blur_threshold=blur_threshold,
                similarity_threshold=similarity_threshold,
                min_frames=min_frames,
                max_frames=max_frames,
                preview=preview,
                auto_rotate=auto_rotate,
            )
            
            if not frames:
                continue
            
            # Save frames in the same directory as the video
            output_dir = video_path.parent
            saved = save_frames(frames, video_path, output_dir)
            total_frames_extracted += saved
    
    # Summary
    print(f"\n{'='*60}")
    print(f"[SUMMARY] Processing complete!")
    print(f"[SUMMARY] Total videos processed: {total_videos}")
    print(f"[SUMMARY] Total frames extracted: {total_frames_extracted}")
    print(f"{'='*60}")
    
    if total_videos > 0:
        print(f"\n[NEXT STEP] Regenerate embeddings with:")
        print(f"  python scripts/generate_embeddings.py \\")
        print(f"    --dataset ./dataset \\")
        print(f"    --detector_dir ./scripts/detector \\")
        print(f"    --embeddings_out ./artifacts/face_embeddings.json \\")
        print(f"    --model_out ./artifacts/feature_extractor.h5 \\")
        print(f"    --confidence 0.5")


def main() -> None:
    args = parse_args()
    
    dataset_dir = Path(args.dataset).resolve()
    interval = args.interval
    blur_threshold = args.blur_threshold
    similarity_threshold = args.similarity_threshold
    min_frames = args.min_frames
    max_frames = args.max_frames
    preview = args.preview
    auto_rotate = not args.no_rotate  # Invert the flag
    
    print("="*60)
    print("Video Frame Extraction Tool for Facial Recognition Dataset")
    print("="*60)
    print(f"Dataset directory: {dataset_dir}")
    print(f"Frame interval: Every {interval} frames")
    print(f"Blur threshold: {blur_threshold:.1f}")
    print(f"Similarity threshold: {similarity_threshold:.2f}")
    print(f"Frame range: {min_frames}-{max_frames} per video")
    print(f"Preview mode: {'ON' if preview else 'OFF'}")
    print(f"Auto-rotate portrait videos: {'ON' if auto_rotate else 'OFF'}")
    print("="*60)
    
    process_dataset(
        dataset_dir=dataset_dir,
        interval=interval,
        blur_threshold=blur_threshold,
        similarity_threshold=similarity_threshold,
        min_frames=min_frames,
        max_frames=max_frames,
        preview=preview,
        auto_rotate=auto_rotate,
    )


if __name__ == "__main__":
    main()

