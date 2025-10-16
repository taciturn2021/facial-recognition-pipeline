# Quick Start: Video-Based Dataset Creation

## 1. Record Videos (1080p @ 30 FPS)

### Best Settings:
- **Resolution:** 1080p (1920x1080)
- **FPS:** 30 (NOT 60!)
- **Duration:** 10-20 seconds per video
- **Quantity:** 2-4 videos per person

### What to Record:
- Video 1: Slowly turn head left → center → right
- Video 2: Different expressions while talking
- Video 3 (optional): Move closer/farther from camera

### Place videos here:
```
dataset/
├── Abdullah/
│   ├── abdullah_vid1.mp4
│   └── abdullah_vid2.mp4
├── Abdul Muizz/
│   ├── muizz_vid1.mp4
│   └── muizz_vid2.mp4
└── ...
```

---

## 2. Extract Frames from Videos

```bash
python scripts/extract_frames_from_videos.py --dataset ./dataset
```

**What it does:**
- Finds all videos in dataset folders
- Extracts ~3 frames per second
- Removes blurry frames
- Removes duplicate frames
- Saves 20-50 high-quality frames per video

**Output:** JPG files saved in same folders as videos

---

## 3. Generate Embeddings

```bash
python scripts/generate_embeddings.py \
  --dataset ./dataset \
  --detector_dir ./scripts/detector \
  --embeddings_out ./artifacts/face_embeddings.json \
  --model_out ./artifacts/feature_extractor.h5 \
  --confidence 0.5
```

---

## 4. Test Recognition

```bash
python scripts/test_recognition.py --webcam \
  --embeddings ./artifacts/face_embeddings.json \
  --model ./artifacts/feature_extractor.h5 \
  --detector_dir ./scripts/detector \
  --confidence 0.5 \
  --threshold 0.7
```

**Note:** Increased threshold from 0.6 → 0.7 for better accuracy

---

## Why 30 FPS Instead of 60 FPS?

### 30 FPS ✅
- Sufficient frame diversity (frames are 0.033s apart)
- Script extracts every 10th frame = 3 frames/second = perfect
- Smaller file sizes, faster processing
- **Recommended for facial recognition datasets**

### 60 FPS ❌
- Too many near-identical frames
- Wastes storage and processing time
- No improvement in dataset quality
- Only useful for slow-motion, not for our use case

---

## Troubleshooting

### Too few frames extracted?
```bash
# Try lower blur threshold
python scripts/extract_frames_from_videos.py \
  --dataset ./dataset \
  --blur_threshold 80
```

### Want to see what's being extracted?
```bash
# Preview mode
python scripts/extract_frames_from_videos.py \
  --dataset ./dataset \
  --preview
```

### Still getting misidentifications?
1. Ensure equal quality videos for both people
2. Record in same lighting conditions
3. Increase recognition threshold to 0.75
4. Add more diverse videos (different expressions, angles)

---

## Full Workflow Example

```bash
# 1. Record videos (1080p @ 30fps) and place in dataset/PersonName/ folders

# 2. Extract frames
python scripts/extract_frames_from_videos.py --dataset ./dataset

# 3. (Optional) Review extracted frames, delete bad ones

# 4. Generate embeddings
python scripts/generate_embeddings.py \
  --dataset ./dataset \
  --detector_dir ./scripts/detector \
  --embeddings_out ./artifacts/face_embeddings.json \
  --model_out ./artifacts/feature_extractor.h5

# 5. Test with webcam
python scripts/test_recognition.py --webcam \
  --embeddings ./artifacts/face_embeddings.json \
  --model ./artifacts/feature_extractor.h5 \
  --detector_dir ./scripts/detector \
  --threshold 0.7

# Press 'q' to quit webcam test
```

---

## Expected Results

**Per 15-second video:**
- Input: 450 total frames
- Output: 20-35 high-quality, diverse frames ✅

**Benefits over individual photos:**
- ✅ 10x faster data collection
- ✅ More natural poses and expressions
- ✅ Better coverage of angles and variations
- ✅ Matches real-world webcam scenarios

**This approach should significantly improve recognition accuracy!** 🎯

