# Video Recording Guide for Facial Recognition Dataset

## Optimal Video Recording Settings

### **Recommended Settings:**
- **Resolution:** 1080p (1920x1080) ✅
- **Frame Rate:** **30 FPS** ✅ (NOT 60 FPS)
- **Duration:** 10-20 seconds per video
- **Format:** MP4 (H.264 codec)
- **Lighting:** Good, even lighting (avoid harsh shadows)

### **Why 30 FPS instead of 60 FPS?**

**30 FPS is optimal because:**
- ✅ **Sufficient diversity:** At 30 FPS, frames 0.033s apart are different enough
- ✅ **Less redundancy:** 60 FPS creates too many near-identical frames
- ✅ **Smaller file sizes:** Easier to store and process
- ✅ **The script samples frames anyway:** We extract every 10th frame, so:
  - 30 FPS → extract 3 frames/second = perfect
  - 60 FPS → extract 6 frames/second = too many similar frames

**Higher FPS only helps if:**
- Subject is moving very fast (not typical for dataset recording)
- You want slow-motion playback (not needed here)

**Conclusion:** 1080p @ 30 FPS is the sweet spot! 🎯

---

## Recording Instructions

### Setup:
1. **Use smartphone or webcam**
   - Most smartphones: Settings → Camera → Record Video → 1080p @ 30fps
   - iPhone: Settings → Camera → Record Video → 1080p HD at 30 fps
   - Android: Camera app → Settings → Video quality → FHD 1080p 30fps

2. **Portrait vs Landscape:**
   - ✅ **Record in PORTRAIT mode** (vertical) - matches selfie orientation
   - The extraction script will auto-rotate frames correctly
   - Portrait mode matches how people take selfies for recognition

3. **Position camera:**
   - Distance: 2-4 feet from subject
   - Height: Eye level or slightly above
   - Stable (use tripod or steady surface)

4. **Lighting:**
   - Face camera toward window (natural light) OR
   - Use room lights, avoid backlighting
   - Avoid harsh shadows on face

### Recording Process (10-20 seconds each):

**Video 1: Head Rotation**
- Subject starts looking straight at camera
- Slowly turn head to the left (not too far, just 45°)
- Slowly turn back to center
- Slowly turn head to the right (45°)
- Return to center
- Keep natural expression

**Video 2: Vertical Movement**
- Subject looks straight ahead
- Slowly look up (30°)
- Return to center
- Slowly look down (30°)
- Return to center

**Video 3: Distance Variation (Optional)**
- Subject stands at normal distance
- Slowly move closer to camera
- Slowly move back
- Return to normal distance

**Video 4: Natural Expressions**
- Subject talks naturally (count 1-20, say alphabet)
- Shows different natural expressions
- Occasional smiles

### What to Avoid:
- ❌ Fast movements (causes motion blur)
- ❌ Poor lighting (shadows, backlighting)
- ❌ Extreme angles (full profile, looking away)
- ❌ Recording in 4K or 60fps (unnecessary, larger files)
- ❌ Holding awkward poses

---

## File Organization

**Place videos in the dataset folder:**
```
dataset/
├── Abdullah/
│   ├── Abdullah - 1.jpeg
│   ├── Abdullah - 2.jpeg
│   ├── abdullah_video1.mp4  ← New video
│   ├── abdullah_video2.mp4  ← New video
│   └── ...
├── Abdul Muizz/
│   ├── IMG_7888.JPG
│   ├── muizz_rotation.mp4   ← New video
│   └── ...
└── Faizan/
    └── ...
```

**Video naming (recommended):**
- `personname_rotation.mp4`
- `personname_expressions.mp4`
- `personname_distance.mp4`

---

## Extract Frames from Videos

After recording and placing videos in dataset folders, run:

```bash
python scripts/extract_frames_from_videos.py \
  --dataset ./dataset \
  --interval 10 \
  --blur_threshold 100 \
  --similarity_threshold 0.95 \
  --min_frames 20 \
  --max_frames 50
```

### Parameters Explained:

- `--interval 10`: Extract every 10th frame
  - At 30 FPS: extracts 3 frames/second
  - For 15-second video: ~45 frames extracted
  
- `--blur_threshold 100`: Minimum sharpness score
  - Higher value = stricter (only very sharp frames)
  - Lower value = more permissive (accept slightly blurry)
  - Default 100 works well for most cases
  
- `--similarity_threshold 0.95`: Skip very similar frames
  - 0.95 = only keep frames that are at least 5% different
  - Prevents extracting near-duplicate frames
  
- `--min_frames 20`: Warn if fewer than 20 frames extracted
- `--max_frames 50`: Stop after extracting 50 frames per video

### Preview Mode (Optional):
```bash
python scripts/extract_frames_from_videos.py \
  --dataset ./dataset \
  --preview
```
Shows extracted frames in real-time (press any key to continue).

---

## Complete Workflow

### 1. Record Videos (1080p @ 30 FPS)
```
Record 2-4 videos per person (10-20 seconds each)
Place in dataset/PersonName/ folders
```

### 2. Extract Frames
```bash
python scripts/extract_frames_from_videos.py --dataset ./dataset
```

### 3. Review Extracted Frames
```
Check the extracted JPG files in each person's folder
Delete any bad frames manually if needed
```

### 4. Regenerate Embeddings
```bash
python scripts/generate_embeddings.py \
  --dataset ./dataset \
  --detector_dir ./scripts/detector \
  --embeddings_out ./artifacts/face_embeddings.json \
  --model_out ./artifacts/feature_extractor.h5 \
  --confidence 0.5
```

### 5. Test Recognition
```bash
python scripts/test_recognition.py --webcam \
  --embeddings ./artifacts/face_embeddings.json \
  --model ./artifacts/feature_extractor.h5 \
  --detector_dir ./scripts/detector \
  --confidence 0.5 \
  --threshold 0.7
```

---

## Troubleshooting

### "Only extracted X frames (minimum: 20)"
**Solutions:**
- Lower `--blur_threshold` (try 80 or 60)
- Lower `--interval` (try 5 or 7)
- Lower `--similarity_threshold` (try 0.90)
- Record longer videos
- Ensure better lighting when recording

### Too many similar frames extracted
**Solutions:**
- Increase `--interval` (try 15 or 20)
- Increase `--similarity_threshold` (try 0.97)
- Ask subject to move more during recording

### Frames are blurry
**Solutions:**
- Record with better lighting
- Keep camera stable
- Ask subject to move slower
- Lower `--blur_threshold` if frames are acceptable

### Video file not found/processed
**Supported formats:**
- .mp4, .avi, .mov, .mkv, .m4v, .flv, .wmv, .mpg, .mpeg, .3gp, .webm
- Make sure video is in a person's subfolder under `dataset/`

### Extracted frames are sideways/wrong orientation
**This happens when:**
- You recorded in portrait mode (vertical)
- OpenCV ignores the rotation metadata

**Solutions:**
1. **The script auto-rotates by default** - just run it normally
2. If rotation is wrong, disable with `--no-rotate` flag
3. To fix already-extracted frames:
   ```bash
   # Rotate all landscape images to portrait
   python scripts/rotate_images.py --dataset ./dataset --direction clockwise --only-landscape
   
   # Preview before rotating
   python scripts/rotate_images.py --folder ./dataset/Abdullah --direction clockwise --preview
   ```

---

## Tips for Best Results

1. ✅ **Consistent environment:** Record all people in similar lighting/background
2. ✅ **Multiple videos:** 2-4 videos per person is better than 1 long video
3. ✅ **Variety:** Include different expressions and slight angle changes
4. ✅ **Quality over quantity:** 25 diverse, sharp frames > 100 similar frames
5. ✅ **Review before regenerating:** Delete obviously bad extracted frames
6. ✅ **Test and iterate:** After regenerating embeddings, test webcam recognition

---

## Expected Results

**Per 15-second video @ 1080p 30fps:**
- Total frames in video: ~450
- Frames checked (interval=10): ~45
- Frames passing blur filter: ~30-40
- Final frames after similarity filter: **20-35 high-quality frames**

**This gives you excellent diversity without redundancy!** 🎉

