# Image Orientation Fix for Portrait Videos

## The Problem You Discovered ✅

You recorded videos **vertically (portrait mode)** on your phone, but the extracted frames came out **horizontal (landscape)**. This creates a mismatch:

- ❌ **Video frames:** Horizontal (sideways)
- ✅ **Existing photos:** Vertical (correct)
- ✅ **Selfie predictions:** Vertical (correct)
- **Result:** Model trains on mixed orientations → confusion!

## Why This Happens

When you record vertically on a phone:
1. The camera stores video frames **horizontally**
2. It adds **rotation metadata** saying "display this rotated 90°"
3. Video players read this metadata and show it correctly
4. **BUT** OpenCV's `cv2.VideoCapture()` **ignores this metadata**
5. Extracted frames appear sideways!

---

## The Fix ✅

I've updated the frame extraction script to **automatically rotate portrait videos**!

### How It Works:

```python
# The script now checks each frame
if frame_width > frame_height:
    # Landscape frame, probably from portrait video
    frame = rotate_90_degrees_clockwise(frame)
```

**Now when you extract frames, they'll be in the correct portrait orientation!**

---

## How to Use

### For New Videos (Recommended):

Just run the extraction script normally - **auto-rotation is enabled by default**:

```bash
python scripts/extract_frames_from_videos.py --dataset ./dataset
```

The script will:
- ✅ Detect landscape frames from portrait videos
- ✅ Automatically rotate them to portrait
- ✅ Save in correct orientation
- ✅ Match your existing photos and selfie orientation

### Output:
```
[INFO] Auto-rotate portrait videos: ON  ← You'll see this
[INFO] Extracted 32 high-quality frames
```

---

## For Already-Extracted Frames

If you already extracted frames and they're sideways, use the rotation utility:

### Preview First (Recommended):
```bash
python scripts/rotate_images.py \
  --dataset ./dataset \
  --direction clockwise \
  --only-landscape \
  --preview
```
- Shows before/after comparison
- Press any key to continue, 'q' to quit
- Doesn't save changes

### Rotate All Landscape Images:
```bash
python scripts/rotate_images.py \
  --dataset ./dataset \
  --direction clockwise \
  --only-landscape
```
- Rotates only landscape images (width > height)
- Leaves portrait images untouched
- Processes entire dataset at once

### Rotate Single Folder:
```bash
python scripts/rotate_images.py \
  --folder ./dataset/Abdullah \
  --direction clockwise \
  --only-landscape
```

---

## Recording Recommendations

### ✅ Do This:

**Record in PORTRAIT mode (vertical)** just like taking a selfie:
- Matches your use case (people will take selfies)
- Script auto-rotates frames correctly
- Consistent with existing photos

### Settings:
- **Resolution:** 1080p
- **FPS:** 30
- **Orientation:** Portrait (vertical) ✅
- **Duration:** 10-20 seconds

---

## Rotation Direction Guide

If auto-rotation is going the wrong way:

### Clockwise (90° right) - Most Common ✅
```bash
--direction clockwise
```
Use this for most portrait videos

### Counter-clockwise (90° left)
```bash
--direction counterclockwise
```
Use if clockwise is upside-down

### 180° (upside-down)
```bash
--direction 180
```
Use if video was recorded upside-down

---

## Complete Workflow

### 1. Record Videos (Portrait Mode)
```
Hold phone vertically
Record 10-20 seconds
Place .mov or .mp4 file in dataset/PersonName/
```

### 2. Extract Frames (Auto-rotation ON)
```bash
python scripts/extract_frames_from_videos.py --dataset ./dataset
```

### 3. Verify Orientation
```
Check extracted JPG files
They should be vertical (taller than wide)
Should match your existing photos
```

### 4. Regenerate Embeddings
```bash
python scripts/generate_embeddings.py \
  --dataset ./dataset \
  --detector_dir ./scripts/detector \
  --embeddings_out ./artifacts/face_embeddings.json \
  --model_out ./artifacts/feature_extractor.h5
```

### 5. Test Recognition
```bash
python scripts/test_recognition.py --webcam \
  --embeddings ./artifacts/face_embeddings.json \
  --model ./artifacts/feature_extractor.h5 \
  --detector_dir ./scripts/detector \
  --threshold 0.7
```

---

## Advanced Options

### Disable Auto-Rotation (if needed)
```bash
python scripts/extract_frames_from_videos.py \
  --dataset ./dataset \
  --no-rotate
```
Use this if:
- You recorded in landscape mode (horizontal)
- Auto-rotation is going the wrong direction
- You'll manually fix orientation later

---

## Why This Matters for Your Recognition Accuracy

### Before Fix:
```
Training Data:
├── 52 vertical photos (Abdullah)
├── 30 horizontal video frames (Abdullah) ← Mismatch!
├── 22 vertical photos (Abdul Muizz)
└── 25 horizontal video frames (Abdul Muizz) ← Mismatch!

Testing:
└── Vertical selfie → doesn't match training orientation → confusion!
```

### After Fix:
```
Training Data:
├── 52 vertical photos (Abdullah)
├── 30 vertical video frames (Abdullah) ← Fixed!
├── 22 vertical photos (Abdul Muizz)
└── 25 vertical video frames (Abdul Muizz) ← Fixed!

Testing:
└── Vertical selfie → matches training orientation → accurate! ✅
```

---

## Summary

✅ **Problem identified:** Portrait videos extracted as landscape  
✅ **Script updated:** Auto-rotation enabled by default  
✅ **Utility created:** Fix already-extracted frames  
✅ **Documentation updated:** Clear instructions  

**Just record in portrait mode and run the extraction script - it handles the rest!** 🎉

---

## Need Help?

**Check orientation:**
```bash
# Preview extracted frames
python scripts/extract_frames_from_videos.py --dataset ./dataset --preview
```

**Fix wrong orientation:**
```bash
# Preview rotation first
python scripts/rotate_images.py --folder ./dataset/Abdullah --direction clockwise --preview

# Then apply if correct
python scripts/rotate_images.py --folder ./dataset/Abdullah --direction clockwise --only-landscape
```

**Questions?**
- Portrait video → landscape frames → Use clockwise rotation
- All images sideways → Use `--only-landscape` flag
- Mixed orientations → Script only rotates landscape (wider than tall)

