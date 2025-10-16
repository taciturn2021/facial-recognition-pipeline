Facial Recognition Embedding Generator for Attendance System

### Project structure (updated)

- `dataset/`: your images organized by person
  - `dataset/person_name_1/*.jpg|png|jpeg`
  - `dataset/person_name_2/*.jpg|png|jpeg`
- `scripts/`
  - `generate_embeddings.py`: embedding pipeline (OpenCV DNN + MobileNetV2)
  - `test_recognition.py`: test single image or webcam recognition
  - `detector/`
    - `deploy.prototxt`
    - `res10_300x300_ssd_iter_140000.caffemodel`
- `artifacts/`: outputs saved here
  - `face_embeddings.json`
  - `feature_extractor.h5`
- `web_model/`: TensorFlow.js converted model output (`model.json` + shards)
- `tests/`: web model testing files (Node.js & browser tests)
- `docs/`: all documentation and guides
- `requirements.txt`: libraries to install

### Where to place files

- Put your dataset images under `dataset/` with one subfolder per person:
  - `dataset/Alice/image01.jpg`, `dataset/Alice/image02.png`, ...
  - `dataset/Bob/img1.jpg`, `dataset/Bob/img2.jpg`, ...
- Download the OpenCV DNN face detector files and place them in `scripts/detector/`:
  - `scripts/detector/deploy.prototxt`
  - `scripts/detector/res10_300x300_ssd_iter_140000.caffemodel`

### Setup

```bash
python -m venv .venv
.\.venv\Scripts\activate  # Windows
pip install --upgrade pip
pip install -r requirements.txt
```

### Extract frames from videos (Optional but Recommended)

If you have videos instead of individual images, extract high-quality frames first:

```bash
python scripts/extract_frames_from_videos.py \
  --dataset ./dataset \
  --interval 10 \
  --blur_threshold 100 \
  --similarity_threshold 0.95 \
  --max_frames 50
```

This will:
- Find all videos in dataset person folders
- Extract frames at regular intervals (every 10th frame)
- Filter out blurry frames
- Remove duplicate/similar frames
- Save 20-50 high-quality frames per video

**Recording tips:** Use 1080p @ 30 FPS, 10-20 second videos. See `VIDEO_RECORDING_GUIDE.md` for detailed instructions.

### Generate embeddings and save feature extractor

```bash
python scripts/generate_embeddings.py \
  --dataset ./dataset \
  --detector_dir ./scripts/detector \
  --embeddings_out ./artifacts/face_embeddings.json \
  --model_out ./artifacts/feature_extractor.h5 \
  --confidence 0.5
```

Outputs will be in `artifacts/`:
- `face_embeddings.json`: `{ person_name: [[1280 floats], ...], ... }`
- `feature_extractor.h5`: Keras MobileNetV2 feature extractor

### Convert the Keras model to TensorFlow.js format

```bash
tensorflowjs_converter --input_format=keras --output_format=tfjs_layers_model artifacts/feature_extractor.h5 web_model/
```

This produces `web_model/model.json` and weight shards, ready to load in TensorFlow.js.

### Test the model (single image or webcam)

After generating embeddings and saving the model, you can test recognition locally.

Single image test:

```bash
python scripts/test_recognition.py --image "./dataset/Abdullah/Abdullah - 1.jpeg" \
  --embeddings ./artifacts/face_embeddings.json \
  --model ./artifacts/feature_extractor.h5 \
  --detector_dir ./scripts/detector --confidence 0.5 --threshold 0.6
```

Webcam demo (press `q` to quit):

```bash
python scripts/test_recognition.py --webcam \
  --embeddings ./artifacts/face_embeddings.json \
  --model ./artifacts/feature_extractor.h5 \
  --detector_dir ./scripts/detector --confidence 0.5 --threshold 0.6
```

Notes:
- `--threshold` is cosine similarity on normalized embeddings; start around 0.6–0.75.
- If faces are missed, try lowering `--confidence` (e.g., 0.4) or providing clearer images.
