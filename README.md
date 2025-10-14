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
- `requirements.txt`: libraries to install
- `configs/`, `src/`, `tests/`: existing project folders (unchanged)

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
