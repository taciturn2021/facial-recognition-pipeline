## Flask Facial Recognition Server

This is a simple Flask server that exposes a face recognition API using the same detection and embedding pipeline as the Python scripts in this repository (OpenCV DNN face detector + MobileNetV2 feature extractor).

### Project structure

```
server/
├── app.py                   # Flask app with /healthz and /recognize endpoints
├── recognition.py           # Detection, preprocessing, and matching utilities
├── requirements.txt         # Minimal dependencies for the server
├── model/                   # Place model files here (not in Git)
│   ├── feature_extractor.h5
│   └── face_embeddings.json
└── detector/                # Place OpenCV DNN face detector files here (no external fallback)
    ├── deploy.prototxt
    └── res10_300x300_ssd_iter_140000.caffemodel
```

### Prerequisites

1) Python 3.9–3.11 recommended.
2) Model and embeddings generated from the main project scripts:
- Copy from project root:
  - `artifacts/feature_extractor.h5` → `server/model/feature_extractor.h5`
  - `artifacts/face_embeddings.json` → `server/model/face_embeddings.json`

3) OpenCV DNN face detector files:
- Copy from project root:
  - `scripts/detector/deploy.prototxt` → `server/detector/deploy.prototxt`
  - `scripts/detector/res10_300x300_ssd_iter_140000.caffemodel` → `server/detector/res10_300x300_ssd_iter_140000.caffemodel`

Note: The server is self-contained. It only reads models and detector files from within `server/`.

### Setup

```bash
cd server
python -m venv .venv
.\.venv\Scripts\activate   # Windows
pip install --upgrade pip
pip install -r requirements.txt   # uses tensorflow-cpu for CPU-only servers
```

### Run the server

```bash
python app.py
# Server starts on http://0.0.0.0:8000
```

### API

- `GET /healthz`
  - Returns server status and model/embeddings load state.

- `POST /recognize` (multipart/form-data)
  - Field: `image` (binary file upload)
  - Optional query/body params:
    - `confidence` (float, default 0.5) – face detector threshold
    - `threshold` (float, default 0.6) – cosine similarity accept threshold
  - Response JSON:
    ```json
    {
      "status": "ok",
      "result": {
        "name": "Abdullah",
        "confidence": 0.87,
        "bbox": [x1, y1, x2, y2]
      }
    }
    ```
  - If no face or no match above threshold:
    ```json
    { "status": "no_match", "result": { "name": "Unknown", "confidence": 0.54 } }
    ```

### Notes

- Threshold tuning:
  - Start at `threshold=0.6` (balanced). Raise to `0.7` for stricter matches.
- Performance:
  - For CPU-only inference, use `tensorflow-cpu` instead of `tensorflow` if desired.
- Multiple faces:
  - The current implementation recognizes the highest-confidence detected face.

### Example usage (curl)

```bash
curl -X POST "http://localhost:8000/recognize?threshold=0.6" \
  -F image=@"../dataset/Abdullah/Abdullah - 1.jpeg"
```


