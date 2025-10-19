"""
Model Evaluation Script for Facial Recognition System

This script evaluates the facial recognition model's performance on the dataset,
calculating accuracy, precision, recall, F1-score, and generating a confusion matrix.

Usage:
    python model_evaluation.py

Requirements:
    - Pre-computed embeddings in artifacts/face_embeddings.json
    - Trained feature extractor in artifacts/feature_extractor.h5
    - OpenCV DNN detector files in server/detector/
    - Dataset images in dataset/ folder
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
from sklearn.metrics import classification_report, confusion_matrix

import cv2
import tensorflow as tf

# Force CPU-only execution
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

try:
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
except ImportError:
    raise RuntimeError("TensorFlow/Keras not available. Install requirements.")

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_ROOT / "dataset"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DETECTOR_DIR = PROJECT_ROOT / "server" / "detector"

def verify_files():
    """Verify all required files exist."""
    required_files = [
        ARTIFACTS_DIR / "face_embeddings.json",
        ARTIFACTS_DIR / "feature_extractor.h5",
        DETECTOR_DIR / "deploy.prototxt",
        DETECTOR_DIR / "res10_300x300_ssd_iter_140000.caffemodel"
    ]

    missing = [str(f) for f in required_files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required files:\n" + "\n".join(f"  - {f}" for f in missing))

def load_face_detector() -> cv2.dnn_Net:
    """Load OpenCV DNN face detector."""
    prototxt = DETECTOR_DIR / "deploy.prototxt"
    caffemodel = DETECTOR_DIR / "res10_300x300_ssd_iter_140000.caffemodel"
    net = cv2.dnn.readNetFromCaffe(str(prototxt), str(caffemodel))
    return net

def load_feature_extractor() -> tf.keras.Model:
    """Load the feature extractor model."""
    model_path = ARTIFACTS_DIR / "feature_extractor.h5"
    return tf.keras.models.load_model(str(model_path))

def load_embeddings_db() -> Dict[str, np.ndarray]:
    """Load the embeddings database."""
    embeddings_path = ARTIFACTS_DIR / "face_embeddings.json"
    with open(embeddings_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    db = {}
    for person, vectors in raw.items():
        if not vectors:
            db[person] = np.zeros((0, 1280), dtype=np.float32)
            continue
        arr = np.asarray(vectors, dtype=np.float32)
        # L2 normalize
        norms = np.linalg.norm(arr, ord=2, axis=1, keepdims=True)
        db[person] = arr / np.maximum(norms, 1e-10)
    return db

def detect_primary_face_bbox(
    image_bgr: np.ndarray,
    net: cv2.dnn_Net,
    confidence_threshold: float = 0.5,
) -> Optional[Tuple[int, int, int, int]]:
    """Detect the primary face in an image."""
    (h, w) = image_bgr.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(image_bgr, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
    net.setInput(blob)
    detections = net.forward()

    best_conf = -1.0
    best_bbox = None

    for i in range(0, detections.shape[2]):
        confidence = float(detections[0, 0, i, 2])
        if confidence < confidence_threshold:
            continue
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (x1, y1, x2, y2) = box.astype("int")
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(0, min(x2, w - 1))
        y2 = max(0, min(y2, h - 1))
        if x2 <= x1 or y2 <= y1:
            continue
        if confidence > best_conf:
            best_conf = confidence
            best_bbox = (x1, y1, x2, y2)

    return best_bbox

def preprocess_face_for_mobilenet(face_bgr: np.ndarray) -> np.ndarray:
    """Preprocess face for MobileNetV2."""
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    face_rgb = cv2.resize(face_rgb, (224, 224), interpolation=cv2.INTER_AREA)
    face_rgb = face_rgb.astype("float32")
    face_pre = preprocess_input(face_rgb)
    return np.expand_dims(face_pre, axis=0)

def embed_face(face_bgr: np.ndarray, feature_extractor: tf.keras.Model) -> np.ndarray:
    """Generate embedding for a face."""
    tensor = preprocess_face_for_mobilenet(face_bgr)
    features = feature_extractor.predict(tensor, verbose=0)
    return features[0].astype(np.float32)

def compute_best_match(
    query_embedding: np.ndarray,
    db: Dict[str, np.ndarray],
    threshold: float = 0.6,
) -> Tuple[Optional[str], float]:
    """Find best matching person using cosine similarity."""
    if not db:
        return None, 0.0

    q = query_embedding / np.maximum(np.linalg.norm(query_embedding), 1e-10)
    best_person = None
    best_sim = -1.0

    for person, vectors in db.items():
        if vectors.size == 0:
            continue
        sims = vectors @ q
        person_best = float(np.max(sims))
        if person_best > best_sim:
            best_sim = person_best
            best_person = person

    if best_person and best_sim >= threshold:
        return best_person, best_sim
    return None, best_sim

def evaluate_model(accept_threshold: float = 0.6, confidence_threshold: float = 0.5):
    """Evaluate the model on the dataset."""
    print("🔍 Loading models and data...")
    verify_files()

    detector = load_face_detector()
    feature_extractor = load_feature_extractor()
    embeddings_db = load_embeddings_db()

    print(f"📊 Loaded embeddings for {len(embeddings_db)} people")

    # Collect all test images
    true_labels = []
    predicted_labels = []
    similarities = []

    person_dirs = [p for p in DATASET_DIR.iterdir() if p.is_dir()]
    total_images = 0

    for person_dir in sorted(person_dirs):
        person_name = person_dir.name
        print(f"\n👤 Processing {person_name}...")

        person_predictions = []
        person_similarities = []

        # Get all image files
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        image_paths = [
            p for p in person_dir.rglob('*')
            if p.is_file() and p.suffix.lower() in image_extensions
        ]

        if not image_paths:
            print(f"  ⚠️  No images found for {person_name}")
            continue

        processed_count = 0
        for img_path in image_paths:
            try:
                image = cv2.imread(str(img_path))
                if image is None:
                    continue

                # Detect face
                bbox = detect_primary_face_bbox(image, detector, confidence_threshold)
                if bbox is None:
                    predicted_labels.append("Unknown")
                    similarities.append(0.0)
                    true_labels.append(person_name)
                    continue

                x1, y1, x2, y2 = bbox
                face_roi = image[y1:y2, x1:x2]
                if face_roi.size == 0:
                    predicted_labels.append("Unknown")
                    similarities.append(0.0)
                    true_labels.append(person_name)
                    continue

                # Generate embedding
                query_embedding = embed_face(face_roi, feature_extractor)

                # Find best match
                predicted_person, similarity = compute_best_match(
                    query_embedding, embeddings_db, accept_threshold
                )

                true_labels.append(person_name)
                predicted_labels.append(predicted_person if predicted_person else "Unknown")
                similarities.append(similarity)

                processed_count += 1

            except Exception as e:
                print(f"  ❌ Error processing {img_path}: {e}")
                continue

        print(f"  ✅ Processed {processed_count}/{len(image_paths)} images")

    # Calculate metrics
    print("Calculating metrics...")    # Convert to numpy arrays for easier handling
    true_labels = np.array(true_labels)
    predicted_labels = np.array(predicted_labels)
    similarities = np.array(similarities)

    # Get unique classes (excluding "Unknown" for some metrics)
    unique_classes = sorted(set(true_labels) | set(predicted_labels))
    if "Unknown" in unique_classes:
        unique_classes.remove("Unknown")

    # Overall accuracy (including Unknown predictions)
    overall_accuracy = np.mean(true_labels == predicted_labels)

    # Accuracy for known faces only (excluding cases where true label was predicted as Unknown)
    known_mask = predicted_labels != "Unknown"
    if np.any(known_mask):
        known_accuracy = np.mean(true_labels[known_mask] == predicted_labels[known_mask])
    else:
        known_accuracy = 0.0

    print(f"  • Overall accuracy: {overall_accuracy:.3f}")
    print(f"  • Known faces accuracy: {known_accuracy:.3f}")
    # Classification report for known classes
    if len(unique_classes) > 1:
        print("\n📊 Classification Report (Known Classes Only):")
        # Filter out Unknown predictions for classification metrics
        valid_mask = (predicted_labels != "Unknown") & np.isin(true_labels, unique_classes)
        if np.any(valid_mask):
            y_true_filtered = true_labels[valid_mask]
            y_pred_filtered = predicted_labels[valid_mask]

            report = classification_report(y_true_filtered, y_pred_filtered,
                                        target_names=unique_classes, zero_division=0)
            print(report)
        else:
            print("No valid predictions for classification metrics")

    # Confusion Matrix
    print("\n📊 Confusion Matrix:")    # Create confusion matrix including Unknown
    cm = confusion_matrix(true_labels, predicted_labels,
                         labels=unique_classes + ["Unknown"])

    # Plot confusion matrix
    plt.figure(figsize=(12, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=unique_classes + ["Unknown"],
                yticklabels=unique_classes + ["Unknown"])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("💾 Confusion matrix saved as 'confusion_matrix.png'")

    # Similarity distribution
    plt.figure(figsize=(10, 6))

    # Separate similarities by correct/incorrect predictions
    correct_mask = true_labels == predicted_labels
    correct_sims = similarities[correct_mask]
    incorrect_sims = similarities[~correct_mask]

    plt.hist([correct_sims, incorrect_sims], bins=20, alpha=0.7,
             label=['Correct', 'Incorrect'], color=['green', 'red'])
    plt.axvline(x=accept_threshold, color='black', linestyle='--',
                label=f'Threshold ({accept_threshold})')
    plt.xlabel('Cosine Similarity')
    plt.ylabel('Frequency')
    plt.title('Similarity Distribution: Correct vs Incorrect Predictions')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('similarity_distribution.png', dpi=300, bbox_inches='tight')
    print("💾 Similarity distribution saved as 'similarity_distribution.png'")

    # Results summary
    print("\n🎯 Evaluation Summary:")
    print(f"  • Total images processed: {len(true_labels)}")
    print(f"  • Overall accuracy: {overall_accuracy:.3f}")
    print(f"  • Known faces accuracy: {known_accuracy:.3f}")
    print(f"  • Average similarity (correct): {np.mean(correct_sims):.3f}")
    print(f"  • Average similarity (incorrect): {np.mean(incorrect_sims):.3f}")
    print(f"  • Threshold used: {accept_threshold}")

    # Unknown predictions analysis
    unknown_predictions = np.sum(predicted_labels == "Unknown")
    unknown_rate = unknown_predictions / len(predicted_labels)
    print(f"  • Unknown predictions: {unknown_predictions} ({unknown_rate:.1%})")

    return {
        'overall_accuracy': overall_accuracy,
        'known_accuracy': known_accuracy,
        'confusion_matrix': cm,
        'true_labels': true_labels,
        'predicted_labels': predicted_labels,
        'similarities': similarities
    }

def main():
    """Main evaluation function."""
    print("🚀 Starting Facial Recognition Model Evaluation")
    print("=" * 50)

    # Parameters
    ACCEPT_THRESHOLD = 0.6  # Cosine similarity threshold
    CONFIDENCE_THRESHOLD = 0.5  # Face detection confidence

    try:
        results = evaluate_model(
            accept_threshold=ACCEPT_THRESHOLD,
            confidence_threshold=CONFIDENCE_THRESHOLD
        )

        print("\n✅ Evaluation completed successfully!")
        print("📁 Generated files:")
        print("  • confusion_matrix.png")
        print("  • similarity_distribution.png")

    except Exception as e:
        print(f"❌ Evaluation failed: {e}")
        raise

if __name__ == "__main__":
    main()
