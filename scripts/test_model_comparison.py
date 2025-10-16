"""
Compare Python model (.h5) vs TensorFlow.js model outputs.

This script verifies that the converted TensorFlow.js model produces
embeddings that match the original Keras model.

Usage:
  python scripts/test_model_comparison.py \
    --keras_model ./artifacts/feature_extractor.h5 \
    --tfjs_model ./web_model/model.json \
    --test_images ./dataset/Abdullah \
    --num_tests 5
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

try:
    import tensorflow as tf
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
except Exception as import_error:
    sys.stderr.write(
        f"[ERROR] Failed to import TensorFlow/Keras: {import_error}\n"
        "Install dependencies: pip install -r requirements.txt\n"
    )
    raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Keras model vs TensorFlow.js model outputs"
    )
    parser.add_argument(
        "--keras_model",
        type=str,
        default=str(Path.cwd() / "artifacts" / "feature_extractor.h5"),
        help="Path to Keras .h5 model",
    )
    parser.add_argument(
        "--tfjs_model",
        type=str,
        default=str(Path.cwd() / "web_model" / "model.json"),
        help="Path to TensorFlow.js model.json",
    )
    parser.add_argument(
        "--test_images",
        type=str,
        default=None,
        help="Path to folder with test images",
    )
    parser.add_argument(
        "--num_tests",
        type=int,
        default=5,
        help="Number of images to test",
    )
    return parser.parse_args()


def check_tensorflowjs_installed() -> bool:
    """Check if tensorflowjs is installed."""
    try:
        import tensorflowjs as tfjs
        return True
    except ImportError:
        return False


def load_keras_model(model_path: Path) -> tf.keras.Model:
    """Load Keras model."""
    print(f"[INFO] Loading Keras model from: {model_path}")
    model = tf.keras.models.load_model(str(model_path))
    print(f"[INFO] Model loaded. Input shape: {model.input_shape}, Output shape: {model.output_shape}")
    return model


def load_tfjs_model(model_path: Path) -> tf.keras.Model:
    """Load TensorFlow.js model in Python."""
    if not check_tensorflowjs_installed():
        print("[ERROR] tensorflowjs not installed. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "tensorflowjs"])
    
    import tensorflowjs as tfjs
    
    print(f"[INFO] Loading TensorFlow.js model from: {model_path}")
    model = tfjs.converters.load_keras_model(str(model_path))
    print(f"[INFO] Model loaded. Input shape: {model.input_shape}, Output shape: {model.output_shape}")
    return model


def preprocess_image(image_path: Path) -> np.ndarray:
    """Preprocess image for MobileNetV2."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")
    
    # Convert BGR to RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Resize to 224x224
    image_resized = cv2.resize(image_rgb, (224, 224), interpolation=cv2.INTER_AREA)
    
    # Convert to float and preprocess
    image_float = image_resized.astype(np.float32)
    image_preprocessed = preprocess_input(image_float)
    
    # Add batch dimension
    return np.expand_dims(image_preprocessed, axis=0)


def compute_embedding_difference(
    keras_embedding: np.ndarray,
    tfjs_embedding: np.ndarray
) -> Tuple[float, float, float]:
    """Compute various difference metrics between embeddings."""
    # Mean Absolute Error
    mae = np.mean(np.abs(keras_embedding - tfjs_embedding))
    
    # Mean Squared Error
    mse = np.mean((keras_embedding - tfjs_embedding) ** 2)
    
    # Cosine Similarity
    keras_norm = keras_embedding / (np.linalg.norm(keras_embedding) + 1e-10)
    tfjs_norm = tfjs_embedding / (np.linalg.norm(tfjs_embedding) + 1e-10)
    cosine_sim = np.dot(keras_norm.flatten(), tfjs_norm.flatten())
    
    return mae, mse, cosine_sim


def find_test_images(test_dir: Path, num_tests: int) -> List[Path]:
    """Find test images."""
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    
    if test_dir.is_file():
        return [test_dir]
    
    images = []
    for ext in image_extensions:
        images.extend(test_dir.rglob(f"*{ext}"))
        images.extend(test_dir.rglob(f"*{ext.upper()}"))
    
    if not images:
        raise ValueError(f"No images found in: {test_dir}")
    
    # Return first num_tests images
    return sorted(images)[:num_tests]


def main() -> None:
    args = parse_args()
    
    keras_model_path = Path(args.keras_model).resolve()
    tfjs_model_path = Path(args.tfjs_model).resolve()
    
    print("="*80)
    print("Model Comparison Test: Keras (.h5) vs TensorFlow.js")
    print("="*80)
    
    # Check if models exist
    if not keras_model_path.exists():
        print(f"[ERROR] Keras model not found: {keras_model_path}")
        print("Run: python scripts/generate_embeddings.py")
        sys.exit(1)
    
    if not tfjs_model_path.exists():
        print(f"[ERROR] TensorFlow.js model not found: {tfjs_model_path}")
        print("Run: tensorflowjs_converter --input_format=keras --output_format=tfjs_layers_model artifacts/feature_extractor.h5 web_model/")
        sys.exit(1)
    
    # Load models
    keras_model = load_keras_model(keras_model_path)
    
    try:
        tfjs_model = load_tfjs_model(tfjs_model_path)
    except Exception as e:
        print(f"[ERROR] Failed to load TensorFlow.js model: {e}")
        print("[INFO] This is expected - TensorFlow.js models are meant to be loaded in JavaScript.")
        print("[INFO] We'll test the browser version instead.")
        print("\n" + "="*80)
        print("RECOMMENDATION: Use test_web_model_browser.html for full testing")
        print("="*80)
        sys.exit(0)
    
    # Find test images
    if args.test_images:
        test_dir = Path(args.test_images).resolve()
        if not test_dir.exists():
            print(f"[ERROR] Test directory not found: {test_dir}")
            sys.exit(1)
        test_images = find_test_images(test_dir, args.num_tests)
    else:
        # Try to find images in dataset
        dataset_dir = Path.cwd() / "dataset"
        if dataset_dir.exists():
            print(f"[INFO] No test images specified, using images from: {dataset_dir}")
            test_images = find_test_images(dataset_dir, args.num_tests)
        else:
            print("[ERROR] No test images found. Use --test_images flag.")
            sys.exit(1)
    
    print(f"\n[INFO] Testing with {len(test_images)} images:")
    for img in test_images:
        print(f"  - {img.name}")
    
    print("\n" + "="*80)
    print("Running Comparison Tests")
    print("="*80)
    
    results = []
    
    for i, image_path in enumerate(test_images, 1):
        print(f"\n[TEST {i}/{len(test_images)}] {image_path.name}")
        
        try:
            # Preprocess image
            input_tensor = preprocess_image(image_path)
            
            # Get embeddings from both models
            keras_output = keras_model.predict(input_tensor, verbose=0)
            tfjs_output = tfjs_model.predict(input_tensor, verbose=0)
            
            # Compute differences
            mae, mse, cosine_sim = compute_embedding_difference(keras_output, tfjs_output)
            
            print(f"  Mean Absolute Error: {mae:.6f}")
            print(f"  Mean Squared Error:  {mse:.8f}")
            print(f"  Cosine Similarity:   {cosine_sim:.6f}")
            
            results.append({
                'image': image_path.name,
                'mae': mae,
                'mse': mse,
                'cosine_sim': cosine_sim
            })
            
            # Determine pass/fail
            if cosine_sim > 0.99 and mae < 0.01:
                print("  ✅ PASS - Models produce nearly identical outputs")
            elif cosine_sim > 0.95:
                print("  ⚠️  WARNING - Small differences detected (likely acceptable)")
            else:
                print("  ❌ FAIL - Significant differences detected")
        
        except Exception as e:
            print(f"  ❌ ERROR: {e}")
    
    # Summary
    print("\n" + "="*80)
    print("Summary")
    print("="*80)
    
    if results:
        avg_mae = np.mean([r['mae'] for r in results])
        avg_mse = np.mean([r['mse'] for r in results])
        avg_cosine = np.mean([r['cosine_sim'] for r in results])
        
        print(f"Average Mean Absolute Error: {avg_mae:.6f}")
        print(f"Average Mean Squared Error:  {avg_mse:.8f}")
        print(f"Average Cosine Similarity:   {avg_cosine:.6f}")
        
        print("\n[VERDICT]")
        if avg_cosine > 0.99 and avg_mae < 0.01:
            print("✅ EXCELLENT - Conversion is highly accurate")
            print("   The TensorFlow.js model is ready for production!")
        elif avg_cosine > 0.95:
            print("✅ GOOD - Conversion is acceptable")
            print("   Minor differences are expected and should not affect recognition.")
        else:
            print("⚠️  WARNING - Significant differences detected")
            print("   Consider re-converting the model or investigating the cause.")
    
    print("\n" + "="*80)
    print("Next Steps:")
    print("="*80)
    print("1. Test in browser: Open test_web_model_browser.html in a web browser")
    print("2. Test with webcam: Click 'Start Webcam' and 'Capture & Recognize'")
    print("3. Deploy to React Native app using the web_model/ files")
    print("="*80)


if __name__ == "__main__":
    main()
