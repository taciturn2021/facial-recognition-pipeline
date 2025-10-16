# Testing Your TensorFlow.js Web Model

This guide explains how to test your converted TensorFlow.js model to ensure it works correctly before deploying to your React Native mobile app.

## What You're Testing

Your `web_model/` folder contains:
- `model.json` - Model architecture and metadata
- `group1-shard1of3.bin` - Model weights (part 1)
- `group1-shard2of3.bin` - Model weights (part 2)
- `group1-shard3of3.bin` - Model weights (part 3)

These files are the browser-compatible version of your `feature_extractor.h5` Keras model.

---

## Test 1: Basic Model Loading (Node.js)

Tests if the model loads correctly and produces outputs with the right shape.

### Prerequisites
```bash
npm install @tensorflow/tfjs-node
```

### Run Test
```bash
node test_web_model_node.js
```

### Expected Output
```
[SUCCESS] ✅ Model loaded successfully!
[INFO] Output shape is correct! (1280-dimensional embedding)
[SUCCESS] ✅ Found embeddings for 2 people: Abdul Muizz, Abdullah
[SUCCESS] ✅ All tests passed!
```

### What This Tests
- ✅ Model file exists and is valid
- ✅ Model loads without errors
- ✅ Output shape is [1, 1280] (correct embedding size)
- ✅ Embeddings database is accessible
- ✅ Batch inference works

---

## Test 2: Full Browser Test with Webcam (RECOMMENDED)

This is the **most important test** - it simulates exactly how your React Native app will use the model.

### Setup

1. **Start a local web server** (required for loading model files):
   
   **Option A - Python (recommended):**
   ```bash
   python -m http.server 8000
   ```
   
   **Option B - Node.js:**
   ```bash
   npx http-server -p 8000
   ```
   
   **Option C - VS Code Live Server:**
   - Install "Live Server" extension
   - Right-click `test_web_model_browser.html`
   - Select "Open with Live Server"

2. **Open in browser:**
   ```
   http://localhost:8000/test_web_model_browser.html
   ```

3. **Allow camera access** when prompted

### Usage

1. Click **"Start Webcam"** - Your webcam should activate
2. Position your face in front of the camera
3. Click **"Capture & Recognize"** - The model will:
   - Capture the current frame
   - Generate a 1280-dimensional embedding
   - Compare it to your stored embeddings
   - Display the recognition result

### Expected Results

**For a person in the database:**
```
✅ Recognized: Abdullah (87.3%)
```

**For an unknown person:**
```
⚠️ Unknown Person (45.2%)
```

### What This Tests
- ✅ Model loads in browser environment
- ✅ TensorFlow.js inference works
- ✅ Image preprocessing is correct
- ✅ Embeddings are generated correctly
- ✅ Cosine similarity comparison works
- ✅ Real-time webcam capture works
- ✅ Full end-to-end recognition pipeline

---

## Test 3: Model Accuracy Comparison (Optional)

Compares Python model outputs vs TensorFlow.js model outputs to verify conversion accuracy.

### Run Test
```bash
python scripts/test_model_comparison.py \
  --keras_model ./artifacts/feature_extractor.h5 \
  --test_images ./dataset/Abdullah \
  --num_tests 5
```

### Expected Output
```
Average Cosine Similarity: 0.999999
✅ EXCELLENT - Conversion is highly accurate
```

### What This Tests
- ✅ Conversion didn't lose accuracy
- ✅ Embeddings match between Python and JavaScript versions
- ✅ Model weights transferred correctly

**Note:** This test may not work due to TensorFlow.js Python loader limitations. Use Test 2 (browser) for reliable verification.

---

## Troubleshooting

### Issue: "Model not found" in browser

**Solution:**
1. Make sure you're running a web server (not opening the HTML file directly)
2. Check that `web_model/model.json` exists
3. Check browser console (F12) for detailed errors

### Issue: "Embeddings not found"

**Solution:**
1. Ensure `artifacts/face_embeddings.json` exists
2. Generate embeddings if missing:
   ```bash
   python scripts/generate_embeddings.py \
     --dataset ./dataset \
     --detector_dir ./scripts/detector \
     --embeddings_out ./artifacts/face_embeddings.json \
     --model_out ./artifacts/feature_extractor.h5
   ```

### Issue: Webcam not working

**Solutions:**
- Allow camera permissions in your browser
- Try a different browser (Chrome recommended)
- Check if another app is using the webcam
- Use HTTPS or localhost (required for camera access)

### Issue: Low recognition accuracy

**Possible causes:**
1. **Threshold too high** - Lower it in the code (default: 0.6)
2. **Poor lighting** - Test in well-lit conditions
3. **Different angle/distance** - Match training data conditions
4. **Not enough training data** - Add more diverse images

### Issue: CORS errors

**Solution:**
You must use a web server. Don't open HTML files directly with `file://`.

Use:
```bash
python -m http.server 8000
# Then open http://localhost:8000/test_web_model_browser.html
```

---

## Understanding the Results

### Similarity Scores

- **> 0.7 (70%)** - Very confident match ✅
- **0.6 - 0.7** - Good match (default threshold) ✅
- **0.5 - 0.6** - Weak match ⚠️
- **< 0.5** - Not a match ❌

### Adjusting Threshold

In `test_web_model_browser.html`, find this line:
```javascript
const match = findBestMatch(embedding, 0.6); // <- Change this
```

- **Increase** (e.g., 0.7) for stricter matching (fewer false positives)
- **Decrease** (e.g., 0.5) for looser matching (fewer false negatives)

---

## Integration with React Native

Once testing is complete, use these files in your React Native app:

```javascript
import * as tf from '@tensorflow/tfjs';
import '@tensorflow/tfjs-react-native';

// Load model
const model = await tf.loadLayersModel(
  bundleResourceIO(modelJson, modelWeights)
);

// Load embeddings
const embeddings = require('./face_embeddings.json');

// Generate embedding from image
const embedding = model.predict(preprocessedImage);

// Find best match
const match = findBestMatch(embedding, embeddings);
```

---

## Performance Benchmarks

### Expected Performance

**Browser (Desktop):**
- Model loading: ~1-2 seconds
- Inference per frame: 50-100ms
- Total recognition time: < 200ms

**React Native (Mobile):**
- Model loading: ~2-3 seconds
- Inference per frame: 100-200ms
- Total recognition time: < 500ms

**Model Size:**
- Total: ~14 MB (model.json + 3 shards)
- Memory usage: ~50 MB during inference

---

## Validation Checklist

Before deploying to your React Native app, ensure:

- [ ] ✅ Test 1 (Node.js) passes
- [ ] ✅ Test 2 (Browser) successfully recognizes people in your database
- [ ] ✅ Test 2 correctly rejects unknown people
- [ ] ✅ Recognition accuracy is acceptable (> 70% similarity for correct matches)
- [ ] ✅ Model loads in < 5 seconds
- [ ] ✅ Inference completes in < 500ms
- [ ] ✅ No console errors in browser
- [ ] ✅ Works with different lighting conditions
- [ ] ✅ Works with different face angles (±30°)

---

## Next Steps

Once all tests pass:

1. **Copy these files to your React Native project:**
   ```
   web_model/model.json
   web_model/group1-shard1of3.bin
   web_model/group1-shard2of3.bin
   web_model/group1-shard3of3.bin
   artifacts/face_embeddings.json
   ```

2. **Install TensorFlow.js for React Native:**
   ```bash
   npm install @tensorflow/tfjs @tensorflow/tfjs-react-native
   ```

3. **Implement the recognition logic** using the patterns from `test_web_model_browser.html`

4. **Test on actual devices** (both iOS and Android)

---

## Additional Resources

- [TensorFlow.js Documentation](https://www.tensorflow.org/js/guide)
- [TensorFlow.js React Native](https://github.com/tensorflow/tfjs/tree/master/tfjs-react-native)
- [MobileNetV2 Paper](https://arxiv.org/abs/1801.04381)

---

## Support

If you encounter issues:

1. Check browser console (F12) for errors
2. Verify all file paths are correct
3. Ensure web server is running
4. Test with a simpler model first
5. Check TensorFlow.js version compatibility

**Common fixes:**
- Clear browser cache
- Try incognito/private mode
- Use Chrome (best TensorFlow.js support)
- Update to latest TensorFlow.js version

---

## File Structure

```
DeepLearning-Model-For-Facial-Recognition/
├── web_model/                       # TensorFlow.js model (ready for deployment)
│   ├── model.json
│   ├── group1-shard1of3.bin
│   ├── group1-shard2of3.bin
│   └── group1-shard3of3.bin
├── artifacts/
│   ├── face_embeddings.json        # Pre-computed embeddings
│   └── feature_extractor.h5        # Original Keras model
├── test_web_model_node.js          # Test 1: Node.js basic test
├── test_web_model_browser.html     # Test 2: Full browser test ⭐
└── scripts/
    └── test_model_comparison.py    # Test 3: Accuracy comparison
```

---

## Summary

**Quick Start Testing:**

```bash
# 1. Start web server
python -m http.server 8000

# 2. Open browser
# Navigate to: http://localhost:8000/test_web_model_browser.html

# 3. Test recognition
# Click "Start Webcam" → "Capture & Recognize"
```

**Success Criteria:**
- ✅ Model loads without errors
- ✅ Recognizes people in database with > 60% similarity
- ✅ Rejects unknown people
- ✅ Response time < 500ms

**You're ready to deploy when all tests pass!** 🚀
