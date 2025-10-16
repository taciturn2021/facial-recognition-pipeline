# Tests

This folder contains all testing files for the TensorFlow.js web model.

## Files

### Node.js Tests
- **test_web_model_node.js** - Basic Node.js test for model loading and validation
- **package.json** - Node.js dependencies and scripts

### Browser Tests
- **test_web_model_browser.html** - Full browser-based test with webcam support ⭐ MAIN TEST

## Quick Start

### 1. Install Dependencies
```bash
cd tests
npm install
```

### 2. Run Node.js Test
```bash
npm test
```

### 3. Run Browser Test
```bash
# From project root
python -m http.server 8000

# Then open in browser:
# http://localhost:8000/tests/test_web_model_browser.html
```

## What Gets Tested

### Node.js Test
- ✅ Model loading
- ✅ Output shape validation (1280 dimensions)
- ✅ Embeddings database accessibility
- ✅ Batch inference

### Browser Test
- ✅ Model loading in browser
- ✅ TensorFlow.js inference
- ✅ Webcam capture
- ✅ Face recognition pipeline
- ✅ Embedding generation
- ✅ Cosine similarity matching
- ✅ Real-time recognition

## Documentation

For detailed testing instructions, see:
- [Web Model Testing Guide](../docs/WEB_MODEL_TESTING_GUIDE.md)
- [Testing Summary](../docs/TESTING_SUMMARY.md)

## Usage in Development

```bash
# Run basic test
npm test

# Start development server
npm run serve
```

## Integration with React Native

Once testing succeeds here, copy these patterns to your React Native app:
- Model loading from `test_web_model_browser.html`
- Preprocessing logic
- Embedding generation
- Cosine similarity matching
