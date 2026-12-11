# Recognition Application

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-blue" alt="Python 3.11">
  <img src="https://img.shields.io/badge/FastAPI-0.99.1-009688" alt="FastAPI">
  <img src="https://img.shields.io/badge/PyTorch-2.3.1-orange" alt="PyTorch">
  <img src="https://img.shields.io/badge/OpenCV-4.10.0-green" alt="OpenCV">
  <img src="https://img.shields.io/badge/Docker-Ready-2496ED" alt="Docker">
</p>

Recognition Application is an end-to-end computer vision web application for comparing faces, identifying a known person, and recognizing facial expressions. It combines traditional face detection, deep Siamese embeddings, scikit-learn classification, and configurable PyTorch expression networks in a FastAPI interface.

## What the Application Demonstrates

| Capability | Technique | Output |
|---|---|---|
| Face similarity | Siamese convolutional neural network and Euclidean distance | A numerical dissimilarity score |
| Face recognition | Siamese embedding followed by a trained classifier | A person label |
| Expression recognition | Custom CNN or compatible transfer-learning backbone | One of seven emotion classes |
| Image upload | FastAPI multipart uploads and browser-viewable JPEG conversion | Processed image preview and prediction |
| Web deployment | Docker, CPU-only PyTorch, and Hugging Face model downloads | Portable Render/AWS-compatible service |

## Features

- Upload and process JPG, PNG, and other Pillow-readable image formats.
- Detect the largest face in an image with Haar cascade classifiers.
- Automatically fall back to the full grayscale image when face detection finds no face.
- Cache trained models after first use to avoid repeated disk loading.
- Run all inference on CPU for predictable low-cost hosting.
- Quantize the Siamese network's linear layers for reduced memory usage.
- Support multiple expression-model formats trained with different architectures.
- Preview uploaded images directly in the browser.
- Convert uploaded files to JPEG so the web interface can display them reliably.
- Serve a Swagger/OpenAPI schema from `/api/v1/openapi.json`.

## Emotion Classes

The expression recognizer uses these labels:

```text
ANGER
DISGUST
FEAR
HAPPINESS
NEUTRAL
SADNESS
SURPRISE
```

## Application Workflow

```text
Browser / multipart image upload
              |
              v
FastAPI upload endpoint
              |
              v
Pillow validation + RGB/JPEG conversion
              |
              v
OpenCV + Haar cascade face detection
              |
              v
Largest detected face (or full image fallback)
              |
              v
      Select processing path
       /        |        \
      /         |         \
Face similarity  Face ID  Expression
      |          |          |
Siamese embeddings  Siamese embedding
      |          |          |
Euclidean score  sklearn classifier  PyTorch expression model
      |          |          |
      +----------+----------+
                 |
                 v
         Jinja2 result page
```

## Routes

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/` | Home page and task selection |
| `GET` | `/similarity/` | Face similarity upload form |
| `POST` | `/predict_similarity/` | Compare two faces |
| `GET` | `/face_recognition/` | Face recognition upload form |
| `POST` | `/predict_face_recognition/` | Classify a known face |
| `GET` | `/expr_recognition/` | Expression recognition upload form |
| `POST` | `/predict_expr_recognition/` | Recognize an expression |
| `GET` | `/docs` | Interactive API documentation |
| `GET` | `/api/v1/openapi.json` | OpenAPI schema |

## Model Pipeline

### 1. Face Detection

The face detection module uses OpenCV Haar cascade classifiers:

- `haarcascade_frontalface_default.xml` locates candidate faces.
- `haarcascade_eye.xml` is loaded as part of the detection workflow.
- The detector selects the candidate with the largest pixel area.
- If no candidate is found, inference continues on the full grayscale image instead of failing.

### 2. Face Similarity

The Siamese network learns a compact embedding for a face. It is applied to two images, and the result is compared using pairwise Euclidean distance:

```text
embedding_1 = Siamese(face_1)
embedding_2 = Siamese(face_2)
dissimilarity = ||embedding_1 - embedding_2||
```

A smaller value indicates greater similarity. The application preserves this relationship because contrastive training also uses distance behavior for separation.

The saved network architecture consists of:

- Three convolution/BatchNorm/ReLU blocks.
- Reflection padding before convolution.
- Max pooling that reduces the 100 x 100 input to 25 x 25.
- A flattened feature vector of 8 x 25 x 25 values.
- Three fully connected layers producing a five-dimensional embedding.

The inference path also applies dynamic INT8 quantization to linear layers and uses memory mapping and no-copy weight loading when supported by PyTorch. These optimizations are designed for constrained 512 MB hosting environments.

### 3. Face Recognition

Face recognition reuses the Siamese feature extractor and passes its embedding into a trained scikit-learn classifier.

```text
Face image
  -> Haar crop
  -> 100 x 100 grayscale tensor
  -> Siamese embedding
  -> sklearn classifier
  -> Person label
```

The classifier artifact is loaded once and supports both dictionary and plain joblib formats:

- Dictionary checkpoint: `classifier` and optional `classes`
- Plain joblib model: falls back to the configured class list

### 4. Expression Recognition

The expression module supports several compatible model formats stored in `expression_model.t7`:

| Format | Architecture | Input handling |
|---|---|---|
| v1/v2 | Custom four-block CNN | Configurable square size, grayscale |
| ResNet18/MobileNetV2 | Backbone plus a new classification head | Three-channel grayscale, letterboxing, ImageNet normalization |
| EfficientNet-B0/MobileNet-V3-Large | Fine-tuned torchvision backbone | Three-channel grayscale, resize, ImageNet normalization |

The loader inspects the saved configuration instead of assuming one fixed network:

1. Load the checkpoint on CPU.
2. Read class names and architecture settings.
3. Rebuild the matching network.
4. Create the matching preprocessing pipeline.
5. Copy the saved weights into the network.
6. Cache the model, labels, and transform for later requests.

The custom CNN uses:

- Convolution and BatchNorm blocks.
- ReLU activations.
- Max pooling.
- Dropout.
- Global average pooling.
- A final linear classifier.

Optional test-time augmentation mirrors the transformed face and averages logits for the original and flipped images when enabled in the checkpoint.

## Project Structure

```text
face-app/
|-- app/
|   |-- main.py                         # FastAPI application and web routes
|   |-- config.py                       # Project settings
|   |-- Hackathon_setup/
|   |   |-- face_recognition.py         # Similarity and identity inference
|   |   |-- face_recognition_model.py   # Siamese network definition
|   |   |-- exp_recognition.py          # Expression preprocessing and inference
|   |   |-- exp_recognition_model.py    # Expression architectures and transforms
|   |   |-- haarcascade_*.xml           # OpenCV face and eye cascades
|   |   |-- lbpcascade_frontalface.xml  # Additional cascade asset
|   |   |-- *.t7 / *.sav                # Runtime model checkpoints, when deployed
|   `-- templates/
|       `-- *.html                      # Jinja2 web interface
|-- app/static/                         # Uploaded and preview images
|-- requirements.txt                     # Reproducible Python dependencies
|-- Dockerfile                           # CPU-optimized container build
`-- README.md                            # Project documentation
```

## Installation and Local Setup

### Prerequisites

- Python 3.11
- pip
- The required model artifacts:
  - `app/Hackathon_setup/siamese_model.t7`
  - `app/Hackathon_setup/face_classifier.sav`
  - `app/Hackathon_setup/expression_model.t7`

The application may start without model files, but calls to the corresponding feature will fail or use fallback behavior until the artifact is available.

### Create a Virtual Environment

```powershell
cd C:\Users\Bhargavi\Desktop\face-app
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Run the Web Application

```powershell
python app\main.py
```

The application listens on port `8001` by default.

Open:

- Application: `http://localhost:8001`
- Swagger UI: `http://localhost:8001/docs`
- OpenAPI: `http://localhost:8001/api/v1/openapi.json`

To use a custom port:

```powershell
$env:PORT="8080"
python app\main.py
```

## Docker

Build the image:

```powershell
docker build -t recognition-app .
```

Run it:

```powershell
docker run --rm -p 8001:8001 recognition-app
```

The Docker image uses the slim Python 3.11 runtime and CPU-only PyTorch wheels to reduce deployment size and memory requirements.

## Model Delivery and Deployment

The Docker build can download model artifacts from Hugging Face instead of storing large binaries in the repository.

Supported build arguments:

| Argument | Purpose |
|---|---|
| `HF_MODEL_BASE` | Base Hugging Face URL containing model artifacts |
| `SIAMESE_URL` | Direct URL for `siamese_model.t7` |
| `MODEL_VERSION` | Cache-busting model version label |

Example:

```powershell
docker build `
  --build-arg HF_MODEL_BASE="https://huggingface.co/<org>/<repo>/resolve/main" `
  --build-arg MODEL_VERSION="v2" `
  -t recognition-app .
```

The build attempts to download:

- `siamese_model.t7`
- `face_classifier.sav`
- `expression_model.t7`

Missing optional artifacts are skipped instead of stopping the container build.

## Memory and Reliability Choices

This project is designed with constrained hosting environments in mind:

- CPU-only PyTorch avoids CUDA library and GPU allocation overhead.
- Torch inference is restricted to one CPU thread.
- Model checkpoints are loaded once and cached.
- The expression model is released from memory after checkpoint transfer only where appropriate.
- The Siamese checkpoint supports memory mapping and no-copy state loading.
- Dynamic quantization reduces linear-layer storage and memory usage.
- `MALLOC_ARENA_MAX`, `OMP_NUM_THREADS`, and `MKL_NUM_THREADS` are limited in Docker.
- Invalid or unreadable image uploads return a clear message instead of raising an application error.
- OpenCV face detection falls back safely to the full image.

## Upload Behavior

`read_upload()` in [app/main.py](/c:/Users/Bhargavi/Desktop/face-app/app/main.py) does not trust the browser-provided MIME type alone. It uses Pillow to open the uploaded bytes and convert the image to RGB.

Each accepted image is saved beneath `app/static/` as a JPEG. The original filename is used when available, while a task-specific prefix distinguishes the two images in the similarity workflow.

If the upload has no bytes or cannot be decoded, the application renders:

```text
Could not read the image. Please upload a JPG or PNG photo.
```

## API Usage Example

Using PowerShell and `curl.exe`:

```powershell
curl.exe -X POST "http://localhost:8001/predict_expr_recognition/" `
  -F "file4=@C:\path\to\face.jpg"
```

The service returns an HTML Jinja2 result page. The `result` page value is:

- A person name for face recognition.
- A Euclidean distance for similarity.
- An emotion label for expression recognition.

## Technologies Used

- **FastAPI** for the web service and routes.
- **Uvicorn** as the ASGI server.
- **Jinja2** for server-rendered pages.
- **Pillow** for image decoding and conversion.
- **OpenCV** for Haar cascade face detection.
- **PyTorch and Torchvision** for neural-network inference.
- **scikit-learn and joblib** for face classification checkpoints.
- **NumPy** for image arrays and embedding operations.
- **Docker** for portable CPU deployment.
- **Hugging Face** as an optional model artifact source.

## Configuration

The project settings are defined in [app/config.py](/c:/Users/Bhargavi/Desktop/face-app/app/config.py):

- API prefix: `/api/v1`
- Project name: `Recognition API`
- Allowed CORS origins for local development and HTTPS variants
- Runtime port: `$PORT` or `8001`

## Training and Deployment Contract

For reproducible predictions, the training and deployment preprocessing must match exactly.

For face similarity and recognition:

- Resize the detected face to `100 x 100`.
- Use grayscale input.
- Convert to a PyTorch tensor.
- Use the same Siamese architecture and state-dictionary names.

For custom expression CNNs:

- Convert to grayscale.
- Resize to the `img_size` stored in the checkpoint.
- Convert to a tensor.
- Match the width, dropout, and head configuration used during training.

For backbone expression models:

- Convert grayscale to three identical RGB channels.
- Preserve the training square-padding policy.
- Resize to the saved image size.
- Use the saved normalization mean and standard deviation.

For transfer-learning checkpoints:

- Match the selected torchvision architecture.
- Match the 112-pixel resize or the saved `img_size`.
- Use ImageNet-style normalization unless otherwise stored in the checkpoint.

## Known Constraints

- Haar cascade detection is not as robust as modern detector models in low light or for rotated faces.
- Similarity uses Euclidean dissimilarity, not a calibrated probability or cosine match score.
- The default face classifier depends on trained artifacts and class mappings.
- Expression accuracy depends on checkpoint quality, data distribution, and preprocessing parity.
- The full-image fallback can improve availability but may reduce the quality of a prediction when no face is detected.
- The UI is intentionally lightweight and server-rendered rather than a separate frontend framework.

## Future Enhancements

- Add confidence scores and confidence thresholds.
- Add modern face and eye detection models.
- Return structured JSON responses in addition to HTML pages.
- Provide a REST endpoint for batch face comparison.
- Store uploaded images and predictions behind a configurable retention policy.
- Add automated model validation and preprocessing parity checks.
- Add health and readiness endpoints.
- Add model version and prediction metadata to responses.
- Add unit and integration tests for upload, detection, model loading, and routes.

## Development Checklist

Before deploying a newly trained model:

1. Confirm the artifact architecture and preprocessing settings.
2. Place the artifact in `app/Hackathon_setup/`.
3. Verify state-dictionary key names match the implementation.
4. Confirm class ordering is identical to training.
5. Validate CPU inference with a known image.
6. Confirm no face and multiple-face cases.
7. Rebuild the Docker image or update `MODEL_VERSION`.
8. Test the `/docs` route and all three prediction pages.
