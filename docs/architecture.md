# Architecture

## V1 privacy flow

Webcam -> MediaPipe face detection -> face crop -> preprocessing
-> ONNX Runtime Web -> emotion probabilities -> temporal aggregation

Raw webcam frames never go to FastAPI. Only structured results
(emotion, confidence, intent) may be sent to the backend.

## Parts

- frontend/: Next.js + TypeScript + Tailwind
- backend/: FastAPI (lightweight, no frames)
- ml/: PyTorch training and ONNX export
