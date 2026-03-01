# Face Recognition System

Real-time face recognition using OpenCV and FAISS with GPU acceleration.

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![OpenCV](https://img.shields.io/badge/opencv-4.x-green.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

## Overview

This application performs real-time face recognition through your webcam. It uses a multi-threaded pipeline to capture, process, and display video frames while identifying known faces with confidence scores.

Face encodings are cached after the first run, and FAISS handles efficient similarity search with optional GPU acceleration.

## Architecture

Multi-threaded pipeline with three dedicated threads:
- **Capture thread**: Grabs frames from the webcam
- **Processing thread**: Detects faces and matches against known encodings using FAISS
- **Display thread**: Renders bounding boxes and labels on the video feed

This architecture allows real-time processing without blocking the video stream.

## Tech Stack

- **Python 3.8+**
- **OpenCV** - Video capture and rendering
- **face_recognition** - Face detection and encoding
- **FAISS** - Fast similarity search (CPU/GPU)
- **NumPy** - Array operations
- **Pickle** - Encoding persistence

## Getting Started

### Prerequisites

- Python 3.8 or higher
- Webcam
- (Optional) NVIDIA GPU with CUDA for accelerated matching

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/face-recognition.git
cd face-recognition

# Install dependencies
pip install opencv-python face-recognition faiss-cpu numpy

# For GPU support, install faiss-gpu instead:
# pip install faiss-gpu
```

### Setup

1. Create a `faces/` directory in the project root
2. Add reference images (`.jpg` or `.png`) of people you want to recognize
3. (Optional) Create `names_map.json` to map filenames to display names:

```json
{
    "john_doe.jpg": "John Doe",
    "jane_smith.jpg": "Jane Smith"
}
```

If `names_map.json` is not provided, filenames (without extensions) will be used as labels.

### Running

```bash
python src/test.py
```

Press `q` to quit.

## How It Works

1. On first run, the system generates face encodings for all images in `faces/` and saves them to `encodings.pkl`
2. Subsequent runs load cached encodings for faster startup
3. Detected faces are matched against the FAISS index using L2 distance
4. Matches within the tolerance threshold (default: 0.6) are labeled with names and confidence scores
5. Bounding boxes persist for 30 frames after detection

## Configuration

Adjustable parameters in `test.py`:

- `TOLERANCE` - Maximum distance for a match (default: 0.6)
- `FRAME_SKIP` - Process every Nth frame (default: 4)
- `DISPLAY_TIME` - Frames to display label after detection (default: 30)

## Project Structure

```
face-recognition/
├── src/
│   ├── test.py           # Main application
│   └── names_map.json    # Name mappings
├── faces/                # Reference images (user-created)
├── encodings.pkl         # Cached face encodings (auto-generated)
├── LICENSE
└── README.md
```

## License

MIT License - see [LICENSE](LICENSE) for details.