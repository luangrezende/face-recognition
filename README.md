# Face Recognition System

Real-time face recognition using OpenCV and FAISS with GPU acceleration.

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![OpenCV](https://img.shields.io/badge/opencv-4.x-green.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

## Overview

This application performs real-time face recognition through your webcam. It uses a multi-threaded pipeline to capture, process, and display video frames while identifying known faces with confidence scores.

Face encodings are cached after the first run, and FAISS handles efficient similarity search with optional GPU acceleration (it falls back to CPU when no GPU is available).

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
- CMake and a C++ build toolchain, needed to build `dlib` (a dependency of `face_recognition`):
  - Windows: [CMake](https://cmake.org/download/) and Visual Studio Build Tools with the "Desktop development with C++" workload
  - Linux: `sudo apt install build-essential cmake` (or your distribution's equivalent)
  - macOS: `xcode-select --install` and `brew install cmake`
- (Optional) NVIDIA GPU with CUDA for accelerated matching. Face detection uses the `cnn` model (`face_locations(..., model="cnn")`), which is very slow on CPU unless `dlib` was built with CUDA

### Installation

```bash
# Clone the repository
git clone https://github.com/luangrezende/face-recognition.git
cd face-recognition

# Install dependencies (building dlib can take several minutes)
pip install -r requirements.txt

# For GPU support, install faiss-gpu instead of faiss-cpu:
# pip install faiss-gpu
```

### Setup

1. Create a `faces/` directory in the project root
2. Add reference images (`.jpg` or `.png`) of people you want to recognize
3. (Optional) Copy `names_map.example.json` to `names_map.json` and map filenames to display names. The script reads it from the **current working directory**, so with the run command below it goes in the project root. `names_map.json` and `faces/` are git-ignored, so personal names and photos stay out of the repository:

```json
{
    "john_doe.jpg": "John Doe",
    "jane_smith.jpg": "Jane Smith"
}
```

If `names_map.json` is not provided, filenames (without extensions) will be used as labels. Only files ending in lowercase `.jpg` or `.png` are read, and the first face found in each image is used.

### Running

Run it from the project root, so that `faces/`, `encodings.pkl` and `names_map.json` resolve there:

```bash
python src/test.py
```

The entry point is named `test.py`, although it is the application and not a test suite. Press `q` in the video window (or Ctrl+C) to quit.

## How It Works

1. On first run, the system generates face encodings for all images in `faces/` and saves them to `encodings.pkl`
2. Subsequent runs load cached encodings for faster startup. The cache is not refreshed when you change `faces/` or `names_map.json`: delete `encodings.pkl` to rebuild it
3. Each detected face is matched against a FAISS `IndexFlatL2` index. The metric is the **squared** L2 distance between 128-dimensional encodings (FAISS returns squared distances)
4. A face is a match when its squared L2 distance to the nearest known encoding is below `TOLERANCE` (0.6, which is a Euclidean distance of about 0.77). Matches are labeled with the name and a confidence of `1 - distance`; anything else is labeled `Desconhecido`
5. Bounding boxes persist for 30 displayed frames after detection
6. Frames are captured at 640x480, one in every 4 is processed, and detection runs on a half-size copy of the frame

## Configuration

Adjustable parameters in `test.py`:

- `TOLERANCE` - Maximum squared L2 distance for a match (default: 0.6)
- `FRAME_SKIP` - Process every Nth frame (default: 4)
- `DISPLAY_TIME` - Frames to display label after detection (default: 30)
- `KNOWN_FACES_DIR`, `ENCODINGS_FILE`, `NAMES_MAP_FILE` - Paths of the reference images, the encoding cache and the names map, all relative to the working directory

## Project Structure

```
face-recognition/
├── src/
│   └── test.py           # Main application
├── faces/                # Reference images (user-created, git-ignored)
├── names_map.example.json # Example name mapping (copy to names_map.json)
├── encodings.pkl         # Cached face encodings (auto-generated)
├── requirements.txt
├── LICENSE
└── README.md
```

## License

MIT License - see [LICENSE](LICENSE) for details.