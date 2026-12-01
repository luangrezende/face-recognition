# face-recognition

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Real-time face recognition from a webcam with OpenCV, `face_recognition` and FAISS. It labels each known face in the video window with a name and a confidence value.

```mermaid
flowchart LR
    cam[Webcam<br/>640x480 MJPG] --> vs[VideoStream thread<br/>keeps latest frame]
    vs --> cap[Capture thread<br/>every 4th frame]
    cap --> fq[(frame_queue<br/>max 100)]
    fq --> proc[Processing thread<br/>half-size, CNN detect,<br/>encode, FAISS search]
    proc --> pq[(processed_queue<br/>max 100)]
    pq --> disp[Display thread<br/>boxes, labels, cv2.imshow]
```

## What it does

- Captures webcam video and runs detection and matching on a separate thread from capture and display.
- Detects faces with the `face_recognition` CNN model and matches each 128-dimensional encoding against your reference photos with a FAISS `IndexFlatL2` index.
- Draws a box with `name (confidence)` for each face, or `Desconhecido` when no reference is close enough.
- Caches the reference encodings in `encodings.pkl` after the first run.
- Uses a FAISS GPU index when one can be created, and falls back to CPU otherwise.

## Quick start

Requirements: Python, a webcam, and CMake plus a C++ toolchain to build `dlib` (a dependency of `face_recognition`). The `cnn` detector is very slow on CPU unless `dlib` was built with CUDA.

```bash
git clone https://github.com/luangrezende/face-recognition.git
cd face-recognition
pip install -r requirements.txt   # building dlib can take several minutes
mkdir faces                       # add one .jpg or .png per person
python src/test.py
```

Run it from the project root: `faces/`, `encodings.pkl` and `names_map.json` are resolved relative to the working directory. Press `q` in the video window, or Ctrl+C, to quit. The entry point is named `test.py` but it is the application, not a test suite.

`requirements.txt` installs `faiss-cpu`. For the GPU index, install a FAISS build with GPU support instead.

## Usage

Reference photos go in `faces/`. Only files ending in lowercase `.jpg` or `.png` are read, and the first face found in each image is used. Images without a detectable face are skipped with a warning.

By default the label is the filename without its extension. To use display names, copy `names_map.example.json` to `names_map.json`:

```json
{
    "john_doe.jpg": "John Doe",
    "jane_smith.jpg": "Jane Smith"
}
```

`faces/` and `names_map.json` are git-ignored, as is `encodings.pkl`. The cache is not refreshed when `faces/` or `names_map.json` change: delete `encodings.pkl` to rebuild it.

## Configuration

Constants at the top of `src/test.py`:

| Name | Default | Meaning |
| --- | --- | --- |
| `TOLERANCE` | `0.6` | Maximum squared L2 distance for a match |
| `FRAME_SKIP` | `4` | Process one frame out of every N |
| `DISPLAY_TIME` | `30` | Displayed frames a box and label stay after a detection |
| `KNOWN_FACES_DIR` | `faces` | Folder with reference images |
| `ENCODINGS_FILE` | `encodings.pkl` | Encoding cache |
| `NAMES_MAP_FILE` | `names_map.json` | Filename-to-name map |

## How it works

- The camera is opened at 640x480 with the MJPG codec and a requested 60 FPS. A `VideoStream` thread keeps reading it so the latest frame is always available.
- The capture thread pushes one frame in every `FRAME_SKIP` into `frame_queue`. The processing thread shrinks it to half size, detects faces with the `cnn` model, encodes them and searches the FAISS index for the nearest reference. The display thread draws the results and shows the window.
- FAISS returns squared L2 distances. A face matches when the distance to its nearest reference is below `TOLERANCE`, and the confidence shown is `1 - distance`.
- Boxes are scaled back to full-frame coordinates and kept in a dictionary keyed by name, for `DISPLAY_TIME` displayed frames.

## What it does not do

- It does not track faces across frames. Because boxes are keyed by name, several unknown faces in view share one `Desconhecido` box.
- It does not detect a changed `faces/` folder; see Usage above.
- It has no tests or CI.

## Development

There is no build step, test suite or linter in the repository. Run the application with `python src/test.py`.

## License

MIT, see [LICENSE](LICENSE).
