# 🚗 Video Object Tracking & Counting

A computer vision system that detects, tracks, and counts vehicles in traffic video footage using YOLOv8 and ByteTrack, deployed as an interactive Streamlit web app.

## What It Does

Upload a traffic video, and the app will:
- Detect vehicles (cars, motorcycles, buses, trucks) in every frame
- Track each vehicle across frames with a consistent ID, even as it moves
- Count unique vehicles crossing a user-adjustable line
- Output an annotated video showing bounding boxes, tracking IDs, the counting line, and a live running count

## Demo

<p align="center">
  <img src="1.png" alt="Demo screenshot 1" width="45%" />
  <img src="2.png" alt="Demo screenshot 2" width="45%" />
</p>

## Architecture

```
User uploads video (Streamlit)
        │
        ▼
YOLOv8 Detection (per frame)
   - Detects cars, motorcycles, buses, trucks
        │
        ▼
ByteTrack (built into ultralytics)
   - Matches detections across frames
   - Assigns a consistent ID to each object
        │
        ▼
Counting Logic
   - Checks if an object's center crosses the defined line
   - Counts each unique ID exactly once
        │
        ▼
OpenCV Visualization
   - Draws boxes, IDs, counting line, and running count
        │
        ▼
ffmpeg Re-encoding
   - Converts output to browser-compatible H.264
        │
        ▼
Streamlit displays result + download option
```

## Tech Stack

| Component | Tool |
|---|---|
| Object detection | YOLOv8 (`ultralytics`) |
| Multi-object tracking | ByteTrack |
| Video processing | OpenCV |
| Web UI | Streamlit |
| Video re-encoding | ffmpeg |

## How It Works

1. **Detection**: YOLOv8 (nano variant for speed) detects vehicles in each frame, filtered to COCO classes: car, motorcycle, bus, truck.
2. **Tracking**: ByteTrack links detections across frames into consistent object identities, using both high- and low-confidence detections to stay robust through partial occlusion.
3. **Counting**: Each tracked object's center point is checked against a user-defined horizontal line (adjustable via a slider, set as a percentage of frame height so it works across any video resolution). The first time an object crosses the line, its ID is added to a count — a set data structure ensures each vehicle is only counted once.
4. **Output**: OpenCV draws the visual overlay and writes the annotated video, which is then re-encoded with ffmpeg (H.264) for reliable browser playback.

## Run Locally

```bash
git clone https://github.com/hiruna2001-sudo/vehicle-image-tracking-project.git
cd vehicle-image-tracking-project

python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate  # Mac/Linux

pip install -r requirements.txt
```

**ffmpeg is required** for video re-encoding. Install it from [gyan.dev/ffmpeg/builds](https://www.gyan.dev/ffmpeg/builds/) and ensure it's added to your system PATH.

```bash
streamlit run app.py
```

Upload a video, adjust the counting line position, and click **Process Video**.

## Results

On a test traffic clip, the system detected and tracked a mix of cars, motorcycles, and trucks, correctly counting **11 unique vehicles** crossing the defined line. Manual verification against the source video is recommended for accuracy validation on new clips — tracking accuracy can vary depending on occlusion, video quality, and vehicle density.

## Limitations

- **ID switching**: heavily occluded vehicles (e.g., hidden behind another vehicle for several frames) may be assigned a new ID when they reappear, which can cause overcounting.
- **Single-line counting only**: currently supports one counting line; no support yet for multiple zones or lanes.
- **No speed estimation**: counts crossings only — does not calculate real-world vehicle speed.
- **CPU inference**: runs on CPU by default, so processing time scales with video length and resolution; not optimized for real-time/live video.
- **Fixed vehicle classes**: limited to YOLOv8's default COCO classes (car, motorcycle, bus, truck) — does not detect bicycles, scooters, or other vehicle types without retraining.

## Potential Improvements

- Cache the YOLO model using `@st.cache_resource` to avoid reloading on every run
- Add speed estimation via camera calibration
- Support multiple counting zones (e.g., separate entry/exit lines)
- Export tracking data to CSV for further analysis
- Evaluate tracking accuracy formally using MOTA/IDF1 metrics against manually labeled ground truth
- Adapt for real-time processing on a live camera feed

## Project Structure

```
├── app.py              # Main Streamlit web app
├── track.py             # Standalone detection + tracking test script
├── analyze.py            # Standalone counting logic test script
├── visualize.py           # Standalone visualization test script
├── requirements.txt        # Python dependencies
├── packages.txt             # System dependencies for deployment (ffmpeg)
└── .gitignore
```

## Author

Hiruna — Final Year Computer Science undergraduate, Faculty of Computing, University of Sri Jayewardenepura. Built as a portfolio project to complement AI/ML internship applications, extending detection experience from a final year project on vehicle damage assessment into multi-object tracking and video analytics.
