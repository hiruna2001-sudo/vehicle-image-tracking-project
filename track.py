from ultralytics import YOLO

model = YOLO("yolov8n.pt")

results = model.track(
    source="input_video.mp4",
    tracker="bytetrack.yaml",
    persist=True,
    save=True,
    classes=[2, 3, 5, 7]
)

print("Done. Check the 'runs/detect/track' folder for the output video.")