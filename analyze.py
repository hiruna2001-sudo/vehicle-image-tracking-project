from ultralytics import YOLO

model = YOLO("yolov8n.pt")

LINE_Y = 650
crossed_ids = set()
track_history = {}

results = model.track(
    source="input_video.mp4",
    tracker="bytetrack.yaml",
    persist=True,
    classes=[2, 3, 5, 7],
    stream=True
)

for result in results:
    if result.boxes.id is None:
        continue

    boxes = result.boxes.xywh.cpu().numpy()
    track_ids = result.boxes.id.cpu().numpy().astype(int)

    for box, track_id in zip(boxes, track_ids):
        cx, cy = box[0], box[1]
        track_history.setdefault(track_id, []).append((cx, cy))
        if track_id not in crossed_ids and cy > LINE_Y:
            crossed_ids.add(track_id)

print(f"Total unique vehicles that crossed the line: {len(crossed_ids)}")
print(f"Total unique objects tracked overall: {len(track_history)}")