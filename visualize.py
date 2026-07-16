from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")
LINE_Y = 650
crossed_ids = set()

cap = cv2.VideoCapture("input_video.mp4")
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

out = cv2.VideoWriter("output_annotated.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

results = model.track(source="input_video.mp4", tracker="bytetrack.yaml", persist=True, classes=[2, 3, 5, 7], stream=True)

for result in results:
    frame = result.orig_img.copy()
    cv2.line(frame, (0, LINE_Y), (width, LINE_Y), (0, 255, 255), 2)

    if result.boxes.id is not None:
        boxes = result.boxes.xyxy.cpu().numpy()
        track_ids = result.boxes.id.cpu().numpy().astype(int)

        for box, track_id in zip(boxes, track_ids):
            x1, y1, x2, y2 = box.astype(int)
            cy = (y1 + y2) // 2

            if track_id not in crossed_ids and cy > LINE_Y:
                crossed_ids.add(track_id)

            color = (0, 255, 0) if track_id in crossed_ids else (255, 0, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"ID {track_id}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.putText(frame, f"Count: {len(crossed_ids)}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    out.write(frame)

out.release()
print(f"Saved output_annotated.mp4 — total count: {len(crossed_ids)}")