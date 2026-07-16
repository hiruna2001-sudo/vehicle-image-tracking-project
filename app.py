import streamlit as st
import tempfile
import os
from ultralytics import YOLO
import cv2

st.set_page_config(page_title="Video Object Tracking", page_icon="🚗")
st.title("🚗 Video Object Tracking & Counting")
st.caption("Upload a video to detect, track, and count vehicles")

uploaded_video = st.file_uploader("Upload a video", type=["mp4", "mov", "avi"])
line_position = st.slider("Counting line position (% of frame height)", 0, 100, 60)

if uploaded_video is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(uploaded_video.read())
        video_path = tmp.name

    if st.button("Process Video"):
        with st.spinner("Running detection and tracking... this may take a minute"):
            model = YOLO("yolov8n.pt")
            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            line_y = int(height * line_position / 100)

            output_path = "output_annotated.mp4"
            out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

            crossed_ids = set()
            results = model.track(source=video_path, tracker="bytetrack.yaml", persist=True, classes=[2, 3, 5, 7], stream=True)

            for result in results:
                frame = result.orig_img.copy()
                cv2.line(frame, (0, line_y), (width, line_y), (0, 255, 255), 2)

                if result.boxes.id is not None:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    track_ids = result.boxes.id.cpu().numpy().astype(int)
                    for box, track_id in zip(boxes, track_ids):
                        x1, y1, x2, y2 = box.astype(int)
                        cy = (y1 + y2) // 2
                        if track_id not in crossed_ids and cy > line_y:
                            crossed_ids.add(track_id)
                        color = (0, 255, 0) if track_id in crossed_ids else (255, 0, 0)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(frame, f"ID {track_id}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                cv2.putText(frame, f"Count: {len(crossed_ids)}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                out.write(frame)

            out.release()

            try:
                os.remove(video_path)
            except PermissionError:
                pass

            final_output = "output_final.mp4"
            os.system(f'ffmpeg -y -i "{output_path}" -vcodec libx264 -acodec aac "{final_output}"')

        st.success(f"Done! Total unique vehicles counted: {len(crossed_ids)}")
        st.video(final_output)