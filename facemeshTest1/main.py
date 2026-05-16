import cv2
import mediapipe as mp
import math
import os
import shutil
import tempfile

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse

app = FastAPI(title="Driview FaceMesh API")

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True
)

MOUTH_OPEN_THRESHOLD = 0.30
YAWN_DURATION_SEC = 2.0

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def get_distance(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def analyze_video(video_path: str) -> dict:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"영상 열기 실패: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / fps

    yawn_count = 0
    yawn_timestamps = []
    mouth_open_start_time = None
    yawn_counted = False
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        current_time = frame_idx / fps

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        h, w, _ = frame.shape
        mouth_ratio = 0.0

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                upper_lip = face_landmarks.landmark[13]
                lower_lip = face_landmarks.landmark[14]
                left_mouth = face_landmarks.landmark[61]
                right_mouth = face_landmarks.landmark[291]

                upper_lip_pt = (int(upper_lip.x * w), int(upper_lip.y * h))
                lower_lip_pt = (int(lower_lip.x * w), int(lower_lip.y * h))
                left_mouth_pt = (int(left_mouth.x * w), int(left_mouth.y * h))
                right_mouth_pt = (int(right_mouth.x * w), int(right_mouth.y * h))

                mouth_height = get_distance(upper_lip_pt, lower_lip_pt)
                mouth_width = get_distance(left_mouth_pt, right_mouth_pt)

                if mouth_width > 0:
                    mouth_ratio = mouth_height / mouth_width

            if mouth_ratio > MOUTH_OPEN_THRESHOLD:
                if mouth_open_start_time is None:
                    mouth_open_start_time = current_time

                open_duration = current_time - mouth_open_start_time

                if open_duration >= YAWN_DURATION_SEC and not yawn_counted:
                    yawn_count += 1
                    yawn_timestamps.append(round(current_time, 1))
                    yawn_counted = True
            else:
                mouth_open_start_time = None
                yawn_counted = False
        else:
            mouth_open_start_time = None
            yawn_counted = False

    cap.release()

    return {
        "yawn_count": yawn_count,
        "yawn_timestamps": yawn_timestamps,
        "duration_sec": round(duration_sec, 1),
    }


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"지원하지 않는 파일 형식입니다: {ext}")

    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        result = analyze_video(tmp_path)
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.remove(tmp_path)

    return JSONResponse(content={
        "filename": file.filename,
        "duration_sec": result["duration_sec"],
        "yawn_count": result["yawn_count"],
        "yawn_timestamps": result["yawn_timestamps"],
    })


@app.get("/health")
def health():
    return {"status": "ok"}
