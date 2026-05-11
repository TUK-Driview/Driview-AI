import cv2
import mediapipe as mp
import time
import math
import os
import glob

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True
)

# -----------------------------
# 영상 폴더 경로 설정
# -----------------------------
VIDEO_FOLDER = "facevideo"
VIDEO_EXTENSIONS = ["*.mp4", "*.avi", "*.mov", "*.mkv"]

MOUTH_OPEN_THRESHOLD = 0.30
YAWN_DURATION_SEC = 2.0

def get_distance(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

def analyze_video(video_path):
    """영상 한 개를 분석해서 하품 횟수 반환"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[오류] 영상 열기 실패: {video_path}")
        return 0

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / fps

    yawn_count = 0
    mouth_open_start_time = None
    yawn_counted = False

    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        current_time = frame_idx / fps  # 실제 영상 기준 시간(초)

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
                    yawn_counted = True
            else:
                mouth_open_start_time = None
                yawn_counted = False
        else:
            mouth_open_start_time = None
            yawn_counted = False

    cap.release()
    return yawn_count, duration_sec

def main():
    video_files = []
    for ext in VIDEO_EXTENSIONS:
        pattern = os.path.join(VIDEO_FOLDER, ext)
        video_files.extend(glob.glob(pattern))

    video_files.sort()

    if not video_files:
        print(f"[경고] '{VIDEO_FOLDER}' 폴더에 영상 파일이 없습니다.")
        return

    print(f"총 {len(video_files)}개 영상 분석 시작\n")
    print("-" * 50)

    results_summary = []

    for idx, video_path in enumerate(video_files, 1):
        filename = os.path.basename(video_path)
        print(f"[{idx}/{len(video_files)}] 분석 중: {filename}")

        yawn_count, duration_sec = analyze_video(video_path)

        results_summary.append({
            "파일": filename,
            "영상길이(초)": round(duration_sec, 1),
            "하품횟수": yawn_count,
        })

        print(f"  → 영상 길이: {duration_sec:.1f}초 | 하품 횟수: {yawn_count}회")

    print("\n" + "=" * 50)
    print("[ 전체 분석 결과 요약 ]")
    print("=" * 50)
    total_yawns = sum(r["하품횟수"] for r in results_summary)
    total_duration = sum(r["영상길이(초)"] for r in results_summary)

    for r in results_summary:
        print(f"{r['파일']:30s} | {r['영상길이(초)']:6.1f}초 | 하품 {r['하품횟수']:2d}회")

    print("-" * 50)
    print(f"{'전체 합계':30s} | {total_duration:6.1f}초 | 하품 {total_yawns:2d}회")
if __name__ == "__main__":
    main()