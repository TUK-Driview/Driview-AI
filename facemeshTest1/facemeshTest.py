import cv2
import mediapipe as mp
import time
import math

mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True
)

cap = cv2.VideoCapture(0)

# -----------------------------
# 하품 감지용 상태 변수
# -----------------------------
MOUTH_OPEN_THRESHOLD = 0.30   # 입 벌어짐 비율 기준값 (조정 가능)
YAWN_DURATION_SEC = 2.0       # 3초 이상 벌리면 하품

mouth_open_start_time = None
yawn_count = 0
yawn_counted = False

def get_distance(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)  # 좌우 반전(보기 편하게)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    h, w, _ = frame.shape

    mouth_ratio = 0.0
    current_yawn_time = 0.0

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            # 메쉬 전체 표시
            mp_drawing.draw_landmarks(
                frame,
                face_landmarks,
                mp_face_mesh.FACEMESH_TESSELATION
            )

            # -----------------------------
            # 입 랜드마크 추출
            # -----------------------------
            # 위/아래/좌/우 입 포인트
            upper_lip = face_landmarks.landmark[13]
            lower_lip = face_landmarks.landmark[14]
            left_mouth = face_landmarks.landmark[61]
            right_mouth = face_landmarks.landmark[291]

            upper_lip_pt = (int(upper_lip.x * w), int(upper_lip.y * h))
            lower_lip_pt = (int(lower_lip.x * w), int(lower_lip.y * h))
            left_mouth_pt = (int(left_mouth.x * w), int(left_mouth.y * h))
            right_mouth_pt = (int(right_mouth.x * w), int(right_mouth.y * h))

            # 화면에 점 표시
            cv2.circle(frame, upper_lip_pt, 3, (0, 255, 0), -1)
            cv2.circle(frame, lower_lip_pt, 3, (0, 255, 0), -1)
            cv2.circle(frame, left_mouth_pt, 3, (255, 0, 0), -1)
            cv2.circle(frame, right_mouth_pt, 3, (255, 0, 0), -1)

            # 입 세로 / 가로 길이 계산
            mouth_height = get_distance(upper_lip_pt, lower_lip_pt)
            mouth_width = get_distance(left_mouth_pt, right_mouth_pt)

            if mouth_width > 0:
                mouth_ratio = mouth_height / mouth_width

            # -----------------------------
            # 하품 상태 판별
            # -----------------------------
            if mouth_ratio > MOUTH_OPEN_THRESHOLD:
                if mouth_open_start_time is None:
                    mouth_open_start_time = time.time()

                current_yawn_time = time.time() - mouth_open_start_time

                # 2초 이상 입 벌림 지속 + 아직 카운트 안 했으면
                if current_yawn_time >= YAWN_DURATION_SEC and not yawn_counted:
                    yawn_count += 1
                    yawn_counted = True
            else:
                # 입 다물면 상태 초기화
                mouth_open_start_time = None
                yawn_counted = False
                current_yawn_time = 0.0

    else:
        mouth_open_start_time = None
        yawn_counted = False

    # -----------------------------
    # 화면 출력
    # -----------------------------
    cv2.putText(frame, f"Mouth Ratio: {mouth_ratio:.2f}", (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.putText(frame, f"Yawn Count: {yawn_count}", (30, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    if mouth_open_start_time is not None:
        cv2.putText(frame, f"Open Time: {current_yawn_time:.1f}s", (30, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    if current_yawn_time >= YAWN_DURATION_SEC:
        cv2.putText(frame, "Yawning Detected!", (30, 160),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

    cv2.imshow("FaceMesh Yawn Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC 종료
        break

cap.release()
cv2.destroyAllWindows()