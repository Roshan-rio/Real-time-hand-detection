import cv2, mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks import python as mp_python
from pathlib import Path

MODEL = Path(__file__).with_name("hand_landmarker.task")


FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 2
FONT_COLOR = (0, 255, 255)
FONT_THICKNESS = 3
TEXT_POS = (40, 80)

def draw_keypoints(frame, lm):
    h, w = frame.shape[:2]
    for i, p in enumerate(lm):
        x, y = int(p.x * w), int(p.y * h)
        cv2.circle(frame, (x, y), 4, (255, 0, 0), -1)
        cv2.putText(frame, str(i), (x+4, y-4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)

def hand_open(lm):
    return (
        lm[8].y  < lm[6].y and
        lm[12].y < lm[10].y and
        lm[16].y < lm[14].y and
        lm[20].y < lm[18].y
    )

def hand_closed(lm):
    return (
        lm[8].y  > lm[6].y and
        lm[12].y > lm[10].y and
        lm[16].y > lm[14].y and
        lm[20].y > lm[18].y
    )

opts = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=str(MODEL)),
    num_hands=1
)
detector = vision.HandLandmarker.create_from_options(opts)

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break

    img = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    )
    res = detector.detect(img)

    text = "" 
    if res.hand_landmarks:
        lm = res.hand_landmarks[0]
        draw_keypoints(frame, lm)

        if hand_open(lm):
            text = "HELLO"

        # elif hand_closed(lm):
        #     text = "BYE"
        elif lm[8].y < lm[6].y:
            text = "UP"
        elif lm[20].y < lm[18].y:
            text = "DOWN"
        
        
    if text:
        cv2.putText(frame, text, TEXT_POS,
                    FONT, FONT_SCALE, FONT_COLOR, FONT_THICKNESS)

    cv2.imshow("Hand Keypoints", frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
