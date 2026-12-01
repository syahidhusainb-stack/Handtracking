
import cv2
import mediapipe as mp

from gesture import detect_gesture
from effects import VisualEffects


mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

effects = VisualEffects()

cap = cv2.VideoCapture(0)

with mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        results = hands.process(rgb)

        gesture = "NONE"

        if results.multi_hand_landmarks:

            for hand_landmarks in results.multi_hand_landmarks:

                gesture = detect_gesture(hand_landmarks)

                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                effects.neon_hand(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                lm = hand_landmarks.landmark

                center = (
                    int(lm[9].x * frame.shape[1]),
                    int(lm[9].y * frame.shape[0])
                )

                if gesture == "HEART":
                    effects.heart(frame, center)

        if gesture == "RAIN":
            frame = effects.rain(frame)

        elif gesture == "DISCO":
            frame = effects.disco(frame)

        cv2.rectangle(
            frame,
            (10, 10),
            (330, 65),
            (20, 20, 20),
            -1
        )

        cv2.putText(
            frame,
            f"GESTURE: {gesture}",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        cv2.imshow(
            "Hand Tracking Visual Effects",
            frame
        )

        if cv2.waitKey(1) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()
