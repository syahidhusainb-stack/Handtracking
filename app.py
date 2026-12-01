
import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
from gesture import detect_gesture
from effects import VisualEffects

st.set_page_config(
    page_title="Hand Tracking Studio",
    page_icon="✋",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: #090914;
    color: white;
}
h1 {
    color: #b58cff;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

st.title("✋ HAND TRACKING STUDIO")
st.markdown(
    "<center>Real-Time Gesture Visual Effects</center>",
    unsafe_allow_html=True
)

st.divider()

st.subheader("Camera Settings")

run = st.checkbox("Activate Camera")

frame_placeholder = st.empty()
status_placeholder = st.empty()

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

effects = VisualEffects()

if run:
    camera = cv2.VideoCapture(0)

    with mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    ) as hands:

        while run:
            success, frame = camera.read()

            if not success:
                st.error("Camera not detected")
                break

            frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            results = hands.process(rgb)

            gesture = "NONE"

            if results.multi_hand_landmarks:
                for hand in results.multi_hand_landmarks:
                    gesture = detect_gesture(hand)

                    mp_draw.draw_landmarks(
                        frame,
                        hand,
                        mp_hands.HAND_CONNECTIONS
                    )

                    lm = hand.landmark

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

            frame_placeholder.image(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                channels="RGB",
                use_container_width=True
            )

            status_placeholder.markdown(
                f"### Current Gesture: `{gesture}`"
            )

    camera.release()

else:
    st.info("Centang Activate Camera untuk memulai.")
