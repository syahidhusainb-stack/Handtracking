
def detect_gesture(hand_landmarks):
    lm = hand_landmarks.landmark

    index_open = lm[8].y < lm[6].y
    middle_open = lm[12].y < lm[10].y
    ring_open = lm[16].y < lm[14].y
    pinky_open = lm[20].y < lm[18].y

    thumb_open = abs(lm[4].x - lm[2].x) > 0.08

    # Dua jari
    if (index_open and middle_open
            and not ring_open and not pinky_open
            and not thumb_open):
        return "RAIN"

    # Love gesture sederhana
    if thumb_open and index_open and not middle_open:
        return "HEART"

    # Kepalan tangan
    if not (thumb_open or index_open or middle_open
            or ring_open or pinky_open):
        return "DISCO"

    return "NONE"
