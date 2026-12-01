
import cv2
import numpy as np
import random
import math


class VisualEffects:

    def __init__(self):
        self.drops = []
        self.hearts = []
        self.disco_hue = 0

    def rain(self, frame):
        h, w = frame.shape[:2]

        if len(self.drops) < 100:
            self.drops.append([
                random.randint(0, w),
                random.randint(-h, 0),
                random.randint(10, 25)
            ])

        for drop in self.drops:
            x, y, speed = drop

            cv2.line(
                frame,
                (x, y),
                (x - 2, y + 12),
                (255, 180, 0),
                2
            )

            drop[1] += speed

            if drop[1] > h:
                drop[0] = random.randint(0, w)
                drop[1] = random.randint(-100, 0)

        return frame

    def heart(self, frame, center):
        x, y = center

        for scale in [1.0, 0.8, 0.6]:
            size = int(25 * scale)

            cv2.ellipse(
                frame,
                (x - size // 2, y),
                (size // 2, size // 2),
                0, 180, 360,
                (255, 0, 255),
                2
            )

            cv2.ellipse(
                frame,
                (x + size // 2, y),
                (size // 2, size // 2),
                0, 180, 360,
                (255, 0, 255),
                2
            )

        pts = np.array([
            [x - 25, y],
            [x, y + 35],
            [x + 25, y]
        ], np.int32)

        cv2.polylines(
            frame, [pts], False,
            (255, 0, 255), 3
        )

        return frame

    def disco(self, frame):
        self.disco_hue = (self.disco_hue + 5) % 180

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        hsv[:, :, 0] = (
            hsv[:, :, 0].astype(np.int16)
            + self.disco_hue
        ) % 180

        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    def neon_hand(self, frame, hand_landmarks, connections):
        h, w = frame.shape[:2]

        points = []

        for lm in hand_landmarks.landmark:
            points.append((
                int(lm.x * w),
                int(lm.y * h)
            ))

        overlay = frame.copy()

        for connection in connections:
            start, end = connection

            cv2.line(
                overlay,
                points[start],
                points[end],
                (255, 0, 255),
                5
            )

        for point in points:
            cv2.circle(
                overlay,
                point,
                5,
                (255, 255, 255),
                -1
            )

        cv2.addWeighted(
            overlay, 0.7,
            frame, 0.3, 0, frame
        )

        return frame
