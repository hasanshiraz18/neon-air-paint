"""
Neon Air Paint - my first computer vision project.

Draw in the air using a webcam and a colored object.

Requirements: pip install opencv-python numpy
Controls: C = clear, S = save picture, Q = quit
"""
import cv2
import numpy as np

# name, HSV lower, HSV upper, BGR ink
COLORS = [
    ("Pink",   (140, 112, 110), (169, 255, 255), (255, 0, 255)),
    ("Green",  (40, 70, 70),    (80, 255, 255),  (0, 255, 0)),
    ("Blue",   (100, 120, 60),  (124, 255, 255), (255, 140, 40)),
    ("Red",    (170, 150, 80),  (6, 255, 255),   (40, 40, 255)),
    ("Orange", (8, 170, 120),   (20, 255, 255),  (25, 140, 255)),
    ("Yellow", (22, 110, 110),  (36, 255, 255),  (0, 230, 255)),
    ("Purple", (125, 80, 60),   (139, 255, 255), (255, 75, 155)),
]
KERNEL = np.ones((5, 5), np.uint8)


def make_mask(hsv, lower, upper):
    if lower[0] <= upper[0]:
        return cv2.inRange(hsv, lower, upper)
    # red wraps around the hue scale, so combine two ranges
    return (cv2.inRange(hsv, lower, (179, upper[1], upper[2])) |
            cv2.inRange(hsv, (0, lower[1], lower[2]), upper))


def find_tip(mask):
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > 500:
            x, y, w, h = cv2.boundingRect(largest)
            return x + w // 2, y
    return None


def add_glow(img, canvas):
    # blur a small copy: much faster than blurring the full frame
    small = cv2.resize(canvas, None, fx=0.25, fy=0.25)
    small = cv2.GaussianBlur(small, (0, 0), 2.5)
    glow = cv2.resize(small, (img.shape[1], img.shape[0]))
    return cv2.add(img, cv2.add(glow, canvas))


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    last = [None] * len(COLORS)
    lost = [0] * len(COLORS)
    canvas = core = None

    while True:
        success, img = cap.read()
        if not success:
            print("Could not read from the camera.")
            break
        img = cv2.flip(img, 1)  # mirror view
        if canvas is None:
            canvas, core = np.zeros_like(img), np.zeros_like(img)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        tips = []
        for i, (_, lower, upper, ink) in enumerate(COLORS):
            tip = find_tip(make_mask(hsv, lower, upper))
            if tip:
                lost[i] = 0
                prev = last[i]
                if prev and np.hypot(tip[0] - prev[0], tip[1] - prev[1]) < 180:
                    # smooth out jitter
                    tip = (int(prev[0] + (tip[0] - prev[0]) * 0.6),
                           int(prev[1] + (tip[1] - prev[1]) * 0.6))
                    cv2.line(canvas, prev, tip, ink, 10, cv2.LINE_AA)
                    cv2.line(core, prev, tip, (255, 255, 255), 3, cv2.LINE_AA)
                last[i] = tip
            else:
                lost[i] += 1
                if lost[i] > 8:  # bridge short detection dropouts
                    last[i] = None
            tips.append((tip, ink))

        out = cv2.add(add_glow(img, canvas), core)
        for tip, ink in tips:
            if tip:
                cv2.circle(out, tip, 12, ink, 2, cv2.LINE_AA)
        cv2.imshow("Neon Air Paint", out)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('c'):
            canvas[:] = 0
            core[:] = 0
        if key == ord('s'):
            cv2.imwrite("neon_art.png", out)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
