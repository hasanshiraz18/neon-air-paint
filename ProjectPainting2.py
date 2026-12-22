import cv2
import numpy as np

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

# name, HSV lower, HSV upper, BGR
colors = [
    ("PINK",  (140, 112, 110), (169, 255, 255), (255, 0, 255)),
    ("GREEN", (40, 70, 70),    (80, 255, 255),  (0, 255, 0)),
    ("BLUE",  (100, 120, 60),  (130, 255, 255), (255, 120, 0)),
]
kernel = np.ones((5, 5), np.uint8)
last = [None] * len(colors)
canvas = core = None
FONT = cv2.FONT_HERSHEY_DUPLEX

def find_tip(mask):
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        if cv2.contourArea(cnt) > 500:
            x, y, w, h = cv2.boundingRect(cnt)
            return x + w // 2, y
    return None

def draw_header(img, active):
    bar = img.copy()
    cv2.rectangle(bar, (0, 0), (img.shape[1], 50), (20, 20, 20), -1)
    cv2.addWeighted(bar, 0.6, img, 0.4, 0, img)
    for i, (name, _, _, bgr) in enumerate(colors):
        x = 30 + i * 120
        cv2.circle(img, (x, 25), 10, bgr, -1, cv2.LINE_AA)
        if active[i]:
            cv2.circle(img, (x, 25), 15, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, name, (x + 22, 31), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, "C clear  S save  Q quit", (400, 31), FONT, 0.45,
                (200, 200, 200), 1, cv2.LINE_AA)

while True:
    success, img = cap.read()
    if not success:
        break
    img = cv2.flip(img, 1)
    if canvas is None:
        canvas, core = np.zeros_like(img), np.zeros_like(img)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    tips = [find_tip(cv2.inRange(hsv, np.array(lo), np.array(hi)))
            for _, lo, hi, _ in colors]

    for i, tip in enumerate(tips):
        if tip and last[i]:
            cv2.line(canvas, last[i], tip, colors[i][3], 12, cv2.LINE_AA)
            cv2.line(core, last[i], tip, (255, 255, 255), 3, cv2.LINE_AA)
        last[i] = tip

    glow = cv2.GaussianBlur(canvas, (0, 0), 10)
    out = cv2.add(img, cv2.addWeighted(glow, 1.5, canvas, 0.8, 0))
    out = cv2.add(out, core)

    for i, tip in enumerate(tips):
        if tip:
            cv2.circle(out, tip, 12, colors[i][3], 2, cv2.LINE_AA)
            cv2.circle(out, tip, 3, (255, 255, 255), -1, cv2.LINE_AA)

    draw_header(out, tips)
    cv2.imshow("Neon Paint", out)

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