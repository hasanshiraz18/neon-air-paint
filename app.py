import threading

import av
import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer

st.set_page_config(page_title="Neon Air Paint", page_icon="🎨", layout="wide")
st.caption("🔒 Your webcam video is processed live and is not saved. Nothing is stored unless you click Capture snapshot.")
# name, HSV lower, HSV upper, BGR
COLORS = [
    ("PINK",  (140, 112, 110), (169, 255, 255), (255, 0, 255)),
    ("GREEN", (40, 70, 70),    (80, 255, 255),  (0, 255, 0)),
    ("BLUE",  (100, 120, 60),  (130, 255, 255), (255, 120, 0)),
]
KERNEL = np.ones((5, 5), np.uint8)
FONT = cv2.FONT_HERSHEY_DUPLEX


def find_tip(mask):
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        if cv2.contourArea(cnt) > 500:
            x, y, w, h = cv2.boundingRect(cnt)
            return x + w // 2, y
    return None


def draw_header(img, active, enabled):
    bar = img.copy()
    cv2.rectangle(bar, (0, 0), (img.shape[1], 50), (20, 20, 20), -1)
    cv2.addWeighted(bar, 0.6, img, 0.4, 0, img)
    for i, (name, _, _, bgr) in enumerate(COLORS):
        x = 30 + i * 120
        shown = bgr if enabled[i] else (90, 90, 90)
        cv2.circle(img, (x, 25), 10, shown, -1, cv2.LINE_AA)
        if active[i]:
            cv2.circle(img, (x, 25), 15, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, name, (x + 22, 31), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


class NeonPaintProcessor(VideoProcessorBase):
    """Runs on a background thread; keeps all drawing state inside the object."""

    def __init__(self):
        self.lock = threading.Lock()
        self.ranges = [(lo, hi) for _, lo, hi, _ in COLORS]
        self.enabled = [True] * len(COLORS)
        self.last = [None] * len(COLORS)
        self.canvas = None
        self.core = None
        self.clear_requested = False
        self.latest = None  # most recent output frame, used for snapshots

    def recv(self, frame):
        img = cv2.flip(frame.to_ndarray(format="bgr24"), 1)

        with self.lock:
            if self.canvas is None or self.canvas.shape != img.shape:
                self.canvas = np.zeros_like(img)
                self.core = np.zeros_like(img)
                self.last = [None] * len(COLORS)
            if self.clear_requested:
                self.canvas[:] = 0
                self.core[:] = 0
                self.last = [None] * len(COLORS)
                self.clear_requested = False

            ranges = list(self.ranges)
            enabled = list(self.enabled)

            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            tips = [
                find_tip(cv2.inRange(hsv, np.array(lo), np.array(hi))) if on else None
                for (lo, hi), on in zip(ranges, enabled)
            ]

            for i, tip in enumerate(tips):
                if tip and self.last[i]:
                    cv2.line(self.canvas, self.last[i], tip, COLORS[i][3], 12, cv2.LINE_AA)
                    cv2.line(self.core, self.last[i], tip, (255, 255, 255), 3, cv2.LINE_AA)
                self.last[i] = tip

            glow = cv2.GaussianBlur(self.canvas, (0, 0), 10)
            out = cv2.add(img, cv2.addWeighted(glow, 1.5, self.canvas, 0.8, 0))
            out = cv2.add(out, self.core)

            for i, tip in enumerate(tips):
                if tip:
                    cv2.circle(out, tip, 12, COLORS[i][3], 2, cv2.LINE_AA)
                    cv2.circle(out, tip, 3, (255, 255, 255), -1, cv2.LINE_AA)

            draw_header(out, tips, enabled)
            self.latest = out.copy()

        return av.VideoFrame.from_ndarray(out, format="bgr24")


# ---------------------------- UI ----------------------------
st.title("🎨 Neon Air Paint")
st.write(
    "Hold a **pink, green or blue** object (like a highlighter cap or a colored "
    "marker tip) up to your webcam and draw in the air. Each color paints its own "
    "neon line. Click **START** and allow camera access."
)

ctx = webrtc_streamer(
    key="neon-air-paint",
    video_processor_factory=NeonPaintProcessor,
    rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
    media_stream_constraints={
        "video": {"width": {"ideal": 640}, "height": {"ideal": 480}},
        "audio": False,
    },
)

# Sidebar: choose colors and fine-tune detection for your lighting
st.sidebar.header("Colors")
enabled = [st.sidebar.checkbox(name.title(), value=True, key=f"on_{name}") for name, *_ in COLORS]

new_ranges = []
with st.sidebar.expander("Tune detection (HSV)"):
    st.caption("If a color isn't detected in your lighting, widen its range here.")
    for name, lo, hi, _ in COLORS:
        st.markdown(f"**{name.title()}**")
        h = st.slider("Hue", 0, 179, (lo[0], hi[0]), key=f"h_{name}")
        s = st.slider("Saturation", 0, 255, (lo[1], hi[1]), key=f"s_{name}")
        v = st.slider("Value", 0, 255, (lo[2], hi[2]), key=f"v_{name}")
        new_ranges.append(((h[0], s[0], v[0]), (h[1], s[1], v[1])))

if ctx.video_processor:
    ctx.video_processor.enabled = enabled
    ctx.video_processor.ranges = new_ranges

col_clear, col_snap = st.columns(2)

if col_clear.button("🧹 Clear canvas", use_container_width=True):
    if ctx.video_processor:
        ctx.video_processor.clear_requested = True
    st.session_state.pop("snapshot", None)

if col_snap.button("📸 Capture snapshot", use_container_width=True):
    if ctx.video_processor:
        with ctx.video_processor.lock:
            frame = ctx.video_processor.latest
            frame = None if frame is None else frame.copy()
        if frame is not None:
            ok, png = cv2.imencode(".png", frame)
            if ok:
                st.session_state["snapshot"] = png.tobytes()
    else:
        st.warning("Start the camera first.")

if "snapshot" in st.session_state:
    st.image(st.session_state["snapshot"], caption="Your snapshot", width=480)
    st.download_button(
        "⬇️ Download neon_art.png",
        data=st.session_state["snapshot"],
        file_name="neon_art.png",
        mime="image/png",
    )

with st.expander("Tips"):
    st.markdown(
        "- Use good, even lighting and a plain background.\n"
        "- Avoid pink/green/blue clothing behind you, since it will be tracked too.\n"
        "- Drawing starts when the colored tip is visible in two consecutive frames; "
        "hide the tip to lift the pen.\n"
        "- If the camera won't connect on a school or office network, try home Wi-Fi or mobile data."
    )
