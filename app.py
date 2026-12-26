import threading

import av
import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer

st.set_page_config(page_title="Neon Air Paint", page_icon="🎨", layout="wide")

# name, HSV lower, HSV upper, BGR, enabled by default
# Red wraps around the hue scale (172..179 and 0..8), so its lower hue is
# bigger than its upper hue. make_mask() handles that case.
# Red and orange are off by default because skin tones fall in the same hues.
COLORS = [
    ("PINK",   (140, 112, 110), (169, 255, 255), (255, 0, 255),   True),
    ("GREEN",  (40, 70, 70),    (80, 255, 255),  (0, 255, 0),     True),
    ("BLUE",   (100, 120, 60),  (130, 255, 255), (255, 120, 0),   True),
    ("CYAN",   (85, 100, 80),   (99, 255, 255),  (255, 255, 0),   True),
    ("YELLOW", (22, 120, 120),  (35, 255, 255),  (0, 255, 255),   True),
    ("ORANGE", (9, 150, 120),   (20, 255, 255),  (0, 140, 255),   False),
    ("RED",    (172, 150, 100), (8, 255, 255),   (0, 0, 255),     False),
]
KERNEL = np.ones((5, 5), np.uint8)
FONT = cv2.FONT_HERSHEY_DUPLEX


def make_mask(hsv, lo, hi):
    """inRange that also supports hue ranges which wrap around (lo hue > hi hue)."""
    if lo[0] <= hi[0]:
        return cv2.inRange(hsv, np.array(lo), np.array(hi))
    part1 = cv2.inRange(hsv, np.array(lo), np.array((179, hi[1], hi[2])))
    part2 = cv2.inRange(hsv, np.array((0, lo[1], lo[2])), np.array(hi))
    return cv2.bitwise_or(part1, part2)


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
    step = (img.shape[1] - 20) // len(COLORS)
    for i, (name, _, _, bgr, _) in enumerate(COLORS):
        x = 20 + i * step
        shown = bgr if enabled[i] else (90, 90, 90)
        cv2.circle(img, (x, 25), 8, shown, -1, cv2.LINE_AA)
        if active[i]:
            cv2.circle(img, (x, 25), 13, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, name, (x + 18, 30), FONT, 0.4, (255, 255, 255), 1, cv2.LINE_AA)


class NeonPaintProcessor(VideoProcessorBase):
    """Runs on a background thread; keeps all drawing state inside the object."""

    def __init__(self):
        self.lock = threading.Lock()
        self.ranges = [(lo, hi) for _, lo, hi, _, _ in COLORS]
        self.enabled = [on for *_, on in COLORS]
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
                find_tip(make_mask(hsv, lo, hi)) if on else None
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
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Tilt+Neon&family=Outfit:wght@400;600&display=swap');

.stApp { background: radial-gradient(ellipse at top, #24104a 0%, #0d0821 60%); color: #ece8ff; }
[data-testid="stHeader"] { background: transparent; }
.stApp p, .stApp label, .stApp button, .stApp li { font-family: 'Outfit', sans-serif; }
.stApp p, .stApp label, .stApp li, .stApp h2 { color: #ece8ff; }
[data-testid="stSidebar"] { background: #150c31; border-right: 1px solid #3b2a70; }
.block-container { max-width: 900px; padding-top: 3rem; }

.neon-title {
    font-family: 'Tilt Neon', sans-serif; font-size: clamp(2.6rem, 7vw, 4.8rem);
    text-align: center; color: #fff; line-height: 1.1;
    text-shadow: 0 0 6px #fff, 0 0 18px #ff2bd6, 0 0 44px #ff2bd6;
}
.neon-sub { text-align: center; font-size: 1.1rem; margin: .6rem 0 1.6rem; }

.stButton button, .stDownloadButton button {
    background: transparent; border: 2px solid #35e6ff; border-radius: 999px;
    color: #fff; font-weight: 600;
}
.stButton button:hover, .stDownloadButton button:hover {
    border-color: #35e6ff; color: #fff; box-shadow: 0 0 18px #35e6ff;
}
video { border-radius: 16px; box-shadow: 0 0 30px rgba(255, 43, 214, .45); }
[data-testid="stExpander"] { border: 1px solid #3b2a70; border-radius: 12px; }
[data-testid="stExpander"] summary:hover { background: #24104a; }
</style>
<div class="neon-title">Neon Air Paint</div>
<div class="neon-sub">Hold up a coloured object, such as a highlighter cap,
and draw in the air with light.</div>
""", unsafe_allow_html=True)

ctx = webrtc_streamer(
    key="neon-air-paint",
    video_processor_factory=NeonPaintProcessor,
    rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
    media_stream_constraints={
        "video": {"width": {"ideal": 640}, "height": {"ideal": 480}},
        "audio": False,
    },
)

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
        st.warning("Press START to turn on the camera, then capture.")

st.caption("Your video is processed live and isn't saved. "
           "A snapshot is kept only when you capture one.")

if "snapshot" in st.session_state:
    st.image(st.session_state["snapshot"], caption="Your snapshot", use_container_width=True)
    st.download_button(
        "⬇️ Download neon_art.png",
        data=st.session_state["snapshot"],
        file_name="neon_art.png",
        mime="image/png",
    )

# Sidebar: choose colours and fine-tune detection
st.sidebar.header("Colours")
enabled = [
    st.sidebar.checkbox(name.title(), value=on, key=f"on_{name}")
    for name, _, _, _, on in COLORS
]
st.sidebar.caption("Red and orange are off by default because skin tones can trigger them.")

new_ranges = []
with st.sidebar.expander("Tune detection (HSV)"):
    st.caption("If a colour isn't detected in your lighting, widen its range here.")
    for name, lo, hi, _, _ in COLORS:
        st.markdown(f"**{name.title()}**")
        if lo[0] > hi[0]:
            # Red wraps around 0, so the hue slider is signed: -8 means hue 172.
            h = st.slider("Hue (negative values wrap around)", -90, 90,
                          (lo[0] - 180, hi[0]), key=f"h_{name}")
            h_lo, h_hi = h[0] % 180, h[1] % 180
        else:
            h_lo, h_hi = st.slider("Hue", 0, 179, (lo[0], hi[0]), key=f"h_{name}")
        s = st.slider("Saturation", 0, 255, (lo[1], hi[1]), key=f"s_{name}")
        v = st.slider("Value", 0, 255, (lo[2], hi[2]), key=f"v_{name}")
        new_ranges.append(((h_lo, s[0], v[0]), (h_hi, s[1], v[1])))

if ctx.video_processor:
    ctx.video_processor.enabled = enabled
    ctx.video_processor.ranges = new_ranges

with st.expander("Tips for better tracking"):
    st.markdown(
        "- Use good, even lighting and a plain background.\n"
        "- Keep same-coloured clothes and objects out of view.\n"
        "- Hide the coloured tip to lift the pen.\n"
        "- If the camera won't connect, try another network."
    )
