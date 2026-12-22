# Neon Air Paint

My first computer vision project. Draw in the air with a colored object, and your webcam turns its movement into glowing neon lines.

**Live demo:** https://hasanshiraz18.github.io/neon-air-paint/

## Features
- Tracks colored objects in real time
- Neon glow drawing effect
- Clear and save your artwork
- Browser version with a retro handheld design

## What I learned
- **Webcam input:** reading video frame by frame with OpenCV
- **HSV color space:** why it works better than BGR for picking out colors
- **Masking:** using `cv2.inRange` to isolate one color
- **Red's wrap-around:** red sits at both ends of the hue scale, so it needs two ranges
- **Noise cleanup:** morphological opening and closing
- **Contours:** finding shapes and choosing the largest with `max` and `key`
- **Tracking:** using a bounding box to locate the object's tip
- **Smooth drawing:** joining points with lines instead of separate dots
- **Performance:** blurring a smaller image to reduce lag
- **Deployment:** hosting a web demo with GitHub Pages

## Challenges
- Lighting strongly affects color detection
- Background objects can be mistaken for the marker
- Fast movement left gaps between dots

## Run the Python version
    pip install opencv-python numpy
    python paint.py

Controls: `C` clear, `S` save, `Q` quit

## Tech used
Python, OpenCV, NumPy, HTML, CSS, JavaScript
