"""
flask_server.py
───────────────
Nhận annotated frame từ các encoder process qua ZeroMQ PULL,
phát MJPEG stream lên trình duyệt qua Flask.

Topology:
  tryN.py  ──PUSH──►  flask_server (PULL, port 5560)
  browser  ──GET──►   /stream/<cam_id>   (MJPEG)
  browser  ──GET──►   /                  (trang chính)
"""

import os, threading, time, pickle, queue
import cv2, zmq
from flask import Flask, Response, render_template_string

# ══════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════
DISPLAY_PULL_PORT = 5560          # tryN.py PUSH → đây
CAM_IDS           = ["cam1", "cam2", "cam3", "cam4"]
JPEG_QUALITY      = 80            # 0-100, giảm để giảm bandwidth
MAX_QUEUE         = 5             # giữ frame mới nhất
FLASK_PORT        = 5000
# ══════════════════════════════════════════════════════════

app = Flask(__name__)

# Mỗi cam có 1 queue chứa frame JPEG bytes mới nhất
frame_queues: dict[str, queue.Queue] = {
    cam: queue.Queue(maxsize=MAX_QUEUE) for cam in CAM_IDS
}

# ── ZeroMQ receiver thread ────────────────────────────────
def zmq_receiver():
    ctx  = zmq.Context()
    sock = ctx.socket(zmq.PULL)
    sock.setsockopt(zmq.RCVHWM, 20)
    sock.setsockopt(zmq.RCVTIMEO, 200)          # ms, để có thể thoát loop
    sock.bind(f"tcp://*:{DISPLAY_PULL_PORT}")
    print(f"[flask_server] ZeroMQ PULL bound on port {DISPLAY_PULL_PORT}")

    while True:
        try:
            raw = sock.recv()
        except zmq.Again:
            continue
        except Exception as e:
            print(f"[flask_server] ZMQ error: {e}")
            continue

        try:
            msg    = pickle.loads(raw)
            cam_id = msg["cam_id"]
            frame  = msg["frame"]            # numpy BGR

            # Encode JPEG
            ok, buf = cv2.imencode(
                ".jpg", frame,
                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
            )
            if not ok:
                continue
            jpeg = buf.tobytes()

            q = frame_queues.get(cam_id)
            if q is None:
                # Cam chưa biết — thêm động
                frame_queues[cam_id] = queue.Queue(maxsize=MAX_QUEUE)
                q = frame_queues[cam_id]

            # Bỏ frame cũ nếu queue đầy (giữ frame mới nhất)
            if q.full():
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
            q.put_nowait(jpeg)

        except Exception as e:
            print(f"[flask_server] Parse error: {e}")

threading.Thread(target=zmq_receiver, daemon=True).start()


# ── MJPEG generator ───────────────────────────────────────
BOUNDARY = b"--frame\r\n"
HEADER   = b"Content-Type: image/jpeg\r\n\r\n"

def gen_stream(cam_id: str):
    q = frame_queues.setdefault(cam_id, queue.Queue(maxsize=MAX_QUEUE))
    # Placeholder frame khi chưa có dữ liệu
    placeholder = _make_placeholder(cam_id)

    while True:
        try:
            jpeg = q.get(timeout=1.0)
        except queue.Empty:
            jpeg = placeholder

        yield BOUNDARY + HEADER + jpeg + b"\r\n"


def _make_placeholder(cam_id: str) -> bytes:
    """Tạo frame đen với text 'Waiting...' khi chưa có stream."""
    img = __import__("numpy").zeros((360, 640, 3), dtype="uint8")
    cv2.putText(img, f"Waiting for {cam_id}...", (60, 180),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (80, 80, 80), 2)
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 60])
    return buf.tobytes()


# ── Flask routes ──────────────────────────────────────────
@app.route("/stream/<cam_id>")
def stream(cam_id):
    return Response(
        gen_stream(cam_id),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


INDEX_HTML = """<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<title>Camera Dashboard</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { background: #111; color: #eee; font-family: monospace; }
  h1   { text-align: center; padding: 12px; font-size: 1.1rem;
         letter-spacing: 2px; color: #aaa; border-bottom: 1px solid #333; }
  .grid {
    display: grid;
    grid-template-columns: repeat({{ cols }}, 1fr);
    gap: 4px;
    padding: 8px;
  }
  .cell { position: relative; background: #000; }
  .cell img { width: 100%; display: block; }
  .label {
    position: absolute; top: 6px; left: 6px;
    background: rgba(0,0,0,.65); color: #0f0;
    font-size: .75rem; padding: 2px 6px; border-radius: 3px;
  }
</style>
</head>
<body>
<h1>▶ LIVE DETECTION DASHBOARD</h1>
<div class="grid">
  {% for cam in cams %}
  <div class="cell">
    <img src="/stream/{{ cam }}" alt="{{ cam }}">
    <span class="label">{{ cam }}</span>
  </div>
  {% endfor %}
</div>
</body>
</html>
"""

@app.route("/")
def index():
    cols = 2 if len(CAM_IDS) > 1 else 1
    return render_template_string(INDEX_HTML, cams=CAM_IDS, cols=cols)


if __name__ == "__main__":
    print(f"[flask_server] Starting on http://0.0.0.0:{FLASK_PORT}")
    # threaded=True để mỗi stream có thread riêng
    app.run(host="0.0.0.0", port=FLASK_PORT, threaded=True, debug=False)