"""
display_patch.py
────────────────
Import module này vào đầu mỗi tryN.py để thay thế
cv2.imshow / display_queue bằng ZeroMQ PUSH tới flask_server.

Cách dùng — thêm 2 dòng vào tryN.py:

    import display_patch                        # ① import patch
    display_patch.install(VIDEO_ID, send_q=display_queue)  # ② cài vào

Sau đó XÓA (hoặc comment) toàn bộ vòng lặp main-thread:
    while True:
        ...cv2.imshow / waitKey...
"""

import pickle, queue, threading, zmq

FLASK_SERVER_PUSH_ADDR = "tcp://localhost:5560"  # phải khớp DISPLAY_PULL_PORT

_sock  = None
_ctx   = None
_lock  = threading.Lock()

def _get_sock():
    global _sock, _ctx
    if _sock is None:
        _ctx  = zmq.Context()
        _sock = _ctx.socket(zmq.PUSH)
        _sock.setsockopt(zmq.SNDHWM, 10)
        _sock.setsockopt(zmq.SNDTIMEO, 50)   # ms — drop nếu busy
        _sock.connect(FLASK_SERVER_PUSH_ADDR)
    return _sock


def push_frame(cam_id: str, frame):
    """Gửi 1 annotated frame (numpy BGR) lên flask_server."""
    try:
        body = pickle.dumps({"cam_id": cam_id, "frame": frame})
        with _lock:
            _get_sock().send(body, zmq.NOBLOCK)
    except zmq.Again:
        pass          # flask_server bận / queue đầy → bỏ frame
    except Exception as e:
        print(f"[display_patch] send error: {e}")


def install(cam_id: str, send_q: queue.Queue):
    """
    Chạy 1 daemon thread liên tục đọc (cam_id, frame) từ send_q
    và forward qua ZeroMQ tới flask_server.

    send_q phải chứa tuple (cam_id_str, frame_ndarray) — đúng
    format display_queue trong tryN.py.
    """
    def _worker():
        while True:
            try:
                _cam_id, frame = send_q.get(timeout=1.0)
                push_frame(_cam_id, frame)
            except queue.Empty:
                continue
            except Exception as e:
                print(f"[display_patch/{cam_id}] worker error: {e}")

    threading.Thread(target=_worker, daemon=True, name=f"disp_{cam_id}").start()
    print(f"[display_patch] installed for {cam_id} → {FLASK_SERVER_PUSH_ADDR}")