"""
zmq_config.py  —  revised for 4 concurrent encoders + 1 decoder
────────────────────────────────────────────────────────────────
Topology:
  tryN.py  ──PUSH(port 5555+N)──►  decoder (PULL x4, Poller)
  decoder  ──PUB(port 5600)──►     tryN.py (SUB, filter by video_id)

Mỗi encoder có port PUSH riêng → không tranh nhau queue.
Decoder dùng zmq.Poller để đọc 4 socket đồng thời, không block.
HWM đặt đủ lớn để không drop frame ở tốc độ inference thông thường.
"""

import zmq

# ── Per-cam PUSH ports ────────────────────────────────────
# cam1→5561, cam2→5562, cam3→5563, cam4→5564
CAM_IDS   = ["cam1", "cam2", "cam3", "cam4"]
BASE_PORT = 5561                          # encoder PUSH base

# Decoder trả kết quả qua 1 PUB duy nhất (SUB filter theo video_id)
PUB_PORT  = 5600
DECODER_HOST = "localhost"

# HWM — đặt cao để không drop; mỗi socket riêng nên không ảnh hưởng nhau
ENCODER_SND_HWM = 200   # tryN send queue
DECODER_RCV_HWM = 200   # decoder recv queue
DECODER_SND_HWM = 200   # decoder pub queue
ENCODER_RCV_HWM = 200   # tryN sub queue

def _cam_push_port(video_id: str) -> int:
    """cam1→5561, cam2→5562, …  Nếu không có trong danh sách thì hash."""
    if video_id in CAM_IDS:
        return BASE_PORT + CAM_IDS.index(video_id)
    return BASE_PORT + (hash(video_id) % 100)

# ══════════════════════════════════════════════════════════
#  ENCODER SIDE  (tryN.py gọi)
# ══════════════════════════════════════════════════════════

def make_encoder_sockets(context: zmq.Context, video_id: str):
    """Trả về (sock_push, sock_sub) cho một encoder process."""
    push_port = _cam_push_port(video_id)

    # PUSH: encoder → decoder
    sock_push = context.socket(zmq.PUSH)
    sock_push.setsockopt(zmq.SNDHWM, ENCODER_SND_HWM)
    sock_push.setsockopt(zmq.SNDTIMEO, 100)   # ms — tránh block vô hạn
    sock_push.connect(f"tcp://{DECODER_HOST}:{push_port}")

    # SUB: nhận kết quả từ decoder, filter theo video_id
    sock_sub = context.socket(zmq.SUB)
    sock_sub.setsockopt(zmq.RCVHWM, ENCODER_RCV_HWM)
    sock_sub.connect(f"tcp://{DECODER_HOST}:{PUB_PORT}")
    sock_sub.setsockopt_string(zmq.SUBSCRIBE, video_id)

    return sock_push, sock_sub


def encoder_send(sock_push: zmq.Socket, body: bytes) -> bool:
    """Gửi payload lên decoder. Trả False nếu timeout (không drop âm thầm)."""
    try:
        sock_push.send(body, zmq.NOBLOCK)
        return True
    except zmq.Again:
        # HWM đầy hoặc decoder chưa kịp đọc
        return False


def encoder_recv(sock_sub: zmq.Socket):
    """
    Non-blocking nhận kết quả. Trả None nếu chưa có hoặc frame corrupt.
    Validate length-prefix 4 bytes để tránh UnpicklingError khi body bị truncate.
    """
    import struct as _struct
    try:
        parts = sock_sub.recv_multipart(zmq.NOBLOCK)
        if len(parts) < 2:
            return None
        raw = parts[1]
        if len(raw) < 4:
            print(f"[encoder_recv] WARNING: frame quá ngắn ({len(raw)} bytes), bỏ qua")
            return None
        expected_len = _struct.unpack("<I", raw[:4])[0]
        body = raw[4:]
        if len(body) != expected_len:
            print(f"[encoder_recv] WARNING: truncate expect={expected_len} got={len(body)}, bỏ qua")
            return None
        return body
    except zmq.Again:
        return None


def close_encoder_sockets(sock_push, sock_sub, context: zmq.Context):
    sock_push.close(linger=0)
    sock_sub.close(linger=0)
    context.term()


# ══════════════════════════════════════════════════════════
#  DECODER SIDE  (decoder.py gọi)
# ══════════════════════════════════════════════════════════

def make_decoder_sockets(context: zmq.Context):
    """
    Trả về (poller, pull_sockets_dict, sock_pub).

    pull_sockets_dict: { video_id: sock_pull }
    Decoder dùng poller.poll() để đọc tất cả cam đồng thời.
    """
    pull_sockets = {}
    poller = zmq.Poller()

    for cam_id in CAM_IDS:
        port = _cam_push_port(cam_id)
        sock = context.socket(zmq.PULL)
        sock.setsockopt(zmq.RCVHWM, DECODER_RCV_HWM)
        sock.setsockopt(zmq.RCVTIMEO, -1)   # blocking — poller xử lý timeout
        sock.bind(f"tcp://*:{port}")
        pull_sockets[cam_id] = sock
        poller.register(sock, zmq.POLLIN)
        print(f"[zmq_config] Decoder PULL bound on port {port} for {cam_id}")

    # PUB: decoder → tất cả encoder (filter theo topic)
    sock_pub = context.socket(zmq.PUB)
    sock_pub.setsockopt(zmq.SNDHWM, DECODER_SND_HWM)
    sock_pub.bind(f"tcp://*:{PUB_PORT}")
    print(f"[zmq_config] Decoder PUB bound on port {PUB_PORT}")

    return poller, pull_sockets, sock_pub


def decoder_recv_all(poller: zmq.Poller,
                     pull_sockets: dict,
                     timeout_ms: int = 10):
    """
    Poll tất cả PULL sockets với timeout_ms.
    Trả về list các (cam_id, body_bytes) sẵn sàng để xử lý.
    Gọi trong vòng lặp decoder thay cho decoder_recv().
    """
    ready = []
    events = dict(poller.poll(timeout_ms))
    for cam_id, sock in pull_sockets.items():
        if events.get(sock) == zmq.POLLIN:
            try:
                body = sock.recv(zmq.NOBLOCK)
                ready.append((cam_id, body))
            except zmq.Again:
                pass
    return ready


import struct as _struct
import threading as _threading

_pub_lock = _threading.Lock()   # bảo vệ sock_pub khỏi concurrent send

def decoder_send(sock_pub: zmq.Socket, video_id: str, body: bytes):
    """
    Publish kết quả về encoder tương ứng.
    Lock bảo vệ sock_pub — nhiều inference thread cùng gọi hàm này
    mà không có lock sẽ khiến multipart frames bị xen kẽ nhau,
    dẫn đến UnpicklingError ở phía encoder.
    Frame format: [topic | 4-byte LE length | body]
    """
    length_prefix = _struct.pack("<I", len(body))   # 4 bytes little-endian
    with _pub_lock:
        sock_pub.send_multipart([video_id.encode(), length_prefix + body])


def close_decoder_sockets(poller, pull_sockets: dict,
                           sock_pub: zmq.Socket, context: zmq.Context):
    for sock in pull_sockets.values():
        poller.unregister(sock)
        sock.close(linger=0)
    sock_pub.close(linger=0)
    context.term()


# ── Backward-compat shim (nếu code cũ còn gọi hàm cũ) ───
def decoder_recv(sock_pull: zmq.Socket) -> bytes:
    """Deprecated — dùng decoder_recv_all() thay thế."""
    return sock_pull.recv()