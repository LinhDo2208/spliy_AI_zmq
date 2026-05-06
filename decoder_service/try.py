import os, signal, threading, pickle, traceback
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "3"
os.environ["FOR_DISABLE_CONSOLE_CTRL_HANDLER"] = "1"

import torch
import zmq
import numpy as np
import lz4.frame
from src.core.yaml_config import YAMLConfig
from zmq_config import (
    make_decoder_sockets,       # ★ trả về (poller, pull_sockets, sock_pub)
    decoder_recv_all,           # ★ thay cho decoder_recv
    decoder_send,
    close_decoder_sockets,
)

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# ── Device + Model ───────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("🚀 Cloud decoder device:", device)

cfg     = YAMLConfig("configs/dfine/dfine_hgnetv2_l_coco.yml")
model   = cfg.model
decoder = model.decoder
decoder.load_state_dict(torch.load("weight/decoder.pth", map_location=device, weights_only=True))
decoder.to(device).eval()

# ── ZeroMQ ───────────────────────────────────────────────────────────────────
zmq_context                    = zmq.Context()
poller, pull_sockets, sock_pub = make_decoder_sockets(zmq_context)   # ★
print("🔌 ZeroMQ sockets ready — PULL :5561-5564 | PUB :5600")

# ── Decompress ───────────────────────────────────────────────────────────────
def decompress_features(payload, device):
    reconstructed = []
    for item in payload:
        q_bytes  = lz4.frame.decompress(item['data'])
        q_np     = np.frombuffer(q_bytes, dtype=np.uint8).reshape(item['shape']).copy()
        q_tensor = torch.from_numpy(q_np).to(device)
        f_min    = torch.from_numpy(item['min']).to(device)
        scale    = torch.from_numpy(item['scale']).to(device)
        f_rec    = q_tensor.float() * scale + f_min
        reconstructed.append(f_rec.unsqueeze(0))
    return reconstructed

# ── Callback ─────────────────────────────────────────────────────────────────
def callback(body):
    try:
        payload  = pickle.loads(body)
        frame_id = payload["frame_id"]
        video_id = payload.get("video_id", "cam_unknown")

        print(f"📥 [{video_id}] Nhận frame {frame_id} → đang decode...")

        feats = decompress_features(payload['features'], device)

        with torch.no_grad():
            outputs = decoder(feats)

        # Parse outputs
        boxes = scores = labels = None
        if isinstance(outputs, dict):
            boxes  = outputs.get("pred_boxes",  outputs.get("boxes",  None))
            scores = outputs.get("pred_logits", outputs.get("pred_scores", outputs.get("scores", None)))
            labels = outputs.get("pred_labels", outputs.get("labels", None))

            if scores is not None and scores.dim() == 3:
                scores, labels = scores.sigmoid().max(dim=-1)

            if boxes  is not None and boxes.dim()  == 3: boxes  = boxes[0]
            if scores is not None and scores.dim() == 2: scores = scores[0]
            if labels is not None and labels.dim() == 2: labels = labels[0]

        elif isinstance(outputs, (list, tuple)) and len(outputs) >= 3:
            boxes, scores, labels = outputs[0], outputs[1], outputs[2]
            if boxes.dim()  == 3: boxes  = boxes[0]
            if scores.dim() == 3: scores, labels = scores[0].sigmoid().max(-1)
            elif scores.dim() == 2: scores = scores[0]; labels = labels[0]

        if boxes is None or scores is None or labels is None:
            print(f"   ❌ [{video_id}] Thiếu boxes/scores/labels, drop.")
            return

        result = {
            "video_id": video_id,
            "frame_id": frame_id,
            "boxes":    boxes.cpu().numpy(),
            "scores":   scores.cpu().numpy(),
            "labels":   labels.cpu().numpy(),
        }

        decoder_send(sock_pub, video_id, pickle.dumps(result))
        print(f"📤 [Cloud] Đã gửi kết quả về: {video_id} (Frame {frame_id})")

    except Exception:
        traceback.print_exc()

# ── Signal handler ────────────────────────────────────────────────────────────
def shutdown(sig, frame):
    print("\n⏹️  Cloud decoder shutting down...")
    close_decoder_sockets(poller, pull_sockets, sock_pub, zmq_context)   # ★
    print("✅ Done")
    os._exit(0)

signal.signal(signal.SIGINT,  shutdown)
signal.signal(signal.SIGTERM, shutdown)

# ── Start consuming ───────────────────────────────────────────────────────────
print("🎯 Cloud decoder ready, waiting for features...")

while True:
    try:
        # ★ Poll 4 socket cùng lúc, timeout 500ms (giữ Ctrl+C hoạt động)
        incoming = decoder_recv_all(poller, pull_sockets, timeout_ms=500)
        for _cam_id, body in incoming:
            # ★ Mỗi frame chạy trên thread riêng → 4 cam song song
            threading.Thread(target=callback, args=(body,), daemon=True).start()
    except KeyboardInterrupt:
        shutdown(None, None)
    except Exception:
        traceback.print_exc()