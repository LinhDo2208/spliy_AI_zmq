import os, signal, time, pickle, traceback, queue, threading
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "3"
os.environ["FOR_DISABLE_CONSOLE_CTRL_HANDLER"] = "1"

import torch
import zmq
import cv2
import numpy as np
import torchvision.transforms as T
from PIL import Image
from threading import Thread, Event
from collections import OrderedDict
import lz4.frame
from src.core.yaml_config import YAMLConfig
from zmq_config import (
    make_encoder_sockets,
    encoder_send,
    encoder_recv,
    close_encoder_sockets,
)

# ★ THÊM: import patch
import display_patch

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# ══════════════════════════════════════════════════════════
VIDEO_ID   = "cam2"
VIDEO_PATH = "traffic2.mp4"
# ══════════════════════════════════════════════════════════

THRESHOLD      = 0.5
TARGET_CLASSES = {0, 1, 2, 3, 5, 7}
FRAME_BUF_SIZE = 60
WINDOW_W       = 960
WINDOW_H       = 540
COLS           = 2
WARMUP         = 10

COCO_CLASSES = [
    "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
    "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat",
    "dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack","umbrella",
    "handbag","tie","suitcase","frisbee","skis","snowboard","sports ball","kite",
    "baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle",
    "wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich","orange",
    "broccoli","carrot","hot dog","pizza","donut","cake","chair","couch","potted plant",
    "bed","dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone",
    "microwave","oven","toaster","sink","refrigerator","book","clock","vase","scissors",
    "teddy bear","hair drier","toothbrush"
]
CLASS_COLORS = {
    0: (0, 255, 127), 1: (255, 165, 0),  2: (0, 200, 255),
    3: (255, 50,  50), 5: (255, 255, 0), 7: (180,  0, 255),
}
DEFAULT_COLOR = (200, 200, 200)

if not os.path.exists(VIDEO_PATH):
    print(f"❌ [{VIDEO_ID}] Không tìm thấy {VIDEO_PATH}"); exit()
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print(f"❌ [{VIDEO_ID}] Không mở được video"); exit()
print(f"🎥 [{VIDEO_ID}] Streaming từ {VIDEO_PATH}")

transform = T.Compose([
    T.Resize((640, 640)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def preprocess(frame):
    return transform(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))).unsqueeze(0)

device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🖥️  [{VIDEO_ID}] device: {device}")
cfg      = YAMLConfig("configs/dfine/dfine_hgnetv2_l_coco.yml")
model    = cfg.model
backbone = model.backbone
encoder  = model.encoder
backbone.load_state_dict(torch.load("weight/backbone.pth", map_location=device, weights_only=True))
encoder.load_state_dict( torch.load("weight/encoder.pth",  map_location=device, weights_only=True))
backbone.eval().to(device)
encoder.eval().to(device)

zmq_context          = zmq.Context()
sock_push, sock_sub  = make_encoder_sockets(zmq_context, VIDEO_ID)
print(f"🔌 [{VIDEO_ID}] ZeroMQ sockets ready")

frame_buffer      = OrderedDict()
frame_buffer_lock = threading.Lock()
send_queue        = queue.Queue(maxsize=30)
display_queue     = queue.Queue(maxsize=30)
stop_event        = Event()
frame_id_ctr      = 0

def add_frame(fid, frame):
    with frame_buffer_lock:
        frame_buffer[fid] = frame
        while len(frame_buffer) > FRAME_BUF_SIZE:
            frame_buffer.popitem(last=False)

def pop_frame(fid):
    with frame_buffer_lock:
        return frame_buffer.pop(fid, None)

def compress_features(encoder_out):
    compressed = []
    for f in encoder_out:
        f = f.float()
        if f.dim() == 4 and f.shape[0] == 1:
            f = f.squeeze(0)
        f_min  = f.amin(dim=(1,2), keepdim=True)
        f_max  = f.amax(dim=(1,2), keepdim=True)
        scale  = (f_max - f_min) / 255.0 + 1e-8
        q      = ((f - f_min) / scale).clamp(0, 255).to(torch.uint8)
        q_np   = q.cpu().numpy()
        compressed.append({
            'data':  lz4.frame.compress(q_np.tobytes()),
            'min':   f_min.cpu().numpy(),
            'scale': scale.cpu().numpy(),
            'shape': q_np.shape,
            'dtype': 'uint8'
        })
    return compressed

def draw_boxes(frame, boxes, scores, labels):
    h, w   = frame.shape[:2]
    boxes  = np.asarray(boxes,  dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int32)
    count  = 0
    for i in range(len(scores)):
        score = float(scores[i])
        if score < THRESHOLD: continue
        cls = int(labels[i])
        if cls not in TARGET_CLASSES: continue
        cx, cy, bw, bh = boxes[i]
        x1 = max(0, int((cx - bw/2) * w))
        y1 = max(0, int((cy - bh/2) * h))
        x2 = min(w-1, int((cx + bw/2) * w))
        y2 = min(h-1, int((cy + bh/2) * h))
        if (x2-x1) < 5 or (y2-y1) < 5: continue
        color = CLASS_COLORS.get(cls, DEFAULT_COLOR)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label_text = f"{COCO_CLASSES[cls]} {score:.2f}"
        (tw, th), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty = max(y1-4, th+4)
        cv2.rectangle(frame, (x1, ty-th-baseline), (x1+tw+2, ty+baseline), color, -1)
        cv2.putText(frame, label_text, (x1+1, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,0), 2, cv2.LINE_AA)
        count += 1
    return frame, count

def encoder_worker():
    global frame_id_ctr
    n = 0
    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0); continue
        fid = frame_id_ctr
        frame_id_ctr += 1
        n += 1
        add_frame(fid, frame.copy())
        try:
            tensor = preprocess(frame).to(device)
            with torch.no_grad():
                feats       = backbone(tensor)
                encoder_out = encoder(feats)
            payload = {
                "video_id": VIDEO_ID,
                "frame_id": fid,
                "features": compress_features(encoder_out),
                "warmup":   (n <= WARMUP),
            }
            send_queue.put(pickle.dumps(payload))
            print(f"📤 [{VIDEO_ID}] Sent frame {fid}")
        except Exception:
            traceback.print_exc()

def sender_worker():
    while not stop_event.is_set():
        try:
            body = send_queue.get(timeout=0.5)
            sent = encoder_send(sock_push, body)
            if not sent:
                print(f"⚠️  [{VIDEO_ID}] HWM đầy, drop frame")
        except queue.Empty:
            continue
        except Exception:
            traceback.print_exc()

def consumer_worker():
    while not stop_event.is_set():
        body = encoder_recv(sock_sub)
        if body is None:
            time.sleep(0.005)
            continue
        try:
            result   = pickle.loads(body)
            frame_id = result["frame_id"]
            video_id = result.get("video_id", VIDEO_ID)

            frame = pop_frame(frame_id)
            if frame is None:
                with frame_buffer_lock:
                    if frame_buffer:
                        frame = list(frame_buffer.values())[-1].copy()
                    else:
                        continue

            frame, count = draw_boxes(frame, result["boxes"], result["scores"], result["labels"])
            print(f"🖼️  [{video_id}] Drew frame {frame_id} ({count} objects)")

            text = f"{video_id} | frame {frame_id} | det {count}"
            cv2.putText(frame, text, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2, cv2.LINE_AA)
            cv2.putText(frame, text, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0),       1, cv2.LINE_AA)

            try:
                display_queue.put_nowait((video_id, frame))
            except queue.Full:
                pass

        except Exception:
            traceback.print_exc()

def shutdown(sig=None, frame=None):
    print(f"\n⏹️  [{VIDEO_ID}] Shutting down...")
    stop_event.set()
    cap.release()
    close_encoder_sockets(sock_push, sock_sub, zmq_context)
    print(f"✅ [{VIDEO_ID}] Done")
    os._exit(0)

signal.signal(signal.SIGINT,  shutdown)
signal.signal(signal.SIGTERM, shutdown)

print(f"🚀 [{VIDEO_ID}] Starting...")
Thread(target=encoder_worker,  daemon=True).start()
Thread(target=sender_worker,   daemon=True).start()
Thread(target=consumer_worker, daemon=True).start()

display_patch.install(VIDEO_ID, send_q=display_queue)

while True:
    time.sleep(1)