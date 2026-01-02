import time
from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf
from ultralytics import YOLO

# =========================
# AYARLAR (ilk kodunla aynı)
# =========================
IMG_H, IMG_W = 160, 320
ROI_TOP_RATIO = 0.33

CKPT_PATH = Path("./outputs/mobilenet_tusimple_seg_best.keras")
H_PATH    = Path("./outputs/homography_pi.npy")

BEV_W, BEV_H = 400, 600
LANE_WIDTH_M = 3.7
THRESH = 0.25
BEV_BOTTOM_START = 0.60
MORPH_KERNEL = 5

# =========================
# YOLO AYARLAR
# =========================
YOLO_WEIGHTS = "yolov8n.pt"
YOLO_CONF = 0.35
YOLO_CLASSES = {"car", "truck", "bus"}  # sadece bunları dikkate al

# =========================
# PREPROCESS (ilk kodunla aynı)
# =========================
def mobilenet_preprocess(x_rgb_float):
    return (x_rgb_float / 127.5) - 1.0

def crop_and_resize(frame_bgr):
    H, W = frame_bgr.shape[:2]
    y0 = int(ROI_TOP_RATIO * H)
    roi = frame_bgr[y0:H, :]

    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    roi_res = cv2.resize(roi_rgb, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)
    roi_res_float = roi_res.astype(np.float32)
    return roi_res_float, roi_res, roi  # roi: YOLO için BGR ROI

def warp_mask_to_bev(mask_bin, H_mat):
    mask_u8 = (mask_bin * 255).astype(np.uint8)
    bev = cv2.warpPerspective(mask_u8, H_mat, (BEV_W, BEV_H), flags=cv2.INTER_NEAREST)
    bev_bin = (bev > 0).astype(np.uint8)
    return bev_bin, bev

def postprocess_mask(mask_bin):
    if MORPH_KERNEL <= 1:
        return mask_bin
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MORPH_KERNEL, MORPH_KERNEL))
    m = (mask_bin * 255).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=1)
    return (m > 0).astype(np.uint8)

def lane_edges_from_bev(bev_bin, prev_left=None, prev_right=None):
    h, w = bev_bin.shape
    y0 = int(h * BEV_BOTTOM_START)
    slice_ = bev_bin[y0:, :]
    col_sum = slice_.sum(axis=0).astype(np.float32)

    if col_sum.max() < 20:
        return None, None

    col_sum = cv2.GaussianBlur(col_sum.reshape(1, -1), (1, 31), 0).ravel()
    peaks = np.argsort(col_sum)[::-1]

    chosen = []
    min_sep = int(w * 0.25)

    for x in peaks:
        if col_sum[x] < 20:
            break
        if all(abs(x - c) > min_sep for c in chosen):
            chosen.append(x)
        if len(chosen) == 2:
            break

    if len(chosen) == 2:
        left_x, right_x = sorted(chosen)
        if (right_x - left_x) < 60:
            return None, None
        return left_x, right_x

    if len(chosen) == 1:
        x = chosen[0]
        if prev_left is not None and prev_right is not None:
            lane_w = abs(prev_right - prev_left)
            lane_w = max(60, min(int(w * 0.9), lane_w))
        else:
            lane_w = int(w * 0.50)

        if x > w * 0.5:
            left_x = int(x - lane_w); right_x = int(x)
        else:
            left_x = int(x); right_x = int(x + lane_w)

        left_x = max(0, min(w - 1, left_x))
        right_x = max(0, min(w - 1, right_x))
        if right_x <= left_x + 30:
            return None, None
        return left_x, right_x

    return None, None

def offset_meters_from_bev(left_x, right_x, bev_w_px, lane_width_m=LANE_WIDTH_M):
    if left_x is None or right_x is None:
        return None, None, None

    lane_center_x = (left_x + right_x) / 2.0
    image_center_x = bev_w_px / 2.0
    deviation_px = image_center_x - lane_center_x
    lane_width_px = abs(right_x - left_x)

    if lane_width_px < 10:
        return None, lane_center_x, deviation_px

    meters_per_pixel = lane_width_m / lane_width_px
    deviation_m = deviation_px * meters_per_pixel
    return deviation_m, lane_center_x, deviation_px

def direction_text(deviation_m, deadband=0.10):
    if deviation_m is None:
        return "Serit bulunamadi"
    if abs(deviation_m) < deadband:
        return "Merkezde"
    if deviation_m > 0:
        return f"Saga kaydi: {deviation_m:.2f} m"
    return f"Sola kaydi: {abs(deviation_m):.2f} m"

def draw_overlay(roi_rgb_vis, pred_mask, msg, fps=None, left_free=None, right_free=None):
    out = roi_rgb_vis.copy()
    green = np.zeros_like(out)
    green[..., 1] = 255
    m = pred_mask.astype(bool)
    out[m] = cv2.addWeighted(out[m], 0.4, green[m], 0.6, 0)

    cv2.putText(out, msg, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                (255, 255, 255), 2, cv2.LINE_AA)

    if left_free is not None and right_free is not None:
        cv2.putText(out, f"Sol serit: {'BOS' if left_free else 'DOLU'}",
                    (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255,255,255), 2, cv2.LINE_AA)
        cv2.putText(out, f"Sag serit: {'BOS' if right_free else 'DOLU'}",
                    (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255,255,255), 2, cv2.LINE_AA)

    if fps is not None:
        cv2.putText(out, f"FPS: {fps:.1f}", (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.70,
                    (255, 255, 255), 2, cv2.LINE_AA)
    return out

# =========================
# YOLO yardımcılar (2. dosyadaki mantık, ilk koda entegre)
# =========================
def yolo_on_roi(yolo_model, roi_bgr):
    return yolo_model(roi_bgr, conf=YOLO_CONF, verbose=False)[0]

def side_lane_free(yolo_res, side="left"):
    H, W = yolo_res.orig_shape
    boxes = yolo_res.boxes
    if boxes is None:
        return True

    for b in boxes:
        cls = int(b.cls)
        name = yolo_res.names[cls]
        if name not in YOLO_CLASSES:
            continue

        x1, y1, x2, y2 = b.xyxy[0].cpu().numpy()
        cx = (x1 + x2) / 2

        if side == "left" and cx < W * 0.33:
            return False
        if side == "right" and cx > W * 0.66:
            return False

    return True

# =========================
# MAIN (kamera loop) - ilk kodun düzeni
# =========================
def main():
    assert CKPT_PATH.exists(), f"Model yok: {CKPT_PATH}"
    assert H_PATH.exists(), f"Homography yok: {H_PATH}"

    H_mat = np.load(str(H_PATH)).astype(np.float32)

    print("Seg model yukleniyor:", CKPT_PATH)
    seg_model = tf.keras.models.load_model(str(CKPT_PATH), compile=False)

    print("YOLO yukleniyor:", YOLO_WEIGHTS)
    yolo_model = YOLO(YOLO_WEIGHTS)

    cap = cv2.VideoCapture(0)  # gerekirse 1 dene
    if not cap.isOpened():
        raise RuntimeError("Kamera acilamadi. /dev/video0 var mi?")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    prev_t = time.time()
    prev_left, prev_right = None, None

    print("Kontroller: q/ESC = cikis")

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            continue

        roi_float, roi_rgb_vis, roi_bgr = crop_and_resize(frame)
        inp = mobilenet_preprocess(roi_float)[None, ...].astype(np.float32)

        pred = seg_model.predict(inp, verbose=0)[0, ..., 0]
        pred_mask = (pred > THRESH).astype(np.uint8)
        pred_mask = postprocess_mask(pred_mask)

        bev_bin, bev_u8 = warp_mask_to_bev(pred_mask, H_mat)

        left_x, right_x = lane_edges_from_bev(bev_bin, prev_left, prev_right)
        if left_x is not None and right_x is not None:
            prev_left, prev_right = left_x, right_x

        deviation_m, _, _ = offset_meters_from_bev(left_x, right_x, BEV_W, LANE_WIDTH_M)
        msg = direction_text(deviation_m, deadband=0.10)

        # ---- YOLO: yan şerit boş mu? (ROI üzerinde)
        yolo_res = yolo_on_roi(yolo_model, roi_bgr)
        left_free = side_lane_free(yolo_res, "left")
        right_free = side_lane_free(yolo_res, "right")
        yolo_vis = yolo_res.plot()

        now = time.time()
        fps = 1.0 / max(1e-6, (now - prev_t))
        prev_t = now

        vis = draw_overlay(roi_rgb_vis, pred_mask, msg, fps=fps,
                           left_free=left_free, right_free=right_free)

        cv2.imshow("Overlay (ROI resized)", cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        cv2.imshow("Pred Mask", pred_mask * 255)
        cv2.imshow("BEV Mask", bev_u8)
        cv2.imshow("YOLO on ROI", yolo_vis)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord('q')):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
