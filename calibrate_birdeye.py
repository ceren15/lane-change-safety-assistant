import cv2
import numpy as np
from pathlib import Path

ROI_TOP_RATIO = 0.33
IMG_H, IMG_W = 160, 320
BEV_W, BEV_H = 400, 600
SCALE = 3

OUT_DIR = Path("./outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)
H_PATH = OUT_DIR / "homography_pi.npy"

points = []
mouse_xy = (0, 0)
saved_once = False


def crop_roi(frame_bgr):
    H, W = frame_bgr.shape[:2]
    y0 = int(ROI_TOP_RATIO * H)
    return frame_bgr[y0:H, :]


def to_base_coords(x_disp, y_disp):
    x0 = int(x_disp / SCALE)
    y0 = int(y_disp / SCALE)
    x0 = max(0, min(IMG_W - 1, x0))
    y0 = max(0, min(IMG_H - 1, y0))
    return x0, y0


def save_h_and_preview(roi_res):
    src = np.float32(points)
    dst = np.float32([
        [0, 0],
        [BEV_W - 1, 0],
        [BEV_W - 1, BEV_H - 1],
        [0, BEV_H - 1],
    ])
    H_mat = cv2.getPerspectiveTransform(src, dst)
    np.save(str(H_PATH), H_mat)
    print(f"✅ Homography kaydedildi: {H_PATH}")

    bev = cv2.warpPerspective(roi_res, H_mat, (BEV_W, BEV_H))
    cv2.imshow("BEV Preview", bev)
    cv2.waitKey(0)

    cv2.destroyAllWindows()


def mouse_cb(event, x, y, flags, param):
    global points, mouse_xy, saved_once
    x0, y0 = to_base_coords(x, y)
    mouse_xy = (x0, y0)

    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
        points.append([x0, y0])
        print(f"Point {len(points)}: ({x0},{y0})")
        saved_once = False


def get_one_frame_bgr():
    """
    Raspberry Pi'de önce PiCamera2 (CSI) dener.
    Olmazsa USB webcam için cv2.VideoCapture(0) kullanır.
    """
    # 1) PiCamera2 dene
    try:
        from picamera2 import Picamera2
        picam2 = Picamera2()
        # OpenCV için BGR daha kolay: XRGB8888 -> sonra BGR'ye çeviririz
        config = picam2.create_still_configuration(main={"size": (640, 480), "format": "RGB888"})
        picam2.configure(config)
        picam2.start()
        frame_rgb = picam2.capture_array()
        picam2.stop()

        if frame_rgb is None:
            raise RuntimeError("PiCamera2 frame None döndü")

        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        print("📷 Kamera: PiCamera2 (CSI) kullanıldı.")
        return frame_bgr

    except Exception as e:
        print(f"⚠️ PiCamera2 kullanılamadı, USB kamera denenecek. (Neden: {e})")

    # 2) USB webcam fallback
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Kamera açılamadı (ne PiCamera2 ne de USB).")

    ok, frame_bgr = cap.read()
    cap.release()

    if not ok or frame_bgr is None:
        raise RuntimeError("USB kameradan frame alınamadı.")

    print("📷 Kamera: USB (cv2.VideoCapture) kullanıldı.")
    return frame_bgr


def main():
    global saved_once, points

    # 1) Kalibrasyon için ilk frame’i al ve dondur
    frame = get_one_frame_bgr()

    roi = crop_roi(frame)
    roi_res = cv2.resize(roi, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)

    win = "Calibrate BEV (Pi)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, IMG_W * SCALE, IMG_H * SCALE)
    cv2.setMouseCallback(win, mouse_cb)

    print("Tuşlar: U/Backspace=undo | R=reset | Q/ESC=quit")
    print("4 nokta seçince otomatik homography kaydeder ve BEV önizleme açar.")

    while True:
        temp = roi_res.copy()

        for i, (px, py) in enumerate(points):
            cv2.circle(temp, (px, py), 3, (0, 0, 255), -1)
            cv2.putText(
                temp, str(i + 1), (px + 4, py - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA
            )

        temp_big = cv2.resize(temp, (IMG_W * SCALE, IMG_H * SCALE), interpolation=cv2.INTER_LINEAR)
        cv2.imshow(win, temp_big)

        if len(points) == 4 and not saved_once:
            save_h_and_preview(roi_res)
            saved_once = True

        key = cv2.waitKey(20) & 0xFF
        if key in (27, ord('q')):
            break
        if key in (ord('u'), 8):
            if points:
                points.pop()
                saved_once = False
        if key == ord('r'):
            points = []
            saved_once = False

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
