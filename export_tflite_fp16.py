import tensorflow as tf
from pathlib import Path

def dice_coef(y_true, y_pred, smooth=1e-6):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, 0.0, 1.0)
    inter = tf.reduce_sum(y_true * y_pred)
    denom = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred)
    return (2.0 * inter + smooth) / (denom + smooth)

def dice_loss(y_true, y_pred):
    return 1.0 - dice_coef(y_true, y_pred)

def bce_dice_loss(y_true, y_pred):
    bce = tf.keras.losses.BinaryCrossentropy()(y_true, y_pred)
    return bce + dice_loss(y_true, y_pred)

def iou_metric(y_true, y_pred, smooth=1e-6):
    y_pred_bin = tf.cast(y_pred > 0.5, tf.float32)
    y_true = tf.cast(y_true, tf.float32)
    inter = tf.reduce_sum(y_true * y_pred_bin)
    union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred_bin) - inter
    return (inter + smooth) / (union + smooth)

# --- PATH'LER ---
BASE_DIR = Path(__file__).resolve().parent
KERAS_PATH = BASE_DIR / "outputs" / "mobilenet_tusimple_seg_best.keras"
TFLITE_PATH = BASE_DIR / "outputs" / "lane_seg_fp16.tflite"

print("Loading:", KERAS_PATH)
model = tf.keras.models.load_model(
    str(KERAS_PATH),
    custom_objects={
        "bce_dice_loss": bce_dice_loss,
        "dice_coef": dice_coef,
        "iou_metric": iou_metric,
    },
    compile=False,  # inference için yeterli
)

# --- TFLite dönüşüm ---
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.float16]  # FP16
tflite_model = converter.convert()

TFLITE_PATH.write_bytes(tflite_model)
print("Saved:", TFLITE_PATH)
print("Size (MB):", TFLITE_PATH.stat().st_size / (1024 * 1024))
