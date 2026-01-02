# MODEL BURADA EĞİTİLDİ (MOBİLNET2V+UNET)
import os
import json
import random
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras import layers, Model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# =========================================================
# 1) AYARLAR
# =========================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_ROOT = BASE_DIR / "TUSimple"

OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_PATH = OUT_DIR / "mobilenet_tusimple_seg_best.keras"


IMG_H, IMG_W = 160, 320

ROI_TOP_RATIO = 0.33 #üst kısmı kesmın kesilmesi
LANE_THICKNESS = 8 # Çizgi kalınlığı

BATCH = 4 # Aynı anda kaç örnekle gradient hesaplanacak.
EPOCHS = 15 # Dataset üzerinden kaç defa geçilecek.
LR = 1e-3 # ADAM Optimizasyonunun öğrenme oranıdır.(Klasik)
VAL_RATIO = 0.1 # Verinin yüzde 10 u validation.
SEED = 42 # Shuffle/ rastgelelik tekrarlanabilir olsun diye.

# İstersen epoch'u daha da kısaltmak için aç:
# Test için epoch başına adım sayısını kırpmak istersen
LIMIT_TRAIN_STEPS = None   # ör: 200 yaparsan çok hızlanır.
LIMIT_VAL_STEPS = None     # ör: 40

# Fine-tune (encoder açma) yapmak ister misin? İlk aşamada encoder’ı dondurup (freeze) sadece decoder’ı eğitiyor
DO_FINE_TUNE = False
FINE_TUNE_EPOCHS = 5
FINE_TUNE_LR = 1e-4

# Rastgelelikler tekrar üretilebilir olsun diye.
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# =========================================================
# 2) JSON OKUMA
# =========================================================
def read_label_json(json_path: Path):
    items = []
    with open(json_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "raw_file" in obj and "lanes" in obj and "h_samples" in obj:
                items.append(obj)
    return items

def find_label_files(root: Path):
    all_jsons = list(root.rglob("*.json"))
    train_labels = [p for p in all_jsons if "label_data" in p.name]
    return train_labels

# =========================================================
# 3) GÖRÜNTÜ PATH ÇÖZÜMLEME
# =========================================================
def build_image_index(root: Path):
    img_files = list(root.rglob("*.jpg")) + list(root.rglob("*.png"))
    img_map = {}
    for p in img_files:
        rel = p.relative_to(root).as_posix()
        img_map[rel] = p
    return img_files, img_map

def resolve_image_path(raw_file: str, img_files, img_map, root: Path):
    # JSON’daki raw_file string’ini gerçek dosya yoluna eşler.
    raw_file = raw_file.lstrip("./").replace("\\", "/")
    if raw_file in img_map:
        return img_map[raw_file]

    candidates = [p for rel, p in img_map.items() if rel.endswith(raw_file)]
    if candidates:
        return candidates[0]

    base = Path(raw_file).name
    candidates = [p for p in img_files if p.name == base]
    if candidates:
        return candidates[0]

    return None

# =========================================================
# 4) MASK ÜRETİMİ : JSON’daki lane noktalarını çizgiye dönüştürüp binary mask üretmek.
# =========================================================
def make_lane_mask(img_shape_hw, lanes, h_samples, thickness=8):
    H, W = img_shape_hw
    mask = np.zeros((H, W), dtype=np.uint8)

    for lane in lanes:
        pts = []
        for x, y in zip(lane, h_samples):
            if x is None:
                continue
            if x < 0:
                continue
            if 0 <= x < W and 0 <= y < H:
                pts.append((int(x), int(y)))

        if len(pts) >= 2:
            for i in range(len(pts) - 1):
                cv2.line(mask, pts[i], pts[i + 1], color=255, thickness=thickness)

    return mask

# Bir görüntü ve maskeyi model girişine uygun hale getirmek.
def preprocess_image_and_mask(img_path: Path, lanes, h_samples):
    img = cv2.imread(str(img_path))
    if img is None:
        return None, None

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]
    mask = make_lane_mask((H, W), lanes, h_samples, thickness=LANE_THICKNESS)

    y0 = int(ROI_TOP_RATIO * H) # üst kısmı keser (yol odak)
    img_roi = img[y0:H, :]
    mask_roi = mask[y0:H, :]

    img_res = cv2.resize(img_roi, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR) # doğal
    mask_res = cv2.resize(mask_roi, (IMG_W, IMG_H), interpolation=cv2.INTER_NEAREST) # etiket bozulmasın.

    mask_bin = (mask_res > 0).astype(np.float32)[..., None]
    img_res = img_res.astype(np.float32)
    img_res = preprocess_input(img_res)  # [-1,1]
    # MobileNetV2 için piksel aralığı [-1,1] olur.
    return img_res, mask_bin

# =========================================================
# 5) DATASET : Eğitim için “kayıt listesi” üretmek.
# =========================================================
def build_records(label_items, img_files, img_map, root):
    recs = []
    for it in label_items:
        p = resolve_image_path(it["raw_file"], img_files, img_map, root)
        if p is None:
            continue

        label_str = json.dumps(
            {"lanes": it["lanes"], "h_samples": it["h_samples"]},
            separators=(",", ":")
        )
        recs.append((str(p), label_str))
    return recs

def _to_str(x): # Bu fonksiyon img_path ve label_str bazen bytes gelir. Bu fonksiyon güvenli şekilde stringe çevirir.
    if isinstance(x, (bytes, bytearray)):
        return x.decode("utf-8")
    if isinstance(x, np.ndarray) and x.dtype.type is np.bytes_:
        return x.tobytes().decode("utf-8")
    if isinstance(x, (np.bytes_,)):
        return x.decode("utf-8")
    return str(x)

def tf_load_fn(img_path, label_str):# Path ve label string’i stringe çevirir
    img_path = _to_str(img_path)
    label_str = _to_str(label_str)

    obj = json.loads(label_str)
    lanes = obj["lanes"]
    h_samples = obj["h_samples"]

    img, m = preprocess_image_and_mask(Path(img_path), lanes, h_samples)
    if img is None: # Görüntü okunamazsa eğitim çökmesin diye sıfır tensor döndürür.
        img = np.zeros((IMG_H, IMG_W, 3), np.float32)
        m = np.zeros((IMG_H, IMG_W, 1), np.float32)

    return img.astype(np.float32), m.astype(np.float32)

def make_dataset(recs, batch=8, shuffle=True, cache_name="train"):
    paths = [r[0] for r in recs]
    labels = [r[1] for r in recs]

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(2000, seed=SEED, reshuffle_each_iteration=True)

    def _map(p, lab):
        img, m = tf.numpy_function(tf_load_fn, [p, lab], [tf.float32, tf.float32])
        img.set_shape((IMG_H, IMG_W, 3))
        m.set_shape((IMG_H, IMG_W, 1))
        return img, m

    ds = ds.map(_map, num_parallel_calls=tf.data.AUTOTUNE)

    # Disk cache (RAM yetmezse bile çalışır) — 2. epoch'tan sonra hızlanır
    ds = ds.cache(str(OUT_DIR / f"cache_{cache_name}"))

    ds = ds.batch(batch).prefetch(tf.data.AUTOTUNE)
    return ds

# =========================================================
# 6) MODEL : Encoder olarak MobileNetV2, decoder olarak U-Net benzeri upsampling ağı kurmak.
# =========================================================
def build_mobilenet_unet(input_shape=(IMG_H, IMG_W, 3)):
    base = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet"
    )

    layer_names = [ # U-Net’in temel fikri: encoder’daki ara feature map’leri decoder’a “skip connection” ile taşımak.Detay (ince çizgiler, kenarlar) kaybolmasın. Decoder upsample ederken tekrar “keskin” maske üretsin.
        "block_1_expand_relu",
        "block_3_expand_relu",
        "block_6_expand_relu",
        "block_13_expand_relu",
        "block_16_project",
    ]# MobilNetV2 içindeki ara katman isimleri.
    skips = [base.get_layer(n).output for n in layer_names]
    encoder = Model(inputs=base.input, outputs=skips, name="mobilenet_encoder")

    inputs = tf.keras.Input(shape=input_shape)
    s1, s2, s3, s4, x = encoder(inputs)

    def up_block(x, skip, filters): #Upsampling adımları
        x = layers.Conv2DTranspose(filters, 3, strides=2, padding="same")(x)
        x = layers.Concatenate()([x, skip])
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        return x

    x = up_block(x, s4, 256)
    x = up_block(x, s3, 128)
    x = up_block(x, s2, 64)
    x = up_block(x, s1, 32)
    x = layers.Conv2DTranspose(16, 3, strides=2, padding="same", activation="relu")(x)

    outputs = layers.Conv2D(1, 1, activation="sigmoid")(x)# her piksel için lane olma olasılığı (0-1).
    model = Model(inputs, outputs, name="mobilenet_unet")
    return model

# =========================================================
# 7) LOSS / METRIC ; Intersection over Union : tahmin edilen alan ile gerçek alanın kesişiminin, bu iki alanın birleşimine oranıdır.
# =========================================================
def dice_coef(y_true, y_pred, smooth=1e-6):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, 0.0, 1.0)
    inter = tf.reduce_sum(y_true * y_pred) #kesişim
    denom = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) # toplam büyüklük
    return (2.0 * inter + smooth) / (denom + smooth)
    #smooth: sıfıra bölmeyi engeller. Dice, kesişimi iki kat ağırlıklandırarak ölçen bir benzerlik metriğidir.
def dice_loss(y_true, y_pred):
    return 1.0 - dice_coef(y_true, y_pred)

def bce_dice_loss(y_true, y_pred):
    bce = tf.keras.losses.BinaryCrossentropy()(y_true, y_pred)
    return bce + dice_loss(y_true, y_pred)
    # İkisini topluyor: lane pikselleri az olduğu için (class imbalance) genelde daha iyi çalışır.

def iou_metric(y_true, y_pred, smooth=1e-6):
    y_pred_bin = tf.cast(y_pred > 0.5, tf.float32)
    y_true = tf.cast(y_true, tf.float32)
    inter = tf.reduce_sum(y_true * y_pred_bin)
    union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred_bin) - inter
    return (inter + smooth) / (union + smooth)

# =========================================================
# 8) GÖRSELLEŞTİRME
# =========================================================
def visualize_sample(record):
    img_path, label_str = record
    obj = json.loads(label_str)
    lanes, hs = obj["lanes"], obj["h_samples"]
    img, m = preprocess_image_and_mask(Path(img_path), lanes, hs)
    if img is None:
        print("Görüntü okunamadı:", img_path)
        return
    #çünkü preprocess_input görüntüyü [-1,1] yapmıştı; tekrar 0-255’e döndürüp göstermek için geri ölçekliyor.
    img_vis = ((img + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    mask_vis = m[..., 0]

    overlay = img_vis.copy()
    overlay[mask_vis > 0.5] = [255, 0, 0]

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1); plt.title("Image"); plt.imshow(img_vis); plt.axis("off")
    plt.subplot(1, 3, 2); plt.title("GT Mask"); plt.imshow(mask_vis, cmap="gray"); plt.axis("off")
    plt.subplot(1, 3, 3); plt.title("Overlay"); plt.imshow(overlay); plt.axis("off")
    plt.tight_layout()
    plt.show()

def visualize_prediction(model, record):
    img_path, label_str = record
    obj = json.loads(label_str)
    lanes, hs = obj["lanes"], obj["h_samples"]
    img, m = preprocess_image_and_mask(Path(img_path), lanes, hs)
    if img is None:
        print("Görüntü okunamadı:", img_path)
        return

    pred = model.predict(img[None, ...], verbose=0)[0]
    pred_bin = (pred[..., 0] > 0.5).astype(np.uint8)

    img_vis = ((img + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    gt = m[..., 0]

    overlay = img_vis.copy()
    overlay[pred_bin > 0] = [0, 255, 0]  # Pred
    overlay[gt > 0.5] = [255, 0, 0]      # GT

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1); plt.title("Image"); plt.imshow(img_vis); plt.axis("off")
    plt.subplot(1, 3, 2); plt.title("Pred Mask"); plt.imshow(pred_bin, cmap="gray"); plt.axis("off")
    plt.subplot(1, 3, 3); plt.title("Overlay (GT=Red, Pred=Green)"); plt.imshow(overlay); plt.axis("off")
    plt.tight_layout()
    plt.show()

# =========================================================
# 9) MAIN
# =========================================================
def main():
    assert DATA_ROOT.exists(), f"DATA_ROOT bulunamadı: {DATA_ROOT}"

    label_files = find_label_files(DATA_ROOT)
    assert len(label_files) > 0, f"label_data_*.json bulunamadı. DATA_ROOT: {DATA_ROOT}"

    items = []
    for lf in label_files:
        items.extend(read_label_json(lf))
    print("Toplam label item:", len(items))

    img_files, img_map = build_image_index(DATA_ROOT)
    print("Toplam image:", len(img_files))

    records = build_records(items, img_files, img_map, DATA_ROOT)
    print("Path çözülen kayıt:", len(records))
    assert len(records) > 100, "Çok az kayıt bulundu. DATA_ROOT yanlış olabilir."

    random.shuffle(records)

    val_n = int(len(records) * VAL_RATIO)
    val_recs = records[:val_n]
    train_recs = records[val_n:]
    print("Train:", len(train_recs), "Val:", len(val_recs))

    visualize_sample(random.choice(train_recs))

    train_ds = make_dataset(train_recs, batch=BATCH, shuffle=True, cache_name="train")
    val_ds = make_dataset(val_recs, batch=BATCH, shuffle=False, cache_name="val")

    # İstersen aşırı hız için: epoch içindeki step sayısını azalt (demo)
    if LIMIT_TRAIN_STEPS is not None:
        train_ds = train_ds.take(LIMIT_TRAIN_STEPS)
    if LIMIT_VAL_STEPS is not None:
        val_ds = val_ds.take(LIMIT_VAL_STEPS)

    model = build_mobilenet_unet()

    # HIZ: encoder freeze (CPU’da büyük fark)
    encoder = model.get_layer("mobilenet_encoder")
    encoder.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(LR),
        loss=bce_dice_loss,
        metrics=[dice_coef, iou_metric]
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(CKPT_PATH), save_best_only=True, monitor="val_dice_coef", mode="max"
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_dice_coef", mode="max", factor=0.5, patience=2, min_lr=1e-6
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_dice_coef", mode="max", patience=4, restore_best_weights=True
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    # Fine-tune opsiyonel
    if DO_FINE_TUNE:
        print("\n[Fine-tune] Encoder açılıyor...")
        encoder.trainable = True
        model.compile(
            optimizer=tf.keras.optimizers.Adam(FINE_TUNE_LR),
            loss=bce_dice_loss,
            metrics=[dice_coef, iou_metric]
        )
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=FINE_TUNE_EPOCHS,
            callbacks=callbacks
        )

    # Eğitim grafikleri
    plt.figure()
    plt.plot(history.history["loss"], label="train_loss")
    plt.plot(history.history["val_loss"], label="val_loss")
    plt.legend(); plt.title("Loss"); plt.show()

    plt.figure()
    plt.plot(history.history["dice_coef"], label="train_dice")
    plt.plot(history.history["val_dice_coef"], label="val_dice")
    plt.legend(); plt.title("Dice"); plt.show()

    # En iyi model ile örnek tahmin
    best_model = tf.keras.models.load_model(
        str(CKPT_PATH),
        custom_objects={
            "bce_dice_loss": bce_dice_loss,
            "dice_coef": dice_coef,
            "iou_metric": iou_metric
        }
    )
    visualize_prediction(best_model, random.choice(val_recs))
    visualize_prediction(best_model, random.choice(val_recs))

if __name__ == "__main__":
    main()
