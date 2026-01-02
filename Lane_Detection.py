# UNET BENZERİ BİR YAPIDA DENEME EĞİTİMİ
from pathlib import Path
import json
import cv2
import numpy as np
import tensorflow as tf
from collections import Counter

# --------------------------------------------------------
# 1) Kök dizinleri ayarla
# --------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_ROOT = BASE_DIR / "TUSimple"

TRAIN_ROOT = DATA_ROOT / "train_set"
TEST_ROOT  = DATA_ROOT / "test_set"   # test görüntüleri burada
SEG_ROOT   = TRAIN_ROOT / "seg_label" # TÜM maskeler (train/val/test) burada

print("BASE_DIR:", BASE_DIR)
print("DATA_ROOT:", DATA_ROOT, "exists:", DATA_ROOT.exists())

# --------------------------------------------------------
# 2) JSON okuma yardımcı fonksiyonu
#    (TuSimple formatı: JSON Lines -> satır satır JSON)
# --------------------------------------------------------
def load_json_lines(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"JSON dosyası bulunamadı: {path}")
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records

# --------------------------------------------------------
# 3) train_val.json -> train + validation kayıtları
# --------------------------------------------------------
train_val_json_path = SEG_ROOT / "train_val.json"
print("\ntrain_val.json path:", train_val_json_path)
print("Exists:", train_val_json_path.exists())

train_val_data = load_json_lines(train_val_json_path)
total_tv = len(train_val_data)
print("\ntrain_val.json içindeki toplam kayıt sayısı:", total_tv)

# Veri seti istatistikleri (sadece bilgi amaçlı)
sample = train_val_data[0]
lanes = sample["lanes"]
h_samples = sample["h_samples"]
raw_file = sample["raw_file"]

print("\nÖrnek kayıt:")
print("  lanes: ilk satır uzunluğu =", len(lanes[0]))
print("  h_samples uzunluğu =", len(h_samples))
print("  raw_file:", raw_file)

num_lanes_per_sample = [len(item["lanes"]) for item in train_val_data]
max_lanes = max(num_lanes_per_sample)
min_lanes = min(num_lanes_per_sample)

print("\nŞerit istatistikleri:")
print("  Minimum şerit sayısı:", min_lanes)
print("  Maksimum şerit sayısı:", max_lanes)

lane_count_hist = Counter(num_lanes_per_sample)
print("\nŞerit sayısına göre örnek sayıları:")
for k in sorted(lane_count_hist.keys()):
    print(f"  {k} şeritli örnek sayısı: {lane_count_hist[k]}")

# --------------------------------------------------------
# 4) Train / Validation kayıtlarını resmi sayılara göre ayır
#    (3626 train, 358 val hedef)
# --------------------------------------------------------
TARGET_TRAIN = 3626
TARGET_VAL   = 358

if total_tv >= TARGET_TRAIN + TARGET_VAL:
    train_records = train_val_data[:TARGET_TRAIN]
    val_records   = train_val_data[TARGET_TRAIN:TARGET_TRAIN + TARGET_VAL]
    print(f"\nResmi sayılara göre bölündü -> "
          f"train={len(train_records)}, val={len(val_records)}")
else:
    # Güvenlik için fallback: %80 / %20
    split_index = int(total_tv * 0.8)
    train_records = train_val_data[:split_index]
    val_records   = train_val_data[split_index:]
    print(f"\nBeklenen sayılardan az kayıt var, %80/%20 bölündü -> "
          f"train={len(train_records)}, val={len(val_records)}")

# --------------------------------------------------------
# 5) Test kayıtları (2782 görüntü) - test_label.json varsa
#    (Kaggle versiyonunda bu dosya kökte duruyor)
# --------------------------------------------------------
test_label_json_path = DATA_ROOT / "test_label.json"
if test_label_json_path.exists():
    test_records = load_json_lines(test_label_json_path)
    print("\ntest_label.json bulundu, test kayıt sayısı:", len(test_records))
else:
    test_records = []
    print("\n⚠ test_label.json bulunamadı, test seti hazırlanmayacak.")

# --------------------------------------------------------
# 6) raw_file benzersizlik ve görüntü boyutu analizi (train+val)
# --------------------------------------------------------
raw_files = [item["raw_file"] for item in train_val_data]
unique_raw_files = set(raw_files)

print("\nraw_file analizi (train+val):")
print("  Toplam raw_file kaydı       :", len(raw_files))
print("  Farklı (unique) raw_file sayısı:", len(unique_raw_files))
if len(raw_files) == len(unique_raw_files):
    print("  ✅ Tüm raw_file değerleri benzersiz.")
else:
    print("  ⚠️ raw_file içinde tekrar eden isimler var.")

print("\nGörüntü boyutu analizi (ilk ~300 train/val örneği)...")
img_shapes = set()
bad_images = 0
for rf in raw_files[:300]:
    img_path = TRAIN_ROOT / rf  # train_set/clips/...
    img = cv2.imread(str(img_path))
    if img is None:
        bad_images += 1
        continue
    h, w = img.shape[:2]
    img_shapes.add((h, w))

print("  Görüntü boyutları (yükseklik, genişlik) seti:")
for s in img_shapes:
    print("   ", s)
print("  Okunamayan (None dönen) görüntü sayısı:", bad_images)

# --------------------------------------------------------
# 7) Kayıtlardan image_path ve mask_path listeleri üret
# --------------------------------------------------------
def build_img_mask_paths(records, image_root: Path):
    img_paths, mask_paths = [], []
    for item in records:
        rf = item["raw_file"]   # örn: 'clips/0313-1/6040/20.jpg' veya 'clips/0530/...'
        img_path = image_root / rf

        # clips/0313-1/6040/20.jpg →  seg_label/0313-1/6040/20.png
        rel_inside_clips = Path(rf).relative_to("clips")
        mask_path = SEG_ROOT / rel_inside_clips
        mask_path = mask_path.with_suffix(".png")

        if img_path.exists() and mask_path.exists():
            img_paths.append(str(img_path))
            mask_paths.append(str(mask_path))
        # else: burada istersen debug için print açılabilir

    return img_paths, mask_paths

train_img_paths, train_mask_paths = build_img_mask_paths(train_records, TRAIN_ROOT)
val_img_paths,   val_mask_paths   = build_img_mask_paths(val_records,   TRAIN_ROOT)

if test_records:
    test_img_paths, test_mask_paths = build_img_mask_paths(test_records, TEST_ROOT)
else:
    test_img_paths, test_mask_paths = [], []

print("\nTensorFlow için liste uzunlukları:")
print("  Train  görüntü sayısı :", len(train_img_paths))
print("  Train  maske   sayısı :", len(train_mask_paths))
print("  Val    görüntü sayısı :", len(val_img_paths))
print("  Val    maske   sayısı :", len(val_mask_paths))
print("  Test   görüntü sayısı :", len(test_img_paths))
print("  Test   maske   sayısı :", len(test_mask_paths))

# -------------------------------------------------------------------------
# 8) TensorFlow Dataset: preprocess fonksiyonu ve dataset hazırlığı
# -------------------------------------------------------------------------
IMG_HEIGHT = 360
IMG_WIDTH  = 640
BATCH_SIZE = 4

def preprocess(img_path, mask_path):
    # --- Görüntü ---
    img = tf.io.read_file(img_path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, (IMG_HEIGHT, IMG_WIDTH))
    img = tf.cast(img, tf.float32) / 255.0  # 0-1 aralığı

    # --- Maske ---
    mask = tf.io.read_file(mask_path)
    mask = tf.image.decode_png(mask, channels=1)
    mask = tf.image.resize(
        mask,
        (IMG_HEIGHT, IMG_WIDTH),
        method=tf.image.ResizeMethod.NEAREST_NEIGHBOR
    )
    mask = tf.cast(mask > 0, tf.float32)  # binary maske

    return img, mask

AUTOTUNE = tf.data.AUTOTUNE

def make_dataset(img_paths, mask_paths, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices((img_paths, mask_paths))
    if shuffle:
        ds = ds.shuffle(buffer_size=min(1000, len(img_paths)))
    ds = ds.map(preprocess, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)
    return ds

train_ds = make_dataset(train_img_paths, train_mask_paths, shuffle=True)
val_ds   = make_dataset(val_img_paths,   val_mask_paths,   shuffle=False)

if test_img_paths:
    test_ds  = make_dataset(test_img_paths, test_mask_paths, shuffle=False)
else:
    test_ds = None

print("\nTF Dataset hazır:")
print("  train batch sayısı (tahmini):", int(np.ceil(len(train_img_paths) / BATCH_SIZE)))
print("  val   batch sayısı (tahmini):", int(np.ceil(len(val_img_paths)   / BATCH_SIZE)))
if test_ds is not None:
    print("  test  batch sayısı (tahmini):", int(np.ceil(len(test_img_paths) / BATCH_SIZE)))

# -------------------------------------------------------------------------
# 9) Basit bir U-Net benzeri model (lane segmentation için)
# -------------------------------------------------------------------------
def build_simple_unet(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)):
    inputs = tf.keras.Input(shape=input_shape)

    # Encoder
    x1 = tf.keras.layers.Conv2D(16, 3, activation='relu', padding='same')(inputs)
    x1 = tf.keras.layers.Conv2D(16, 3, activation='relu', padding='same')(x1)
    p1 = tf.keras.layers.MaxPool2D()(x1)

    x2 = tf.keras.layers.Conv2D(32, 3, activation='relu', padding='same')(p1)
    x2 = tf.keras.layers.Conv2D(32, 3, activation='relu', padding='same')(x2)
    p2 = tf.keras.layers.MaxPool2D()(x2)

    x3 = tf.keras.layers.Conv2D(64, 3, activation='relu', padding='same')(p2)
    x3 = tf.keras.layers.Conv2D(64, 3, activation='relu', padding='same')(x3)

    # Decoder
    u2 = tf.keras.layers.UpSampling2D()(x3)
    c2 = tf.keras.layers.Concatenate()([u2, x2])
    x4 = tf.keras.layers.Conv2D(32, 3, activation='relu', padding='same')(c2)
    x4 = tf.keras.layers.Conv2D(32, 3, activation='relu', padding='same')(x4)

    u1 = tf.keras.layers.UpSampling2D()(x4)
    c1 = tf.keras.layers.Concatenate()([u1, x1])
    x5 = tf.keras.layers.Conv2D(16, 3, activation='relu', padding='same')(c1)
    x5 = tf.keras.layers.Conv2D(16, 3, activation='relu', padding='same')(x5)

    outputs = tf.keras.layers.Conv2D(1, 1, activation='sigmoid')(x5)

    model = tf.keras.Model(inputs, outputs, name="simple_unet_lane")
    return model

model = build_simple_unet()
model.summary()

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# -------------------------------------------------------------------------
# 10) Eğitim
# -------------------------------------------------------------------------
EPOCHS = 5  # deneme için

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

# -------------------------------------------------------------------------
# 11) Test seti değerlendirmesi (varsa)
# -------------------------------------------------------------------------
if test_ds is not None:
    test_results = model.evaluate(test_ds)
    print("\nTest sonuçları (loss, accuracy):", test_results)

# Modeli kaydet (yeni Keras formatı)
model_path = BASE_DIR / "lane_unet_tusimple.keras"
model.save(model_path)
print("\n✅ Eğitim bitti, model kaydedildi:", model_path)