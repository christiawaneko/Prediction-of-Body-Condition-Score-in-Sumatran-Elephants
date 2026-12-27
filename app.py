import gc
import time
import base64
import cv2
import numpy as np
from datetime import datetime
from flask       import Flask, request, jsonify, render_template
from pathlib     import Path
from ultralytics import YOLO

import tensorflow as tf
from tensorflow.keras.models                       import load_model
from tensorflow.keras.applications.efficientnet_v2 import preprocess_input

# ============================================================
# KONFIGURASI
# ============================================================

BASE_DIR     = Path(__file__).parent
OUTPUT_DIR   = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)  # buat folder jika belum ada

MODEL_YOLO   = BASE_DIR / "models" / "best.pt"       # model v7 hasil training
MODEL_UNET   = BASE_DIR / "models" / "unet_model_skenario_2.h5"
#MODEL_UNET   = BASE_DIR / "models" / "unet_model.h5"
#MODEL_EFFNET = BASE_DIR / "models" / "efficientnet_model.h5"
#MODEL_EFFNET = BASE_DIR / "models" / "efficientnet_model.keras"
MODEL_EFFNET = BASE_DIR / "models" / "efficientnet_model_clean.keras"

TARGET_SIZE    = (384, 384)
UNET_THRESHOLD = 0.5
CONF_YOLO      = 0.10          # diturunkan dari 0.50 → lebih sensitif untuk foto drone
ELEPHANT_CLS   = 20            # class elephant di COCO 80-kelas (0-indexed)
MAX_FILE_SIZE  = 20 * 1024 * 1024
ALLOWED_EXT    = {'.jpg', '.jpeg', '.png', '.webp'}
VALID_BCS      = [30, 45, 50, 55, 60, 70]

# Nama 80 kelas COCO — digunakan untuk menampilkan label non-gajah
COCO_NAMES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train',
    'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep',
    'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella',
    'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard',
    'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard',
    'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup', 'fork',
    'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
    'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
    'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv',
    'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave',
    'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase',
    'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]

# ============================================================

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE


# ── Load model ───────────────────────────────────────────────

def load_models():
    """Muat YOLO v7, UNet, dan EfficientNetV2m."""
    yolo = unet = effnet = None

    try:
        yolo = YOLO(str(MODEL_YOLO))
        print(f"YOLO v7      : {MODEL_YOLO.name}")
    except Exception as e:
        print(f"YOLO gagal!  : {e}")

    try:
        unet = load_model(str(MODEL_UNET), compile=False)
        print(f"UNet         : {MODEL_UNET.name}")
    except Exception as e:
        print(f"UNet gagal!  : {e}")

    # EfficientNet — 3 cara fallback untuk kompatibilitas antar versi Keras
    # Cara 1: load biasa
    try:
        effnet = load_model(str(MODEL_EFFNET), compile=False)
        print(f"EfficientNet : {MODEL_EFFNET.name}")
    except Exception:
        pass

    # Cara 2: via Keras 3 standalone
    if effnet is None:
        try:
            import keras as keras3
            effnet = keras3.models.load_model(str(MODEL_EFFNET), compile=False)
            print(f"EfficientNet : berhasil via Keras 3")
        except Exception:
            pass
    # Cara 3: abaikan quantization_config di layer Dense
    if effnet is None:
        try:
            from tensorflow.keras.layers import Dense as _Dense
            class PatchedDense(_Dense):
                def __init__(self, *args, **kwargs):
                    kwargs.pop('quantization_config', None)
                    super().__init__(*args, **kwargs)
            effnet = load_model(
                str(MODEL_EFFNET), compile=False,
                custom_objects={'Dense': PatchedDense}
            )
            print(f"EfficientNet : berhasil via PatchedDense")
        except Exception as e:
            print(f"EfficientNet gagal (semua cara): {e}")
    return yolo, unet, effnet


print("\n" + "=" * 45)
print("  Loading models...")
print("=" * 45)
yolo_model, unet_model, effnet_model = load_models()
models_ready = all([yolo_model, unet_model, effnet_model])
print(f"\nStatus: {'Semua model siap ✅' if models_ready else 'Ada model yang gagal dimuat ❌'}")
print("=" * 45 + "\n")


# ── Fungsi bantu ─────────────────────────────────────────────

def expand_to_square(x1, y1, x2, y2, img_w, img_h, pad=0.05):
    """Perluas bounding box menjadi persegi dengan padding."""
    cx   = (x1 + x2) / 2
    cy   = (y1 + y2) / 2
    sisi = max(x2 - x1, y2 - y1) * (1 + pad * 2)
    x1n  = max(0,     int(cx - sisi / 2))
    y1n  = max(0,     int(cy - sisi / 2))
    x2n  = min(img_w, int(cx + sisi / 2))
    y2n  = min(img_h, int(cy + sisi / 2))
    return x1n, y1n, x2n, y2n


def box_area(box):
    """Hitung luas bounding box deteksi YOLO."""
    x1, y1, x2, y2 = box.xyxy[0]
    return float((x2 - x1) * (y2 - y1))


def select_largest(boxes):
    """
    Pilih 1 gajah dari daftar deteksi.
    Kriteria utama : luas bounding box terbesar (gajah paling besar).
    Tiebreaker     : confidence tertinggi.
    """
    return max(boxes, key=lambda b: (box_area(b), float(b.conf[0])))


def snap_bcs(value):
    """Bulatkan nilai prediksi ke BCS terdekat yang valid."""
    return min(VALID_BCS, key=lambda v: abs(v - value))


def to_base64(img_rgb):
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    _, buf  = cv2.imencode('.jpg', img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return base64.b64encode(buf).decode('utf-8')


def mask_to_base64(mask_2d):
    mask_u8 = (mask_2d * 255).astype(np.uint8)
    _, buf  = cv2.imencode('.jpg', mask_u8, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return base64.b64encode(buf).decode('utf-8')

def save_outputs(img_rgb, crop384, mask_bin, masked_vis):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    def save_rgb(img, suffix):
        path = OUTPUT_DIR / f"{ts}{suffix}.jpg"
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(path), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return path

    def save_mask(mask_2d, suffix):
        path = OUTPUT_DIR / f"{ts}{suffix}.jpg"
        mask_u8 = (mask_2d * 255).astype(np.uint8)
        cv2.imwrite(str(path), mask_u8, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return path

    p_original  = save_rgb(img_rgb,    "")
    p_crop      = save_rgb(crop384,    "_crop")
    p_mask      = save_mask(mask_bin,  "_mask")
    p_masked    = save_rgb(masked_vis, "_segmented")

    print(f"[SAVED] {p_original.name} | {p_crop.name} | {p_mask.name} | {p_masked.name}")
    return ts

def clean_mask(mask_bin):
    mask_u8 = (mask_bin * 255).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_u8, connectivity=8
    )

    if num_labels <= 1:
        return mask_bin  # tidak ada komponen, kembalikan asli

    # Label 0 = background, cari blob terbesar selain background
    areas = stats[1:, cv2.CC_STAT_AREA]  # skip label 0
    largest_label = np.argmax(areas) + 1  # +1 karena skip label 0

    # Buat mask bersih hanya dari blob terbesar
    clean = (labels == largest_label).astype(np.float32)
    return clean

def cls_name(cls_id):
    """Kembalikan nama kelas COCO berdasarkan ID (0-indexed)."""
    if 0 <= cls_id < len(COCO_NAMES):
        return COCO_NAMES[cls_id]
    return f'objek tidak dikenal (class {cls_id})'


# ── Pipeline utama ───────────────────────────────────────────

def run_pipeline(img_rgb):
    H, W    = img_rgb.shape[:2]
    t_start = time.time()

    # ── Step 1: Deteksi dengan YOLO v7 (80 kelas COCO) ───────
    t1          = time.time()
    results     = yolo_model(img_rgb, conf=CONF_YOLO, verbose=False)
    all_boxes   = results[0].boxes
    t_yolo      = time.time() - t1

    elephant_boxes = [b for b in all_boxes if int(b.cls[0]) == ELEPHANT_CLS]
    other_boxes    = [b for b in all_boxes if int(b.cls[0]) != ELEPHANT_CLS]

    # ── JALUR 3: Tidak ada deteksi sama sekali ────────────────
    if len(all_boxes) == 0:
        return {
            'success' : False,
            'type'    : 'not_detected',
            'error'   : (
                'Tidak ada objek yang terdeteksi. '
                'Pastikan gambar memuat gajah dengan jelas dan pencahayaan cukup.'
            ),
        }

    # ── JALUR 2: Ada deteksi tapi bukan gajah ────────────────
    if len(elephant_boxes) == 0:
        detected_names = list({cls_name(int(b.cls[0])) for b in other_boxes})
        detected_str   = ', '.join(detected_names)
        return {
            'success'        : False,
            'type'           : 'non_elephant',
            'error'          : (
                f'Objek terdeteksi adalah {detected_str}, bukan gajah. '
                f'Pastikan gambar memuat gajah Sumatera.'
            ),
            'detected_labels': detected_names,
        }

    # ── JALUR 1: Gajah terdeteksi ─────────────────────────────
    # Pilih gajah terbesar (area), confidence sebagai tiebreaker
    best            = select_largest(elephant_boxes)
    conf            = float(best.conf[0])
    x1, y1, x2, y2 = map(int, best.xyxy[0])
    x1s, y1s, x2s, y2s = expand_to_square(x1, y1, x2, y2, W, H)

    crop    = img_rgb[y1s:y2s, x1s:x2s]
    crop384 = cv2.resize(crop, TARGET_SIZE, interpolation=cv2.INTER_LANCZOS4)

    # ── Step 2: Segmentasi tubuh dengan UNet ─────────────────
    t2         = time.time()
    inp        = np.expand_dims(crop384.astype(np.float32) / 255.0, axis=0)
    mask_raw   = unet_model.predict(inp, verbose=0)[0, :, :, 0]
    mask_bin   = (mask_raw >= UNET_THRESHOLD).astype(np.float32)
    mask_bin   = clean_mask(mask_bin)
    t_unet     = time.time() - t2

    crop_norm  = crop384.astype(np.float32) / 255.0
    masked     = crop_norm * mask_bin[:, :, np.newaxis]
    masked_vis = (masked * 255).astype(np.uint8)

    # ── Step 3: Prediksi BCS dengan EfficientNetV2m ──────────
    t3         = time.time()
    eff_input  = np.expand_dims(preprocess_input(masked * 255.0), axis=0)
    bcs_raw    = float(effnet_model.predict(eff_input, verbose=0)[0][0])
    bcs        = snap_bcs(bcs_raw)
    t_effnet   = time.time() - t3

    save_outputs(img_rgb, crop384, mask_bin, masked_vis)
    gc.collect()

    return {
        'success'      : True,
        'type'         : 'elephant',
        'bcs_raw'      : round(bcs_raw, 2),
        'bcs_rounded'  : bcs,
        'yolo_conf'    : round(conf, 3),
        'n_elephants'  : len(elephant_boxes),
        'mask_coverage': round(float(mask_bin.mean()) * 100, 1),
        'timing': {
            'yolo'  : round(t_yolo,  3),
            'unet'  : round(t_unet,  3),
            'effnet': round(t_effnet, 3),
            'total' : round(time.time() - t_start, 3),
        },
        'img_original': to_base64(img_rgb),
        'img_crop'    : to_base64(crop384),
        'img_mask'    : mask_to_base64(mask_bin),
        'img_masked'  : to_base64(masked_vis),
    }


# ── Routes ───────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html', models_ready=models_ready)


@app.route('/predict', methods=['POST'])
def predict():
    """Terima gambar, jalankan pipeline, kembalikan hasil JSON."""
    if not models_ready:
        return jsonify({'success': False, 'error': 'Model belum siap.'}), 503

    if 'image' not in request.files or request.files['image'].filename == '':
        return jsonify({'success': False, 'error': 'Tidak ada file gambar.'}), 400

    file = request.files['image']
    if Path(file.filename).suffix.lower() not in ALLOWED_EXT:
        return jsonify({
            'success': False,
            'error'  : 'Format tidak didukung. Gunakan JPG, PNG, atau WEBP.'
        }), 400

    try:
        file_bytes = np.frombuffer(file.read(), np.uint8)
        img_bgr    = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if img_bgr is None:
            return jsonify({'success': False, 'error': 'Gambar tidak bisa dibaca.'}), 400

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        return jsonify(run_pipeline(img_rgb))

    except Exception as e:
        return jsonify({'success': False, 'error': f'Error: {str(e)}'}), 500


@app.route('/status')
def status():
    """Cek status model yang sudah dimuat."""
    return jsonify({
        'models_ready': models_ready,
        'yolo'        : yolo_model   is not None,
        'unet'        : unet_model   is not None,
        'effnet'      : effnet_model is not None,
    })


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)
