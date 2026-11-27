"""Pipeline klasifikasi kematangan stroberi dari anotasi YOLO Segmentation.

Dataset input yang didukung:
  strawberry_dataset/images/<nama_gambar>.(jpg/png/...)
  strawberry_dataset/labels/<nama_gambar>.txt

Format setiap baris label yang didukung:
  class_id x1 y1 x2 y2 x3 y3 ...
Koordinat polygon biasanya dinormalisasi pada rentang 0..1.
Baris YOLO detection (class xc yc w h) juga didukung sebagai fallback.

Jalankan pertama kali dengan MODE='inspect' untuk memeriksa polygon dan preview.
Setelah preview benar, ubah MODE='run' untuk cropping, fitur HSV, dan SVM.
"""
from __future__ import annotations

import json
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ============================ PENGATURAN ============================
MODE = "inspect" # Mulai dari inspect. Ganti ke run setelah preview polygon diperiksa.

PROJECT_DIR = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_DIR / "strawberry_dataset"
IMAGES_DIR = DATASET_ROOT / "images"
LABELS_DIR = DATASET_ROOT / "labels"
OUTPUT_DIR = PROJECT_DIR / "hasil_stroberi"

# Mapping diverifikasi dari contoh crop yang dikirim:
# ID 0 = buah merah/matang; ID 1 = transisi/setengah matang; ID 2 = hijau-putih/belum matang.
CLASS_ID_TO_NAME: Dict[int, str] = {
    0: "fully_ripe",
    1: "semi_ripe",
    2: "unripe",
}

CLASS_ORDER = ["unripe", "semi_ripe", "fully_ripe"]
CLASS_DISPLAY = {
    "unripe": "Belum matang",
    "semi_ripe": "Setengah matang",
    "fully_ripe": "Matang",
}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
IMAGE_SIZE = 256
HIST_BINS = 16
TEST_SIZE = 0.20
RANDOM_STATE = 42
MIN_CROP_SIDE = 8
PREVIEW_PER_CLASS = 12

# ============================ PEMBACA DATA ============================
def collect_image_label_pairs() -> List[Tuple[Path, Path, Path]]:
    if not IMAGES_DIR.exists() or not LABELS_DIR.exists():
        raise FileNotFoundError(
            f"Folder images/labels tidak ditemukan. Pastikan struktur:\n"
            f"{DATASET_ROOT}\n  images/\n  labels/"
        )

    image_index: Dict[str, Path] = {}
    for img in IMAGES_DIR.rglob("*"):
        if img.is_file() and img.suffix.lower() in IMAGE_EXTS:
            key = img.relative_to(IMAGES_DIR).with_suffix("").as_posix().lower()
            image_index[key] = img
            image_index.setdefault(img.stem.lower(), img)

    pairs = []
    for lab in LABELS_DIR.rglob("*.txt"):
        rel = lab.relative_to(LABELS_DIR)
        key = rel.with_suffix("").as_posix().lower()
        img = image_index.get(key) or image_index.get(lab.stem.lower())
        if img is not None:
            pairs.append((img, lab, rel))
    return sorted(pairs, key=lambda item: str(item[2]).lower())


def parse_label_file(label_path: Path):
    """Kembalikan daftar objek: (class_id, kind, coords), plus error.

    kind='polygon': coords adalah array Nx2 titik (x,y).
    kind='bbox': coords adalah (xc,yc,w,h), untuk label 5 kolom.
    """
    objects = []
    errors = []
    try:
        lines = label_path.read_text(encoding="utf-8-sig").splitlines()
    except Exception as exc:
        return [], [f"gagal baca file: {exc}"]

    for line_no, line in enumerate(lines, 1):
        parts = line.split()
        if not parts:
            continue
        try:
            class_id_float = float(parts[0])
            class_id = int(class_id_float)
            if class_id_float != class_id:
                raise ValueError("class_id bukan bilangan bulat")
            vals = np.asarray([float(x) for x in parts[1:]], dtype=np.float64)
            if not np.all(np.isfinite(vals)):
                raise ValueError("koordinat tidak finite")

            # YOLO polygon: class + minimal 3 pasangan koordinat (6 nilai).
            if len(vals) >= 6 and len(vals) % 2 == 0:
                pts = vals.reshape(-1, 2)
                if len(pts) < 3:
                    raise ValueError("polygon kurang dari 3 titik")
                objects.append((class_id, "polygon", pts))
            # Fallback YOLO detection: class + xc yc width height.
            elif len(vals) == 4:
                objects.append((class_id, "bbox", vals))
            else:
                raise ValueError(
                    f"jumlah koordinat {len(vals)} tidak cocok: polygon perlu genap >=6, bbox perlu 4"
                )
        except Exception as exc:
            errors.append(f"baris {line_no}: {exc}")
    return objects, errors


def points_to_pixels(points: np.ndarray, width: int, height: int) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).copy()
    # YOLO segmentation memakai koordinat normalisasi 0..1.
    if np.nanmax(np.abs(pts)) <= 1.5:
        pts[:, 0] *= (width - 1)
        pts[:, 1] *= (height - 1)
    pts[:, 0] = np.clip(pts[:, 0], 0, width - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, height - 1)
    return np.rint(pts).astype(np.int32)


def bbox_to_points(box: np.ndarray, width: int, height: int) -> np.ndarray:
    xc, yc, bw, bh = map(float, box)
    if max(abs(xc), abs(yc), abs(bw), abs(bh)) <= 1.5:
        xc, bw = xc * width, bw * width
        yc, bh = yc * height, bh * height
    x1 = np.clip(xc - bw / 2, 0, width - 1)
    x2 = np.clip(xc + bw / 2, 0, width - 1)
    y1 = np.clip(yc - bh / 2, 0, height - 1)
    y2 = np.clip(yc + bh / 2, 0, height - 1)
    return np.rint([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]).astype(np.int32)


def object_crop_and_mask(image: np.ndarray, kind: str, coords: np.ndarray):
    """Crop objek dan mask-nya dari koordinat polygon/bbox."""
    h, w = image.shape[:2]
    if kind == "polygon":
        points = points_to_pixels(coords, w, h)
    else:
        points = bbox_to_points(coords, w, h)

    full_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(full_mask, [points.reshape(-1, 1, 2)], 255)
    x, y, cw, ch = cv2.boundingRect(points.reshape(-1, 1, 2))
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(w, x + cw), min(h, y + ch)
    if x2 - x1 < MIN_CROP_SIDE or y2 - y1 < MIN_CROP_SIDE:
        return None

    crop = image[y1:y2, x1:x2].copy()
    mask = full_mask[y1:y2, x1:x2].copy()
    if crop.size == 0 or np.count_nonzero(mask) < 10:
        return None

    crop_resized = cv2.resize(crop, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    mask_resized = cv2.resize(mask, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_NEAREST)
    mask_resized = np.where(mask_resized > 0, 255, 0).astype(np.uint8)
    return crop_resized, mask_resized, (x1, y1, x2, y2), points


def stable_id(relative_image: Path) -> str:
    digest = hashlib.sha1(relative_image.as_posix().encode("utf-8")).hexdigest()[:8]
    return f"{digest}_{relative_image.stem}"


def detect_native_split(relative_path: Path) -> Optional[str]:
    for part in [p.lower() for p in relative_path.parts]:
        if part in {"train", "training"}:
            return "train"
        if part in {"val", "valid", "validation"}:
            return "valid"
        if part in {"test", "testing"}:
            return "test"
    return None


def assign_splits(pairs):
    detected = {str(rel): detect_native_split(rel) for _, _, rel in pairs}
    known = [v for v in detected.values() if v is not None]
    if len(known) == len(pairs) and {"train", "test"}.issubset(set(known)):
        return detected

    keys, dominant = [], []
    for _, label_path, rel in pairs:
        objects, _ = parse_label_file(label_path)
        counts = Counter(obj[0] for obj in objects)
        keys.append(str(rel))
        dominant.append(counts.most_common(1)[0][0] if counts else -1)
    idx = np.arange(len(keys))
    stratify = dominant if len(set(dominant)) > 1 and min(Counter(dominant).values()) >= 2 else None
    try:
        train_idx, test_idx = train_test_split(
            idx, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=stratify
        )
    except ValueError:
        train_idx, test_idx = train_test_split(
            idx, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
    result = {keys[i]: "train" for i in train_idx}
    result.update({keys[i]: "test" for i in test_idx})
    return result

# ============================ VISUALISASI & INSPEKSI ============================
def make_contact_sheet(items, output_path: Path, title: str, cols: int = 4):
    if not items:
        return
    tile_w, tile_h = 260, 300
    rows = (len(items) + cols - 1) // cols
    sheet = np.full((rows * tile_h, cols * tile_w, 3), 245, dtype=np.uint8)
    for i, (img, label) in enumerate(items):
        r, c = divmod(i, cols)
        canvas = np.full((tile_h, tile_w, 3), 245, dtype=np.uint8)
        h, w = img.shape[:2]
        scale = min((tile_w - 16) / max(w, 1), (tile_h - 48) / max(h, 1))
        resized = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))))
        yy = 32 + (tile_h - 40 - resized.shape[0]) // 2
        xx = (tile_w - resized.shape[1]) // 2
        canvas[yy:yy+resized.shape[0], xx:xx+resized.shape[1]] = resized
        cv2.putText(canvas, label[:35], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20,20,20), 1, cv2.LINE_AA)
        sheet[r*tile_h:(r+1)*tile_h, c*tile_w:(c+1)*tile_w] = canvas
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), sheet)


def inspect_dataset():
    pairs = collect_image_label_pairs()
    if not pairs:
        raise RuntimeError("Pasangan gambar-label tidak ditemukan.")
    class_counts = Counter()
    kind_counts = Counter()
    bad = []
    previews = defaultdict(list)
    total = 0
    valid_images = 0

    for image_path, label_path, rel in pairs:
        image = cv2.imread(str(image_path))
        if image is None:
            bad.append(f"Gambar gagal dibaca: {image_path}")
            continue
        valid_images += 1
        objects, errors = parse_label_file(label_path)
        bad.extend([f"{label_path}: {e}" for e in errors])
        for idx, (class_id, kind, coords) in enumerate(objects):
            class_counts[class_id] += 1
            kind_counts[kind] += 1
            total += 1
            if class_id not in CLASS_ID_TO_NAME:
                continue
            if len(previews[class_id]) >= PREVIEW_PER_CLASS:
                continue
            result = object_crop_and_mask(image, kind, coords)
            if result is None:
                continue
            crop, mask, bbox, points = result
            masked = cv2.bitwise_and(crop, crop, mask=mask)
            previews[class_id].append((masked, f"ID {class_id} | {CLASS_DISPLAY[CLASS_ID_TO_NAME[class_id]]}"))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    preview_dir = OUTPUT_DIR / "preview_polygon"
    preview_dir.mkdir(parents=True, exist_ok=True)
    report = [
        "INSPEKSI YOLO POLYGON / SEGMENTATION STROBERI",
        "================================================",
        f"Gambar ditemukan : {len(list(IMAGES_DIR.rglob('*')))} file/folder termasuk subfolder",
        f"Pasangan gambar-label : {len(pairs)}",
        f"Gambar berhasil dibaca : {valid_images}",
        f"Total objek polygon/bbox terbaca : {total}",
        f"Jenis anotasi : {dict(kind_counts)}",
        "",
        "DISTRIBUSI KELAS BERDASARKAN ID:",
    ]
    for class_id, count in sorted(class_counts.items()):
        name = CLASS_ID_TO_NAME.get(class_id, "mapping belum disetel")
        display = CLASS_DISPLAY.get(name, name)
        report.append(f"ID {class_id}: {count} objek -> {display}")
    report += [
        "",
        "Mapping yang dipakai berdasarkan preview crop yang dikirim:",
        "ID 0 = fully_ripe / Matang",
        "ID 1 = semi_ripe / Setengah matang",
        "ID 2 = unripe / Belum matang",
        "",
        "Catatan: pada file label yang diberikan, setiap baris memiliki banyak pasangan x,y sehingga dibaca sebagai polygon, bukan bbox YOLO 5 kolom.",
    ]
    if bad:
        report += ["", "PERINGATAN / BARIS BERMASALAH (maks. 50):"]
        report += bad[:50]

    for class_id, items in previews.items():
        class_name = CLASS_ID_TO_NAME[class_id]
        out = preview_dir / f"ID_{class_id}_{class_name}.jpg"
        make_contact_sheet(items, out, f"Preview ID {class_id}")
        report.append(f"Preview ID {class_id}: {out}")

    text = "\n".join(report)
    (OUTPUT_DIR / "dataset_audit_polygon.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"\nPreview polygon disimpan di: {preview_dir}")
    print("Buka gambar preview dan periksa apakah mask hanya menutupi buah stroberi.")

# ============================ EKSTRAKSI FITUR HSV ============================
def extract_hsv_features(image_bgr: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    features: Dict[str, float] = {}
    valid_mask = np.where(mask > 0, 255, 0).astype(np.uint8)
    ranges = [(0, 180), (0, 256), (0, 256)]
    for channel, (low, high), prefix in zip([0, 1, 2], ranges, ["H", "S", "V"]):
        hist = cv2.calcHist([hsv], [channel], valid_mask, [HIST_BINS], [low, high])
        hist = cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1).flatten()
        for i, value in enumerate(hist):
            features[f"{prefix}_{i:02d}"] = float(value)

    valid = valid_mask > 0
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    red = (((h_ch <= 10) | (h_ch >= 170)) & (s_ch >= 60) & (v_ch >= 50) & valid)
    features["red_ratio"] = float(np.count_nonzero(red) / max(np.count_nonzero(valid), 1))
    return features


def save_preview_triptych(crop, mask, out_path):
    masked = cv2.bitwise_and(crop, crop, mask=mask)
    mask_rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    panel = np.hstack([crop, mask_rgb, masked])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), panel)


def create_crops_and_features() -> pd.DataFrame:
    pairs = collect_image_label_pairs()
    if not pairs:
        raise RuntimeError("Tidak ditemukan pasangan gambar-label.")
    split_map = assign_splits(pairs)
    records, skipped = [], []
    preview_counts = Counter()

    for image_path, label_path, rel in pairs:
        image = cv2.imread(str(image_path))
        if image is None:
            skipped.append(f"Gambar gagal dibaca: {image_path}")
            continue
        objects, errors = parse_label_file(label_path)
        skipped.extend([f"{label_path}: {e}" for e in errors])
        split = split_map.get(str(rel), "train")
        source_id = stable_id(rel)

        for obj_idx, (class_id, kind, coords) in enumerate(objects):
            class_name = CLASS_ID_TO_NAME.get(class_id)
            if class_name is None:
                skipped.append(f"ID kelas {class_id} tidak dikenal: {label_path}")
                continue
            result = object_crop_and_mask(image, kind, coords)
            if result is None:
                skipped.append(f"Objek crop terlalu kecil/invalid: {label_path}, objek {obj_idx}")
                continue
            crop, mask, bbox, points = result
            obj_name = f"{source_id}_obj{obj_idx:02d}"

            crop_path = OUTPUT_DIR / "crops" / split / class_name / f"{obj_name}.jpg"
            mask_path = OUTPUT_DIR / "masks" / split / class_name / f"{obj_name}.png"
            crop_path.parent.mkdir(parents=True, exist_ok=True)
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(crop_path), crop)
            cv2.imwrite(str(mask_path), mask)

            features = extract_hsv_features(crop, mask)
            records.append({
                **features,
                "class_name": class_name,
                "class_display": CLASS_DISPLAY[class_name],
                "class_id_original": class_id,
                "source_image": str(rel),
                "source_id": source_id,
                "split": split,
                "crop_path": str(crop_path.relative_to(PROJECT_DIR)),
                "mask_path": str(mask_path.relative_to(PROJECT_DIR)),
                "bbox_x1": bbox[0], "bbox_y1": bbox[1],
                "bbox_x2": bbox[2], "bbox_y2": bbox[3],
                "annotation_type": kind,
            })

            if preview_counts[class_id] < PREVIEW_PER_CLASS:
                preview_path = OUTPUT_DIR / "preview_mask" / f"ID_{class_id}" / f"{obj_name}.jpg"
                save_preview_triptych(crop, mask, preview_path)
                preview_counts[class_id] += 1

    if not records:
        raise RuntimeError("Tidak ada objek berhasil diproses. Periksa format polygon dan mapping kelas.")

    df = pd.DataFrame(records)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_DIR / "fitur_hsv_49.csv", index=False, encoding="utf-8-sig")
    df.drop(columns=["crop_path", "mask_path"], errors="ignore").to_csv(
        OUTPUT_DIR / "metadata_citra.csv", index=False, encoding="utf-8-sig"
    )
    (OUTPUT_DIR / "catatan_cropping.txt").write_text(
        f"Objek berhasil diproses: {len(df)}\nObjek dilewati: {len(skipped)}\n\n" +
        "\n".join(skipped[:500]), encoding="utf-8"
    )

    print("\nDISTRIBUSI DATA HASIL CROPPING:")
    print(df.groupby(["split", "class_display"]).size().unstack(fill_value=0))
    print(f"\nFitur HSV tersimpan: {OUTPUT_DIR / 'fitur_hsv_49.csv'}")
    print(f"Preview mask tersimpan: {OUTPUT_DIR / 'preview_mask'}")
    print(f"Catatan objek dilewati: {OUTPUT_DIR / 'catatan_cropping.txt'}")
    return df

# ============================ TRAINING & EVALUASI ============================
def train_and_evaluate(df: pd.DataFrame) -> None:
    feature_cols = [f"{c}_{i:02d}" for c in ["H", "S", "V"] for i in range(HIST_BINS)] + ["red_ratio"]
    dev_df = df[df["split"] == "train"].copy()
    test_df = df[df["split"] == "test"].copy()
    if dev_df.empty or test_df.empty:
        raise RuntimeError("Data train/test kosong. Periksa pembagian data.")

    X_train = dev_df[feature_cols].to_numpy(dtype=np.float32)
    y_train = dev_df["class_name"].to_numpy()
    groups = dev_df["source_id"].to_numpy()
    X_test = test_df[feature_cols].to_numpy(dtype=np.float32)
    y_test = test_df["class_name"].to_numpy()

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(kernel="rbf", class_weight="balanced")),
    ])
    param_grid = {
        "svc__C": [0.1, 1, 10, 100],
        "svc__gamma": ["scale", 0.001, 0.01, 0.1],
    }

    group_counts = dev_df.groupby("class_name")["source_id"].nunique()
    min_groups = int(group_counts.reindex(CLASS_ORDER, fill_value=0).min())
    best_params = {"svc__C": 1, "svc__gamma": "scale"}
    best_cv_score = None
    model = pipeline.set_params(**best_params)

    if min_groups >= 2 and len(np.unique(groups)) >= 3:
        n_splits = min(5, min_groups)
        try:
            cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
            search = GridSearchCV(
                pipeline, param_grid, scoring="f1_macro", cv=cv,
                n_jobs=-1, verbose=1, refit=True,
            )
            search.fit(X_train, y_train, groups=groups)
            model = search.best_estimator_
            best_params = search.best_params_
            best_cv_score = float(search.best_score_)
        except Exception as exc:
            print(f"Grid search gagal, memakai parameter awal. Detail: {exc}")
            model.fit(X_train, y_train)
    else:
        print("Peringatan: grup per kelas kurang untuk StratifiedGroupKFold; memakai parameter awal.")
        model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    labels = CLASS_ORDER
    cm = confusion_matrix(y_test, predictions, labels=labels)
    report = classification_report(
        y_test, predictions, labels=labels,
        target_names=[CLASS_DISPLAY[x] for x in labels],
        zero_division=0, digits=4,
    )
    acc = float(accuracy_score(y_test, predictions))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predictions, labels=labels, average="macro", zero_division=0
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, OUTPUT_DIR / "model_svm_hsv.joblib")
    pred_df = test_df[["source_image", "class_name", "class_display", "crop_path"]].copy()
    pred_df["predicted_class"] = predictions
    pred_df["predicted_display"] = [CLASS_DISPLAY.get(x, x) for x in predictions]
    pred_df["correct"] = pred_df["class_name"].to_numpy() == predictions
    pred_df.to_csv(OUTPUT_DIR / "prediksi_data_test.csv", index=False, encoding="utf-8-sig")
    (OUTPUT_DIR / "classification_report.txt").write_text(report, encoding="utf-8")

    metrics = {
        "jumlah_objek_total": int(len(df)),
        "jumlah_data_train": int(len(dev_df)),
        "jumlah_data_test": int(len(test_df)),
        "fitur_per_objek": len(feature_cols),
        "parameter_terbaik": best_params,
        "best_cv_f1_macro": best_cv_score,
        "test_accuracy": acc,
        "test_precision_macro": float(precision),
        "test_recall_macro": float(recall),
        "test_f1_macro": float(f1),
        "class_order": labels,
        "class_counts_total": df["class_name"].value_counts().to_dict(),
        "class_counts_test": test_df["class_name"].value_counts().to_dict(),
    }
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), [CLASS_DISPLAY[x] for x in labels], rotation=20, ha="right")
    ax.set_yticks(range(3), [CLASS_DISPLAY[x] for x in labels])
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Label sebenarnya")
    ax.set_title("Confusion Matrix – HSV + SVM")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=200)
    plt.close(fig)

    print("\n=== HASIL EVALUASI DATA TEST ===")
    print(report)
    print(json.dumps(metrics, indent=2))
    print(f"Semua hasil tersimpan di: {OUTPUT_DIR}")


def main():
    print("====================================================")
    print("PIPELINE STROBERI – YOLO POLYGON + HSV + SVM")
    print("====================================================")
    print(f"Dataset: {DATASET_ROOT}")
    print(f"Mode: {MODE}")
    if MODE.lower() == "inspect":
        inspect_dataset()
        print("\nMODE INSPECT selesai. Periksa preview_polygon sebelum mengubah MODE='run'.")
    elif MODE.lower() == "run":
        df = create_crops_and_features()
        print("\nPERIKSA folder preview_mask terlebih dahulu sebelum menerima hasil model.")
        train_and_evaluate(df)
    else:
        raise ValueError("MODE harus 'inspect' atau 'run'.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}")
        print("Periksa path dataset, format anotasi polygon, dan mapping class ID.")
        sys.exit(1)
