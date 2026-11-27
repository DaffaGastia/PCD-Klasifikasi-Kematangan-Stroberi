"""Buat preview crop untuk memverifikasi ID kelas YOLO tanpa menebak mapping.

Letakkan file ini sejajar dengan folder strawberry_dataset, lalu jalankan:
    python cek_mapping_kelas.py
Hasil:
    hasil_stroberi/cek_mapping_id/ID_0.jpg, ID_1.jpg, ID_2.jpg
"""
from pathlib import Path
import random
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
IMAGES = ROOT / "strawberry_dataset" / "images"
LABELS = ROOT / "strawberry_dataset" / "labels"
OUT = ROOT / "hasil_stroberi" / "cek_mapping_id"
SAMPLES_PER_ID = 12
SEED = 42
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def yolo_box_to_xyxy(xc, yc, bw, bh, w, h):
    # Dataset YOLO menggunakan koordinat ternormalisasi.
    if max(abs(xc), abs(yc), abs(bw), abs(bh)) <= 1.5:
        xc, bw = xc * w, bw * w
        yc, bh = yc * h, bh * h
    x1 = max(0, int(round(xc - bw / 2)))
    y1 = max(0, int(round(yc - bh / 2)))
    x2 = min(w, int(round(xc + bw / 2)))
    y2 = min(h, int(round(yc + bh / 2)))
    return x1, y1, x2, y2


def make_tile(crop, title, tile_w=220, tile_h=210):
    canvas = np.full((tile_h, tile_w, 3), 245, dtype=np.uint8)
    if crop is not None and crop.size:
        ch, cw = crop.shape[:2]
        max_w, max_h = tile_w - 12, tile_h - 42
        scale = min(max_w / max(cw, 1), max_h / max(ch, 1))
        nw, nh = max(1, int(cw * scale)), max(1, int(ch * scale))
        resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
        x = (tile_w - nw) // 2
        y = 4 + (max_h - nh) // 2
        canvas[y:y+nh, x:x+nw] = resized
    cv2.putText(canvas, title, (7, tile_h - 12), cv2.FONT_HERSHEY_SIMPLEX,
                0.48, (20, 20, 20), 1, cv2.LINE_AA)
    return canvas


def main():
    if not IMAGES.exists() or not LABELS.exists():
        raise FileNotFoundError(
            f"Folder images/labels tidak ditemukan. Pastikan ada di: {ROOT / 'strawberry_dataset'}"
        )

    image_map = {}
    for p in IMAGES.rglob('*'):
        if p.is_file() and p.suffix.lower() in EXTS:
            image_map[p.stem.lower()] = p

    by_id = {}
    unmatched = 0
    bad = 0
    for label_path in LABELS.rglob('*.txt'):
        image_path = image_map.get(label_path.stem.lower())
        if image_path is None:
            unmatched += 1
            continue
        image = cv2.imread(str(image_path))
        if image is None:
            bad += 1
            continue
        h, w = image.shape[:2]
        try:
            lines = label_path.read_text(encoding='utf-8-sig').splitlines()
        except Exception:
            bad += 1
            continue
        for line in lines:
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                class_id = int(float(parts[0]))
                xc, yc, bw, bh = map(float, parts[1:5])
            except ValueError:
                continue
            x1, y1, x2, y2 = yolo_box_to_xyxy(xc, yc, bw, bh, w, h)
            if x2 - x1 < 8 or y2 - y1 < 8:
                continue
            crop = image[y1:y2, x1:x2].copy()
            if crop.size:
                by_id.setdefault(class_id, []).append((str(image_path.name), crop))

    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    print('Jumlah contoh crop per ID:')
    for class_id in sorted(by_id):
        samples = by_id[class_id]
        rng.shuffle(samples)
        chosen = samples[:SAMPLES_PER_ID]
        tiles = [make_tile(crop, f'ID {class_id} | sampel {i+1}')
                 for i, (_, crop) in enumerate(chosen)]
        if not tiles:
            continue
        cols = 3
        rows = (len(tiles) + cols - 1) // cols
        blank = np.full((rows * 210, cols * 220, 3), 230, dtype=np.uint8)
        for i, tile in enumerate(tiles):
            r, c = divmod(i, cols)
            blank[r*210:(r+1)*210, c*220:(c+1)*220] = tile
        target = OUT / f'ID_{class_id}.jpg'
        cv2.imwrite(str(target), blank)
        print(f'  ID {class_id}: {len(samples)} objek tersedia; preview {target}')

    print(f'Label tanpa pasangan gambar: {unmatched}')
    print(f'Gambar/label gagal dibaca: {bad}')
    print(f'\nBuka folder ini: {OUT}')
    print('Lihat apakah crop ID 0, 1, dan 2 masing-masing menunjukkan kelas kematangan yang berbeda.')


if __name__ == '__main__':
    main()
