from pathlib import Path
import random
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
IMG_DIR = ROOT / 'strawberry_dataset' / 'images'
LAB_DIR = ROOT / 'strawberry_dataset' / 'labels'
OUT_DIR = ROOT / 'hasil_stroberi' / 'diagnosa_bbox'
EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}
SAMPLES = 8
SEED = 42

COLORS = [(0, 0, 255), (0, 200, 255), (0, 200, 0), (255, 0, 0), (255, 0, 255)]

def make_box_yolo(vals, w, h):
    xc, yc, bw, bh = vals
    # YOLO normalized: center-x, center-y, width, height
    if max(abs(xc), abs(yc), abs(bw), abs(bh)) <= 1.5:
        xc, bw = xc * w, bw * w
        yc, bh = yc * h, bh * h
    x1 = int(round(xc - bw / 2)); x2 = int(round(xc + bw / 2))
    y1 = int(round(yc - bh / 2)); y2 = int(round(yc + bh / 2))
    return max(0, x1), max(0, y1), min(w - 1, x2), min(h - 1, y2)

def make_box_xyxy(vals, w, h):
    x1, y1, x2, y2 = vals
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.5:
        x1, x2 = x1 * w, x2 * w
        y1, y2 = y1 * h, y2 * h
    return max(0, int(round(x1))), max(0, int(round(y1))), min(w - 1, int(round(x2))), min(h - 1, int(round(y2)))

def draw_boxes(img, rows, mode):
    canvas = img.copy()
    h, w = canvas.shape[:2]
    for class_id, vals in rows:
        box = make_box_yolo(vals, w, h) if mode == 'YOLO_xywh' else make_box_xyxy(vals, w, h)
        x1, y1, x2, y2 = box
        if x2 <= x1 or y2 <= y1:
            continue
        color = COLORS[class_id % len(COLORS)]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, max(2, int(round(min(w, h) / 350))))
        cv2.putText(canvas, f'ID {class_id}', (x1, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.45, min(w, h) / 1100), color, 2, cv2.LINE_AA)
    return canvas

def fit_tile(img, title, tw=640, th=430):
    canvas = np.full((th, tw, 3), 245, np.uint8)
    h, w = img.shape[:2]
    scale = min((tw - 12) / w, (th - 48) / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    x = (tw - nw) // 2
    y = 36 + (th - 48 - nh) // 2
    canvas[y:y+nh, x:x+nw] = resized
    cv2.putText(canvas, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20,20,20), 2, cv2.LINE_AA)
    return canvas

def main():
    if not IMG_DIR.exists() or not LAB_DIR.exists():
        raise FileNotFoundError(f'Folder images/labels tidak ditemukan di {ROOT / "strawberry_dataset"}')
    image_map = {p.stem.lower(): p for p in IMG_DIR.rglob('*') if p.is_file() and p.suffix.lower() in EXTS}
    pairs = []
    for label in LAB_DIR.rglob('*.txt'):
        img_path = image_map.get(label.stem.lower())
        if img_path:
            try:
                rows = []
                for line in label.read_text(encoding='utf-8-sig').splitlines():
                    p = line.split()
                    if len(p) < 5: continue
                    cid = int(float(p[0])); vals = tuple(map(float, p[1:5]))
                    if all(np.isfinite(vals)):
                        rows.append((cid, vals))
                if rows:
                    pairs.append((img_path, label, rows))
            except Exception:
                pass
    if not pairs:
        raise RuntimeError('Tidak ada pasangan gambar-label berisi anotasi yang dapat dibaca.')
    rng = random.Random(SEED)
    rng.shuffle(pairs)
    chosen = pairs[:SAMPLES]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    yolo_tiles, xyxy_tiles = [], []
    info = []
    for i, (img_path, label_path, rows) in enumerate(chosen, 1):
        img = cv2.imread(str(img_path))
        if img is None: continue
        yolo_img = draw_boxes(img, rows, 'YOLO_xywh')
        xyxy_img = draw_boxes(img, rows, 'normalized_xyxy')
        yolo_tiles.append(fit_tile(yolo_img, f'{i}. YOLO x_center y_center width height | {img_path.name}'))
        xyxy_tiles.append(fit_tile(xyxy_img, f'{i}. XYXY x1 y1 x2 y2 | {img_path.name}'))
        info.append(f'{img_path.name}\nLabel: {label_path.name}\nJumlah anotasi: {len(rows)}\nContoh: {rows[:5]}\n')
    def save_sheet(tiles, path):
        cols = 2
        rows = (len(tiles) + cols - 1) // cols
        sheet = np.full((rows * 430, cols * 640, 3), 230, np.uint8)
        for idx, tile in enumerate(tiles):
            r, c = divmod(idx, cols)
            sheet[r*430:(r+1)*430, c*640:(c+1)*640] = tile
        cv2.imwrite(str(path), sheet)
    save_sheet(yolo_tiles, OUT_DIR / 'overlay_yolo_xywh.jpg')
    save_sheet(xyxy_tiles, OUT_DIR / 'overlay_xyxy.jpg')
    (OUT_DIR / 'diagnosa.txt').write_text('\n'.join(info), encoding='utf-8')
    print('Diagnosa anotasi selesai.')
    print(f'Pasangan gambar-label beranotasi: {len(pairs)}')
    print(f'Contoh yang divisualisasikan: {len(yolo_tiles)}')
    print(f'Overlay format YOLO: {OUT_DIR / "overlay_yolo_xywh.jpg"}')
    print(f'Overlay alternatif XYXY: {OUT_DIR / "overlay_xyxy.jpg"}')
    print(f'Detail label: {OUT_DIR / "diagnosa.txt"}')
    print('\nBandingkan kedua gambar: kotak yang benar harus mengelilingi buah stroberi secara rapat, bukan daun/tanaman/area kosong.')

if __name__ == '__main__':
    main()
