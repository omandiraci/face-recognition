import cv2
import numpy as np
import os
import pickle
from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image, ImageDraw, ImageFont

# Ayarlar
DATA_DIR = os.path.join(os.path.dirname(__file__), "faces")
DB_PATH = os.path.join(DATA_DIR, "face_db.pkl")
THRESHOLD = 0.85  # Benzerlik esigi
os.makedirs(DATA_DIR, exist_ok=True)

# Model yukle
mtcnn = MTCNN(keep_all=True, min_face_size=60)
resnet = InceptionResnetV1(pretrained='vggface2').eval()


def load_db():
    if os.path.exists(DB_PATH):
        with open(DB_PATH, "rb") as f:
            return pickle.load(f)
    return {}


def save_db(db):
    with open(DB_PATH, "wb") as f:
        pickle.dump(db, f)


def get_embedding(face_img):
    """PIL Image -> embedding vektoru"""
    face_tensor = mtcnn(face_img)
    if face_tensor is None:
        return None
    return resnet(face_tensor[0].unsqueeze(0)).detach().numpy().flatten()


def recognize(embedding, db):
    """Embedding'i DB'deki yuzlerle karsilastir"""
    best_name, best_dist = None, THRESHOLD
    for name, embs in db.items():
        for emb in embs:
            dist = np.linalg.norm(embedding - emb)
            if dist < best_dist:
                best_dist = dist
                best_name = name
    return best_name, best_dist


def register_face(frame, db):
    """Yeni yuz kaydet - OpenCV penceresi uzerinden isim girisi"""
    name = ""
    while True:
        display = frame.copy()
        display = put_text_turkish(display, "İsim girin (Enter=Kaydet, Esc=İptal):", (10, 30), 0.7, (255, 255, 255))
        display = put_text_turkish(display, name + "|", (10, 70), 1.0, (0, 255, 0))
        cv2.imshow("Yuz Tanima", display)
        key = cv2.waitKey(0) & 0xFF
        if key == 27:  # Esc
            return
        elif key == 13 or key == 10:  # Enter
            break
        elif key == 8 or key == 127:  # Backspace
            name = name[:-1]
        elif 32 <= key < 127:
            name += chr(key)
    if not name:
        return
    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    emb = get_embedding(pil_img)
    if emb is None:
        print("Yüz bulunamadı!")
        return
    db.setdefault(name, []).append(emb)
    save_db(db)
    print(f"'{name}' kaydedildi!")


def put_text_turkish(frame, text, pos, font_scale=0.7, color=(255,255,255), thickness=2):
    """PIL ile Turkce karakter destekli yazi yaz"""
    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    font_size = int(font_scale * 30)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", font_size)
    except:
        font = ImageFont.load_default()
    rgb_color = (color[2], color[1], color[0])
    draw.text(pos, text, font=font, fill=rgb_color)
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def main():
    db = load_db()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Kamera acilamadi!")
        return

    cv2.namedWindow("Yuz Tanima", cv2.WINDOW_NORMAL)
    print("Kamera aciliyor...")
    print("  'r' = Yeni yuz kaydet")
    print("  'q' = Cikis")

    frame_count = 0
    cached_results = []
    welcome_shown = {}

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        overlay = frame.copy()
        has_unknown = False

        if frame_count % 5 == 0:
            pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            boxes, _ = mtcnn.detect(pil_img)
            cached_results = []

            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = [int(b) for b in box]
                    # Yuz bolgesini kes
                    face_crop = pil_img.crop((max(0, x1), max(0, y1), x2, y2))
                    emb = get_embedding(face_crop)
                    if emb is not None:
                        name, dist = recognize(emb, db)
                        cached_results.append((x1, y1, x2, y2, name, dist))
                    else:
                        cached_results.append((x1, y1, x2, y2, None, 0))

        for (x1, y1, x2, y2, name, dist) in cached_results:
            if name:
                # Tanındı - yeşil çerçeve
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
                overlay = put_text_turkish(overlay, name, (x1, y1 - 25), 0.7, (0, 255, 0))
                # Hoş geldin mesajı (ilk tanıma)
                if name not in welcome_shown:
                    welcome_shown[name] = 120
                if welcome_shown.get(name, 0) > 0:
                    msg = f"Hoş geldin {name}!"
                    cx = frame.shape[1] // 4
                    overlay = put_text_turkish(overlay, msg, (cx, 30), 1.2, (0, 255, 0))
                    welcome_shown[name] -= 1
            else:
                # Tanınmadı - kırmızı
                has_unknown = True
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), 2)
                overlay = put_text_turkish(overlay, "Bilinmeyen", (x1, y1 - 25), 0.7, (0, 0, 255))

        # Bilinmeyen kişi varsa ekranı kırmızıya boya
        if has_unknown:
            red_overlay = np.full_like(overlay, (0, 0, 255), dtype=np.uint8)
            overlay = cv2.addWeighted(overlay, 0.7, red_overlay, 0.3, 0)
            overlay = put_text_turkish(overlay, "BİLİNMEYEN KİŞİ! 'r' ile kaydet", (10, frame.shape[0] - 30), 0.7, (255, 255, 255))

        cv2.imshow("Yuz Tanima", overlay)
        frame_count += 1

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            register_face(frame, db)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
