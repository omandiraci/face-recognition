# Yuz Tanima Uygulamasi

## Kurulum
```bash
git clone https://github.com/omandiraci/face-recognition.git
cd face-recognition
python3 -m venv .venv
source .venv/bin/activate
pip install facenet-pytorch opencv-python pillow numpy
```

## Calistirma
```bash
python face_recognition_app.py
```

## Kullanim
- Ilk calistirmada `r` tusuna basarak yuzunuzu kaydedin
- Kayitli kisi tanininca yesil cerceve + "Hos geldin" mesaji
- Taninmayan kisi icin ekran kirmizi olur
- `r` = Yeni yuz kaydet
- `q` = Cikis
