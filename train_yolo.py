from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
DATASET_YAML = BASE_DIR / "AcneDataset" / "data.yaml"

BASE_CHECKPOINT = "yolo26n.pt"
IMG_SIZE = 640
EPOCHS = 100
PATIENCE = 20

PROJECT_DIR = str(BASE_DIR / "acneruns")
RUN_NAME = "yolo_deteksi_jerawat_v2"


def main():
    if not DATASET_YAML.exists():
        raise FileNotFoundError(
            f"'{DATASET_YAML}' tidak ditemukan. Pastikan folder 'AcneDataset/' "
            "berada di samping file ini."
        )

    print(f"Memuat checkpoint dasar: {BASE_CHECKPOINT}")
    model = YOLO(BASE_CHECKPOINT)

    print("Mulai training...")
    results = model.train(
        data=str(DATASET_YAML),
        imgsz=IMG_SIZE,
        epochs=EPOCHS,
        patience=PATIENCE,
        batch=16,           # Aman dan optimal untuk GPU RTX 3050 6GB VRAM
        project=PROJECT_DIR,
        name=RUN_NAME,
        workers=2,          # Mencegah error pagefile 1455 di Windows
        cache=False,        # Mencegah lonjakan RAM saat memuat ribuan gambar
        scale=0.6,          # Simulasi zoom-in / zoom-out hingga ±60% agar foto close-up dikenali
        translate=0.1,      # Pergeseran posisi objek ringan (10%)
        degrees=15.0,       # Rotasi alami maksimal ±15° (menggantikan 180° yang ekstrem)
        flipud=0.0,         # Matikan flip vertikal agar struktur anatomi wajah tetap natural
        fliplr=0.5,         # Flip horizontal 50% (simetri wajah kiri-kanan)
        hsv_h=0.01,         # Batasi pergeseran hue agar warna kulit/peradangan tetap akurat
        hsv_s=0.4,          # Variasi saturasi pencahayaan wajar
        hsv_v=0.4,          # Variasi kecerahan ruangan/luar ruang
        mosaic=0.0,         # Dimatikan karena 1 kotak = 1 gambar penuh (mosaic mengaburkan konteks penuh)
        mixup=0.0,          # Dimatikan agar tekstur kulit tidak saling bertumpuk
    )

    save_dir = Path(results.save_dir)
    best_weights = save_dir / "weights" / "best.pt"

    print("\nTraining selesai.")
    print(f"Bobot terbaik tersimpan di : {best_weights}")
    print(f"Grafik & metrik lengkap di : {save_dir}")

    if (DATASET_YAML.parent / "test").exists():
        print("\nMengevaluasi bobot terbaik pada data test...")
        best_model = YOLO(str(best_weights))
        metrics = best_model.val(data=str(DATASET_YAML), split="test", workers=2)
        print(f"mAP50 (test)    : {metrics.box.map50:.4f}")
        print(f"mAP50-95 (test) : {metrics.box.map:.4f}")
    else:
        print("\n(Tidak ada folder 'test/' di dataset -- lewati evaluasi test terpisah.)")

    print(f"\nSelesai. Salin '{best_weights}' ke folder 'models/best.pt' pada aplikasi web.")


if __name__ == "__main__":
    main()