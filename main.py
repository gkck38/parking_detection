"""Akıllı Otopark - komut satırı giriş noktası."""
import argparse
import os
import sys
import warnings

import config


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def parse_args():
    parser = argparse.ArgumentParser(description="Video üzerinden araç takibi, plaka okuma ve renk tespiti.")
    parser.add_argument("--video", default=config.VIDEO_PATH, help="Girdi video dosyası")
    parser.add_argument("--output", default=config.OUTPUT_VIDEO_PATH, help="Çıktı video dosyası")
    parser.add_argument("--camera-id", default="KAMERA_1", help="Loglarda görünecek kamera kimliği")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default=config.DEVICE,
                        help="Çıkarım cihazı (varsayılan: auto)")
    parser.add_argument("--no-display", action="store_true", help="Pencere açmadan çalıştır")
    parser.add_argument("--no-save", action="store_true", help="Çıktı videosunu kaydetme")
    parser.add_argument("--debug-ocr", action="store_true", help="OCR aday loglarını göster")
    return parser.parse_args()


def main() -> int:
    # Windows konsolunda Türkçe karakterlerin bozulmaması için
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    # PyTorch / supervision kütüphane uyarılarını gizle
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    args = parse_args()
    if args.debug_ocr:
        config.DEBUG_OCR = True

    if not os.path.isfile(config.MODEL_PATH):
        print(f"HATA: Model bulunamadı: {config.MODEL_PATH}")
        return 1
    if not os.path.isfile(args.video):
        print(f"HATA: Video bulunamadı: {args.video}")
        return 1

    save_video = not args.no_save
    if save_video:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    device = resolve_device(args.device)
    print(f"--- Akıllı Otopark Sistemi | cihaz: {device} | video: {args.video} ---")

    from video_app import SmartParkingApp  # Ağır bağımlılıklar argümanlar doğrulandıktan sonra yüklenir

    try:
        app = SmartParkingApp(
            camera_id=args.camera_id, video_path=args.video, device=device,
            display=not args.no_display, save_video=save_video, output_path=args.output,
        )
        app.run()
    except KeyboardInterrupt:
        print("\nSistem kullanıcı tarafından durduruldu.")
    except RuntimeError as exc:
        print(f"HATA: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
