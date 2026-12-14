"""
Steg 6 — YOLO-deteksjon i USB-bildet → posisjon i Framos-bildet.

Kjører YOLOv8n på USB-strømmen, tar bunnpunktet av hver bounding box
(bilen står PÅ bakken — derfor treffer bunnpunktet bakkeplanet homografien
gjelder), og tegner posisjonen inn i Framos-bildet.

Første kjøring laster ned yolov8n.pt (ca 6 MB) — krever internettilgang.

Bruk:  python3 scripts/06_yolo_track.py [--conf 0.35] [--classes 2,3,5,7]
       (standard klasser: bil, motorsykkel, buss, lastebil)
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cams import open_usb_pair, read_pair  # noqa: E402

CALIB_DIR = Path(__file__).resolve().parents[1] / "calib"

# COCO-klasse-id-er som er interessante
CLASS_NAMES = {0: "person", 1: "sykkel", 2: "bil", 3: "motorsykkel",
              5: "buss", 7: "lastebil"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--usb", type=int, default=0)
    ap.add_argument("--usb-b", type=int, default=1)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--classes", type=str, default="0,1,2,3,5,7",
                    help="COCO-klasse-id-er å spore")
    args = ap.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        print("ultralytics er ikke installert:\n"
              "  pip3 install --break-system-packages ultralytics\n"
              "(tar 10-20 min på Pi 5 — torch er stor)")
        return
    classes = [int(c) for c in args.classes.split(",")]

    hf = np.load(CALIB_DIR / "homography.npz")
    H = hf["H"]

    model = YOLO("yolov8n.pt")  # laster ned ved første kjøring
    usb, framos = open_usb_pair(args.usb, args.usb_b)

    t_last = time.monotonic()
    n_frames = 0
    fps = 0.0

    try:
        while True:
            pair = read_pair(usb, framos, max_skew_ms=60, timeout_s=1.0)
            if pair is None:
                continue
            fu, tu, ff, tf = pair

            # deteksjon på USB-rammen
            results = model(fu, conf=args.conf, classes=classes, verbose=False)
            r = results[0]

            pts_usb, labels = [], []
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                # bunnpunkt-midt (som i papiret: midt av bunnkanten)
                pts_usb.append(((x1 + x2) / 2.0, y2))
                labels.append(f"{CLASS_NAMES.get(cls, cls)} {conf:.2f}")
                cv2.rectangle(fu, (int(x1), int(y1)), (int(x2), int(y2)),
                              (0, 255, 0), 2)

            if pts_usb:
                src = np.array(pts_usb, dtype=np.float32).reshape(-1, 1, 2)
                dst = cv2.perspectiveTransform(src, H).reshape(-1, 2)
                for (qx, qy), lab in zip(dst, labels):
                    qx, qy = int(round(qx)), int(round(qy))
                    if 0 <= qx < ff.shape[1] and 0 <= qy < ff.shape[0]:
                        cv2.circle(ff, (qx, qy), 12, (0, 0, 255), 3)
                        cv2.putText(ff, lab, (qx + 15, qy - 15),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            n_frames += 1
            dt = time.monotonic() - t_last
            if dt > 1.0:
                fps = n_frames / dt
                t_last = time.monotonic()
                n_frames = 0

            cv2.putText(fu, f"deteksjon  fps: {fps:.1f}", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(fu, f"deteksjon  fps: {fps:.1f}", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(ff, "camB — posisjoner", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(ff, "camB — posisjoner", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)

            cv2.imshow("camA — deteksjon", fu)
            cv2.imshow("camB — posisjoner", ff)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        usb.close()
        framos.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
