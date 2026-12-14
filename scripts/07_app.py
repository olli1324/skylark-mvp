"""
Steg 7 — samlet SKYLARK-MVP-app: live + kalibrering i samme UI.

Kamera: TO USB-webkameraer (camA = deteksjonskamera, camB = målkamera).
Finn indeksene med: v4l2-ctl --list-devices

MODUS:
  LIVE      klikk i camA-vinduet -> markoer i camB-vinduet (som 05)
            (evt. --yolo: automatisk deteksjon med YOLOv8n)

  KALIBRER  klikk teipkryss i camA-vinduet, deretter SAMME kryss i
            camB-vinduet (som 04). Punktene ma ligge paa BAKKEPLANET.

Slik bytter du til KALIBRER-modus — tre muligheter:
  1. Knappen «KALIBRER» nederst i camA-vinduet (skjerm)
  2. Tast 'k' i vinduet
  3. FYSISK KNAPP: trykk og HOLD i 2 sekunder.
     Kobling: knapp mellom GPIO-pinne (standard 17) og GND.
     Intern pull-up brukes, ingen motstand noedvendig.

I KALIBRER-modus: 'u' = angre par, LAGRE-knapp eller 's' = lagre og
tilbake til LIVE, AVBRYT-knapp eller ESC = forkast og tilbake til LIVE.

Bruk: python3 scripts/07_app.py [--usb 8 --usb-b 9] [--yolo] [--gpio 17]
"""
import argparse
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cams import open_usb_pair, read_pair  # noqa: E402

CALIB_DIR = Path(__file__).resolve().parents[1] / "calib"

BTN_H = 56          # knapphøyde (px)
BTN_MARGIN = 10


class Button:
    """Enkel skjermknapp tegnet i et OpenCV-vindu."""

    def __init__(self, text, color=(60, 60, 200)):
        self.text = text
        self.color = color
        self.rect = None  # (x, y, w, h), settes ved tegning

    def draw(self, img, x, y):
        w = 40 + 16 * len(self.text)
        self.rect = (x, y, w, BTN_H)
        cv2.rectangle(img, (x, y), (x + w, y + BTN_H), self.color, -1)
        cv2.rectangle(img, (x, y), (x + w, y + BTN_H), (250, 250, 250), 2)
        tw, _ = cv2.getTextSize(self.text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        cv2.putText(img, self.text, (x + (w - tw) // 2, y + BTN_H // 2 + 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

    def hit(self, px, py):
        if self.rect is None:
            return False
        x, y, w, h = self.rect
        return x <= px <= x + w and y <= py <= y + h


class App:
    def __init__(self, args):
        self.args = args
        self.state = "live"          # 'live' | 'calib'
        self.pairs = []               # kalibrering: liste av (p_camA, p_camB)
        self.pending = {"camA": None, "camB": None}
        self.H = None
        self.err = None
        self.click = None            # live: siste klikk i usb
        self.yolo = None
        if args.yolo:
            from ultralytics import YOLO
            self.yolo = YOLO("yolov8n.pt")

        # last eksisterende homografi om den finnes
        f = CALIB_DIR / "homography.npz"
        if f.exists():
            d = np.load(f)
            self.H = d["H"]
            print(f"homografi lastet (feil {float(d['reproj_err_px']):.1f} px)")
        else:
            print("ingen lagret homografi — start med å kalibrere (knapp / 'k').")

        # knapp for fysisk kalibrering (GPIO)
        self.gpio_request = threading.Event()
        self.gpio = None
        try:
            from gpiozero import Button as GpioButton
            self.gpio = GpioButton(args.gpio, pull_up=True, hold_time=2.0, bounce_time=0.05)
            self.gpio.when_held = lambda: self.gpio_request.set()
            print(f"fysisk knapp på GPIO{args.gpio}: HOLD i 2 s for å kalibrere")
        except Exception as e:
            print(f"(fysisk GPIO-knapp utilgjengelig: {e.__class__.__name__} — "
                  "bruk skjermknapp eller 'k'. Installer med: sudo apt install python3-gpiozero)")

        self.btn_calib = Button("KALIBRER")
        self.btn_save = Button("LAGRE", color=(20, 140, 20))
        self.btn_abort = Button("AVBRYT", color=(120, 120, 120))

    # ---------- kalibreringslogikk (samme som 04) ----------
    def calib_click(self, window, x, y):
        if self.pending[window] is not None:
            return
        self.pending[window] = (x, y)
        if self.pending["camA"] is not None and self.pending["camB"] is not None:
            self.pairs.append((self.pending["camA"], self.pending["camB"]))
            self.pending = {"camA": None, "camB": None}
            self._recompute()

    def _recompute(self):
        if len(self.pairs) < 4:
            self.H, self.err = None, None
            return
        src = np.array([p[0] for p in self.pairs], dtype=np.float32)
        dst = np.array([p[1] for p in self.pairs], dtype=np.float32)
        H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        proj = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2)
        self.H_calib = H
        self.err = float(np.linalg.norm(proj - dst, axis=1).mean())

    def save_calibration(self):
        if len(self.pairs) < 4 or self.err is None:
            print("trenger minst 4 par — lagring avvist")
            return False
        CALIB_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(CALIB_DIR / "homography.npz", H=self.H_calib,
                 points_usb=np.array([p[0] for p in self.pairs], dtype=np.float32),
                 points_framos=np.array([p[1] for p in self.pairs], dtype=np.float32),
                 reproj_err_px=self.err,
                 timestamp=time.strftime("%Y-%m-%d %H:%M:%S"))
        self.H = self.H_calib
        print(f"KALIBRERING LAGRET (feil {self.err:.1f} px, {len(self.pairs)} par)")
        return True

    # ---------- UI ----------
    def draw_usb(self, fu):
        disp = fu.copy()
        if self.state == "live":
            if self.click is not None:
                cv2.circle(disp, self.click, 10, (0, 255, 255), 2)
            self.btn_calib.draw(disp, BTN_MARGIN, disp.shape[0] - BTN_H - BTN_MARGIN)
            hint = "LIVE — klikk i bildet | k = kalibrer | q = avslutt"
        else:
            for i, (pu, _) in enumerate(self.pairs):
                cv2.circle(disp, (int(pu[0]), int(pu[1])), 8, (0, 255, 255), 2)
                cv2.putText(disp, str(i), (int(pu[0]) + 12, int(pu[1]) - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            self.btn_save.draw(disp, BTN_MARGIN, disp.shape[0] - BTN_H - BTN_MARGIN)
            self.btn_abort.draw(disp, BTN_MARGIN + self.btn_save.rect[2] + 10,
                                disp.shape[0] - BTN_H - BTN_MARGIN)
            hint = (f"KALIBRER — par {len(self.pairs)} | feil {self.err:.1f} px"
                    if self.err else f"KALIBRER — par {len(self.pairs)} (minst 4)")
        cv2.putText(disp, hint, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(disp, hint, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 255), 2, cv2.LINE_AA)
        return disp

    def draw_framos(self, ff):
        disp = ff.copy()
        if self.state == "live":
            if self.H is not None and self.click is not None:
                p = cv2.perspectiveTransform(
                    np.array([[self.click]], dtype=np.float32), self.H).reshape(2)
                qx, qy = int(round(p[0])), int(round(p[1]))
                if 0 <= qx < disp.shape[1] and 0 <= qy < disp.shape[0]:
                    cv2.circle(disp, (qx, qy), 10, (0, 0, 255), 2)
                    cv2.line(disp, (qx - 15, qy), (qx + 15, qy), (0, 0, 255), 2)
                    cv2.line(disp, (qx, qy - 15), (qx, qy + 15), (0, 0, 255), 2)
        else:
            for i, (_, pf) in enumerate(self.pairs):
                cv2.circle(disp, (int(pf[0]), int(pf[1])), 8, (0, 255, 0), 2)
                cv2.putText(disp, str(i), (int(pf[0]) + 12, int(pf[1]) - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            if self.pending["camA"] is not None:
                cv2.putText(disp, "venter klikk i camB ...", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(disp, "venter klikk i camB ...", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        return disp

    # ---------- hovedløkke ----------
    def run(self):
        usb, framos = open_usb_pair(self.args.usb, self.args.usb_b)
        cv2.namedWindow("camA")
        cv2.setMouseCallback("camA", self.on_mouse_camA)

        # yolo-state
        classes = [0, 1, 2, 3, 5, 7]
        try:
            while True:
                pair = read_pair(usb, framos, max_skew_ms=60, timeout_s=1.0)
                if pair is None:
                    self._check_gpio()
                    continue
                fu, tu, ff, tf = pair

                # fysisk knapp trigget?
                if self.gpio_request.is_set():
                    self.gpio_request.clear()
                    self.enter_calib()

                # yolo i live-modus
                detections = []
                if self.state == "live" and self.yolo is not None:
                    r = self.yolo(fu, conf=0.35, classes=classes, verbose=False)[0]
                    for box in r.boxes:
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        detections.append(((x1 + x2) / 2.0, y2,
                                           f"{float(box.conf[0]):.2f}"))
                        cv2.rectangle(fu, (int(x1), int(y1)), (int(x2), int(y2)),
                                     (0, 255, 0), 2)

                disp_u = self.draw_usb(fu)
                disp_f = self.draw_framos(ff)

                # yolo-posisjoner inn i framos
                if self.state == "live" and self.H is not None and detections:
                    src = np.array([d[:2] for d in detections],
                                   dtype=np.float32).reshape(-1, 1, 2)
                    dst = cv2.perspectiveTransform(src, self.H).reshape(-1, 2)
                    for (qx, qy), d in zip(dst, detections):
                        qx, qy = int(round(qx)), int(round(qy))
                        if 0 <= qx < disp_f.shape[1] and 0 <= qy < disp_f.shape[0]:
                            cv2.circle(disp_f, (qx, qy), 12, (0, 0, 255), 3)
                            cv2.putText(disp_f, d[2], (qx + 15, qy - 15),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                cv2.imshow("camA", disp_u)
                cv2.imshow("camB", disp_f)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("k") and self.state == "live":
                    self.enter_calib()
                elif self.state == "calib":
                    if key == ord("s"):
                        if self.save_calibration():
                            self.state = "live"
                    elif key == ord("u"):
                        if self.pairs:
                            self.pairs.pop()
                            self._recompute()
                    elif key == 27:  # ESC
                        self.state = "live"
                        print("kalibrering forkastet")
        finally:
            usb.close()
            framos.close()
            cv2.destroyAllWindows()

    def enter_calib(self):
        self.state = "calib"
        self.pairs = []
        self.pending = {"camA": None, "camB": None}
        self.H_calib = None
        self.err = None
        self.click = None
        print("KALIBRER-MODUS: klikk kryss i camA, deretter i camB. s=lagre, u=angre, ESC=avbryt")

    def _check_gpio(self):
        if self.gpio_request.is_set():
            self.gpio_request.clear()
            if self.state == "live":
                self.enter_calib()

    def on_mouse_camA(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if self.state == "live":
            if self.btn_calib.hit(x, y):
                self.enter_calib()
                return
            self.click = (x, y)
        else:  # calib
            if self.btn_save.hit(x, y):
                if self.save_calibration():
                    self.state = "live"
                return
            if self.btn_abort.hit(x, y):
                self.state = "live"
                print("kalibrering forkastet")
                return
            self.calib_click("usb", x, y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--usb", type=int, default=0, help="kamera A — USB-index")
    ap.add_argument("--usb-b", type=int, default=1, help="kamera B — USB-index")
    ap.add_argument("--yolo", action="store_true", help="kjør YOLOv8n i live-modus")
    ap.add_argument("--gpio", type=int, default=17,
                   help="GPIO-pinne for fysisk kalibreringsknapp (til GND)")
    args = ap.parse_args()
    App(args).run()


if __name__ == "__main__":
    main()
