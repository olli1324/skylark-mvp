"""
Steg 5 — MVP-målet: klikk i USB-bildet → markør i Framos-bildet.

Laster calib/homography.npz fra steg 4. Klikk hvor som helst i usb-vinduet
(helst på noe som står PÅ BAKKEN), og se punktet dukke opp riktig sted i
framos-vinduet — med et zoomet utsnitt rundt punktet.

Dette beviser: «detektér i det ene kameraet, vet hvor det er i det andre».

Taster:  q = avslutt
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cams import open_usb_pair, read_pair  # noqa: E402

CALIB_DIR = Path(__file__).resolve().parents[1] / "calib"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--usb", type=int, default=0)
    ap.add_argument("--usb-b", type=int, default=1)
    ap.add_argument("--zoom", type=int, default=150, help="halvbredde på zoom-utsnitt (px)")
    args = ap.parse_args()

    hf = np.load(CALIB_DIR / "homography.npz")
    H = hf["H"]
    print(f"homografi lastet (reprojeksjonsfeil var {float(hf['reproj_err_px']):.1f} px)")

    usb, framos = open_usb_pair(args.usb, args.usb_b)

    state = {"click": None}  # (x, y) i camA-bildet

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["click"] = (x, y)

    cv2.namedWindow("camA")
    cv2.setMouseCallback("camA", on_mouse)

    try:
        while True:
            pair = read_pair(usb, framos, max_skew_ms=60, timeout_s=1.0)
            if pair is None:
                continue
            fu, tu, ff, tf = pair

            if state["click"] is not None:
                p = np.array([[state["click"]]], dtype=np.float32)
                q = cv2.perspectiveTransform(p, H).reshape(2)
                qx, qy = int(round(q[0])), int(round(q[1]))

                # tegn i usb-vinduet
                cv2.circle(fu, state["click"], 10, (0, 255, 255), 2)
                cv2.line(fu, (state["click"][0] - 15, state["click"][1]),
                         (state["click"][0] + 15, state["click"][1]), (0, 255, 255), 2)
                cv2.line(fu, (state["click"][0], state["click"][1] - 15),
                         (state["click"][0], state["click"][1] + 15), (0, 255, 255), 2)

                # tegn i framos-vinduet
                if 0 <= qx < ff.shape[1] and 0 <= qy < ff.shape[0]:
                    cv2.circle(ff, (qx, qy), 10, (0, 0, 255), 2)
                    cv2.line(ff, (qx - 15, qy), (qx + 15, qy), (0, 0, 255), 2)
                    cv2.line(ff, (qx, qy - 15), (qx, qy + 15), (0, 0, 255), 2)
                    cv2.putText(ff, f"map: ({qx},{qy})", (qx + 15, qy - 15),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    # zoom-utsnitt
                    z = args.zoom
                    x0 = max(0, qx - z); x1 = min(ff.shape[1], qx + z)
                    y0 = max(0, qy - z); y1 = min(ff.shape[0], qy + z)
                    if x1 > x0 and y1 > y0:
                        crop = ff[y0:y1, x0:x1]
                        crop = cv2.resize(crop, None, fx=2, fy=2)
                        cv2.imshow("camB zoom (2x)", crop)
                else:
                    cv2.putText(ff, f"UTE AV SYN: ({qx},{qy})", (30, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
                    cv2.putText(ff, f"UTE AV SYN: ({qx},{qy})", (30, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 1)

            cv2.putText(fu, "klikk paa et punkt paa bakken | q = avslutt",
                        (10, fu.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(fu, "klikk paa et punkt paa bakken | q = avslutt",
                        (10, fu.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 255), 2, cv2.LINE_AA)

            cv2.imshow("camA", fu)
            cv2.imshow("camB", ff)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        usb.close()
        framos.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
