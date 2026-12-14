"""
Steg 4 — homografi mellom USB-bildet og Framos-bildet (bakkeplanet).

Homografien H mapper et punkt i USB-bildet til samme fysiske punkt på
BAKKEPLANET i Framos-bildet. Derfor: alle klikkpunktene må ligge på bakken
(teipkryss, hjørner på asfaltstreker, kantstein). Punkter i luften eller på
vegger gjelder IKKE — H bare er gyldig for ett plan.

Slik: legg ut 6-10 teipkryss jevnt utover det området begge kameraene ser.
Klikk kryss nr 1 i 'usb'-vinduet, deretter samme kryss i 'framos'-vinduet.
Gjenta for alle kryss. Feilen vises live; trykk 's' for å lagre.

VIKTIG: kameraene skal ikke flyttes etter lagring (da måles H på nytt).

Taster:  s = lagre homografi | u = angre siste par | q = avslutt
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cams import open_pair, read_pair  # noqa: E402

CALIB_DIR = Path(__file__).resolve().parents[1] / "calib"


class HomographyBuilder:
    def __init__(self):
        self.pairs = []          # liste av (p_usb, p_framos)
        self.pending = {"usb": None, "framos": None}
        self.H = None
        self.err = None

    def click(self, window, x, y):
        if self.pending[window] is not None:
            return
        self.pending[window] = (x, y)
        if self.pending["usb"] is not None and self.pending["framos"] is not None:
            self.pairs.append((self.pending["usb"], self.pending["framos"]))
            self.pending = {"usb": None, "framos": None}
            self._recompute()

    def undo(self):
        if self.pairs:
            self.pairs.pop()
            self._recompute()

    def _recompute(self):
        if len(self.pairs) < 4:
            self.H, self.err = None, None
            return
        src = np.array([p[0] for p in self.pairs], dtype=np.float32)
        dst = np.array([p[1] for p in self.pairs], dtype=np.float32)
        self.H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        proj = cv2.perspectiveTransform(
            src.reshape(-1, 1, 2), self.H).reshape(-1, 2)
        self.err = float(np.linalg.norm(proj - dst, axis=1).mean())

    def draw(self, img, window):
        disp = img.copy()
        # godkjente par: nummerert
        for i, (pu, pf) in enumerate(self.pairs):
            p = pu if window == "usb" else pf
            cv2.circle(disp, (int(p[0]), int(p[1])), 8, (0, 255, 255), 2)
            cv2.putText(disp, str(i), (int(p[0]) + 12, int(p[1]) - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        # ventende klikk i det andre vinduet
        other = "framos" if window == "usb" else "usb"
        if self.pending[other] is not None:
            cv2.putText(disp, f"venter klikk for par {len(self.pairs)} ...",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(disp, f"venter klikk for par {len(self.pairs)} ...",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        status = (f"par: {len(self.pairs)}   feil: {self.err:.1f} px" if self.err is not None
                  else f"par: {len(self.pairs)}   (trenger >= 4)")
        cv2.putText(disp, status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(disp, status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 255), 2, cv2.LINE_AA)
        return disp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--usb", type=int, default=0)
    ap.add_argument("--framos", type=int, default=0)
    args = ap.parse_args()

    usb, framos = open_pair(args.usb, args.framos)
    hb = HomographyBuilder()

    cv2.namedWindow("usb")
    cv2.namedWindow("framos")
    cv2.setMouseCallback("usb", lambda e, x, y, f, _: hb.click("usb", x, y) if e == cv2.EVENT_LBUTTONDOWN else None)
    cv2.setMouseCallback("framos", lambda e, x, y, f, _: hb.click("framos", x, y) if e == cv2.EVENT_LBUTTONDOWN else None)

    print("Klikk teipkryss i usb-vinduet, deretter SAMME kryss i framos-vinduet.")
    print("s = lagre, u = angre, q = avslutt")

    try:
        while True:
            pair = read_pair(usb, framos, max_skew_ms=60, timeout_s=1.0)
            if pair is None:
                continue
            fu, tu, ff, tf = pair
            cv2.imshow("usb", hb.draw(fu, "usb"))
            cv2.imshow("framos", hb.draw(ff, "framos"))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("u"):
                hb.undo()
            elif key == ord("s"):
                if hb.H is None or len(hb.pairs) < 4:
                    print("Trenger minst 4 par før du kan lagre.")
                    continue
                CALIB_DIR.mkdir(parents=True, exist_ok=True)
                out = CALIB_DIR / "homography.npz"
                np.savez(out, H=hb.H,
                         points_usb=np.array([p[0] for p in hb.pairs], dtype=np.float32),
                         points_framos=np.array([p[1] for p in hb.pairs], dtype=np.float32),
                         reproj_err_px=hb.err,
                         timestamp=time.strftime("%Y-%m-%d %H:%M:%S"))
                print(f"lagret til {out}  (feil: {hb.err:.1f} px)")
                print("HUSK: ikke rør kamerastativet nå!")
                break
    finally:
        usb.close()
        framos.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
