"""
Steg 3 — intrinsisk kalibrering av hvert kamera (sjakkbrett).

Kjør ETT kamera om gangen:
    python3 scripts/03_intrinsics.py --camera usb
    python3 scripts/03_intrinsics.py --camera framos

Slik: hold sjakkbrettet (tools/make_chessboard.py, utskrift 9x6) foran
kameraet i mange ulike vinkler og avstander — 15-25 bilder. Skriptet tegner
hjørnene når det finner brettet; trykk 'c' for å lagre bildet.
Trykk 'k' når du har ≥15 bilder → kalibrerer og lagrer calib/<camera>_intrinsics.npz.

NB: Rutestørrelsen i mm trenger ikke være nøyaktig på utskriften — bare alle
rutene er LIKE store og brettet er flatt. (Feil skalering påvirker bare
translasjonsvektoren, ikke K.)

Taster:  c = ta bilde (når hjørner er funnet) | k = kalibrer og lagre | q = avslutt
"""
import argparse
import select
import sys
import termios
import tty
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cams import FramosCamera, USBCamera  # noqa: E402

CALIB_DIR = Path(__file__).resolve().parents[1] / "calib"
IMG_DIR = "chess_{camera}"  # mal — full sti bygges under med CALIB_DIR


def read_ssh_cmd():
    """
    Les én bokstav fra SSH-terminalen (stdin) uten å blokkere.
    Gjør at man kan styre c/k/q uten fysisk tastatur på Pi-en.
    """
    try:
        if select.select([sys.stdin], [], [], 0)[0]:
            ch = sys.stdin.read(1)
            if ch in "\r\n":
                return None
            return ch if ch else None
    except (OSError, ValueError):
        pass
    return None


def make_objp(cols, rows, square):
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square
    return objp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", choices=["usb", "framos"], required=True)
    ap.add_argument("--usb", type=int, default=0)
    ap.add_argument("--framos", type=int, default=0)
    ap.add_argument("--cols", type=int, default=9, help="innerhjørner i bredden")
    ap.add_argument("--rows", type=int, default=6, help="innerhjørner i høyden")
    ap.add_argument("--square", type=float, default=25.0, help="mm per rute (omtrent)")
    args = ap.parse_args()

    pattern = (args.cols, args.rows)
    objp = make_objp(args.cols, args.rows, args.square)

    if args.camera == "usb":
        cam = USBCamera(index=args.usb)
    else:
        cam = FramosCamera(camera_num=args.framos)

    out_dir = CALIB_DIR / IMG_DIR.format(camera=args.camera)
    out_dir.mkdir(parents=True, exist_ok=True)

    objpoints, imgpoints = [], []
    n_saved = 0
    win = f"intrinsics - {args.camera} (c=bilde, k=kalibrer, q=avslutt)"
    print("Styring: 'c' = ta bilde, 'k' = kalibrer, 'q' = avslutt "
          "(skriv her i SSH-terminalen ELLER i vinduet på skjermen — "
          "ingen Enter nødvendig)")

    # gjør SSH-terminalen 'raw' slik at enkelttaster virker umiddelbart
    old_tc = None
    if sys.stdin.isatty():
        try:
            old_tc = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin)
        except Exception:
            old_tc = None

    try:
        while True:
            frame, ts = cam.read()
            if frame is None:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCorners(
                gray, pattern,
                cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_FAST_CHECK |
                cv2.CALIB_CB_NORMALIZE_IMAGE)
            disp = frame.copy()
            if found:
                corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                          (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
                cv2.drawChessboardCorners(disp, pattern, corners, found)

            cv2.putText(disp, f"bilder: {n_saved}  (c=bilde, k=kalibrer, q=avslutt)",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(disp, f"bilder: {n_saved}  (c=bilde, k=kalibrer, q=avslutt)",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
            found_txt = "BRETT: FUNNET" if found else "BRETT: IKKE FUNNET"
            found_col = (0, 255, 0) if found else (0, 0, 255)
            cv2.putText(disp, found_txt, (disp.shape[1] - 350, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(disp, found_txt, (disp.shape[1] - 350, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, found_col, 2, cv2.LINE_AA)
            cv2.imshow(win, disp)
            key = cv2.waitKey(1) & 0xFF
            cmd = read_ssh_cmd()
            if cmd is None and key != 0xFF:
                cmd = chr(key)

            if cmd == "q":
                break
            elif cmd == "c" and found:
                img_file = out_dir / f"img_{n_saved:03d}.png"
                cv2.imwrite(str(img_file), frame)
                objpoints.append(objp.copy())
                imgpoints.append(corners)
                n_saved += 1
                print(f"lagret {img_file.name}  (totalt: {n_saved})")
            elif cmd == "c":
                print("  c trykket, men brettet er IKKE funnet i bildet — "
                      "flytt brettet nærmere/bedre lys/annet vinkel og prøv igjen")
            elif cmd == "k":
                break
    finally:
        cam.close()
        if old_tc is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_tc)

    if n_saved < 10:
        print(f"Bare {n_saved} bilder — ta minst 10-15 før kalibrering. Avslutter.")
        return

    h, w = gray.shape[:2]
    flags = (cv2.CALIB_FIX_K4 + cv2.CALIB_FIX_K5 + cv2.CALIB_FIX_K6
             + cv2.CALIB_ZERO_TANGENT_DIST)
    ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, (w, h), None, None, flags=flags)

    # reprojeksjonsfeil
    errs = []
    for i in range(len(objpoints)):
        proj, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], K, dist)
        errs.append(np.linalg.norm(proj - imgpoints[i].reshape(-1, 2), axis=1).mean())
    mean_err = float(np.mean(errs))

    idx = args.usb if args.camera == "usb" else args.framos
    out = CALIB_DIR / f"{args.camera}{idx}_intrinsics.npz"
    np.savez(out, K=K, dist=dist, width=w, height=h, reprojection_err_px=mean_err)
    print(f"\nreprojeksjonsfeil: {mean_err:.2f} px  (målet er < 0.5)")
    print(f"K =\n{np.round(K, 1)}")
    print(f"lagret til {out}")


if __name__ == "__main__":
    main()
