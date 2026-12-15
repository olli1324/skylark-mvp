"""
Steg 4b — STEREO-KALIBRERING (ekstrinsisk R/t mellom kameraene).

Gir rotasjonen R og translasjonen T som beskriver kamera B i kamera A sitt
koordinatsystem — grunnlaget for 3D-triangulering av objekter (også i lufta),
i tillegg til homografiens bakkeplan-mapping (04).

FORUTSETNING: intrinsics ferdig for BEGGE kameraer (03_intrinsics.py),
lagret som calib/usb<idx>_intrinsics.npz / calib/framos<idx>_intrinsics.npz.

Slik:
 1. Start over SSH: DISPLAY=:0 python3 scripts/04b_stereo.py --setup usb-usb --usb 0 --usb-b 10
 2. Hold sjakkbrettet 0.5–2 m fra riggen, synlig for BEGGE kameraer.
 3. c = lagre par (kun når 'BRETT FUNNET' står i begge ruter), 15–25 par,
    med MYE variasjon i vinkel/dybde/posisjon.
 4. k = kjør stereoCalibrate (intrinsics holdes faste) og lagre calib/stereo.npz.
 5. Sammenlign |T| med linjal-målt avstand mellom linsefrontene (--baseline-cm).

Taster (SSH-terminal eller vindu): c = par | u = angre | k = kalibrer | q = avslutt
"""
import argparse
import sys
import termios
import tty
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cams import add_camera_args, open_from_args, read_pair, read_ssh_cmd  # noqa: E402

CALIB_DIR = Path(__file__).resolve().parents[1] / "calib"


def calib_paths(args):
    if args.setup == "usb-usb":
        return (CALIB_DIR / f"usb{args.usb}_intrinsics.npz",
                CALIB_DIR / f"usb{args.usb_b}_intrinsics.npz")
    if args.setup == "usb-framos":
        return (CALIB_DIR / f"usb{args.usb}_intrinsics.npz",
                CALIB_DIR / f"framos{args.csi_b}_intrinsics.npz")
    return (CALIB_DIR / f"framos{args.csi}_intrinsics.npz",
            CALIB_DIR / f"framos{args.csi_b}_intrinsics.npz")


def find_corners(gray, pattern):
    found, corners = cv2.findChessboardCorners(
        gray, pattern,
        cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_FAST_CHECK |
        cv2.CALIB_CB_NORMALIZE_IMAGE)
    if found:
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                  (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
    return found, corners


def tag(img, lines, col=(0, 255, 255)):
    out = img.copy()
    for i, txt in enumerate(lines):
        cv2.putText(out, txt, (10, 28 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, txt, (10, 28 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    col, 2, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    add_camera_args(ap)
    ap.add_argument("--cols", type=int, default=9, help="innerhjørner i bredden")
    ap.add_argument("--rows", type=int, default=6, help="innerhjørner i høyden")
    ap.add_argument("--square", type=float, default=25.0, help="mm per rute")
    ap.add_argument("--baseline-cm", type=float, default=None,
                   help="linjal-målt avstand mellom linsefrontene (cm) — validering")
    args = ap.parse_args()

    pattern = (args.cols, args.rows)
    objp = np.zeros((args.cols * args.rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * args.square

    pa, pb = calib_paths(args)
    for p in (pa, pb):
        if not p.exists():
            print(f"MANGLER: {p}\n"
                  f"Kjør 03_intrinsics.py for begge kameraer først (nye filnavn: "
                  f"usb<idx>_intrinsics.npz).")
            return
    ia, ib = np.load(pa), np.load(pb)
    K_A, d_A = ia["K"], ia["dist"]
    K_B, d_B = ib["K"], ib["dist"]
    print(f"intrinsics A: {pa.name}  (feil {float(ia['reprojection_err_px']):.2f} px)")
    print(f"intrinsics B: {pb.name}  (feil {float(ib['reprojection_err_px']):.2f} px)")

    camA, camB = open_from_args(args)
    out_dir = CALIB_DIR / "chess_stereo"
    out_dir.mkdir(parents=True, exist_ok=True)

    objpoints, ptsA, ptsB = [], [], []
    n_pairs = 0
    w = h = None

    old_tc = None
    if sys.stdin.isatty():
        try:
            old_tc = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin)
        except Exception:
            old_tc = None

    print("Styring: c = lagre par | u = angre | k = kalibrer | q = avslutt "
          "(ingen Enter nødvendig)")

    try:
        while True:
            pair = read_pair(camA, camB, max_skew_ms=60, timeout_s=1.0)
            if pair is None:
                continue
            fa, ta, fb, tb = pair
            ga = cv2.cvtColor(fa, cv2.COLOR_BGR2GRAY)
            gb = cv2.cvtColor(fb, cv2.COLOR_BGR2GRAY)
            w, h = ga.shape[1], ga.shape[0]

            foundA, cA = find_corners(ga, pattern)
            foundB, cB = find_corners(gb, pattern)
            da_, db_ = fa.copy(), fb.copy()
            if foundA:
                cv2.drawChessboardCorners(da_, pattern, cA, foundA)
            if foundB:
                cv2.drawChessboardCorners(db_, pattern, cB, foundB)

            da_ = tag(da_, [f"A: {'BRETT FUNNET' if foundA else 'IKKE FUNNET'}",
                           f"par: {n_pairs}"])
            db_ = tag(db_, [f"B: {'BRETT FUNNET' if foundB else 'IKKE FUNNET'}",
                           f"skjevhet: {(tb - ta) / 1e6:+.1f} ms"],
                     col=(0, 255, 0) if foundB else (0, 0, 255))
            if not foundA:
                da_ = tag(da_, ["A: IKKE FUNNET"], col=(0, 0, 255))
            disp = cv2.vconcat([da_, db_])
            scale = 1280 / disp.shape[1]
            disp = cv2.resize(disp, None, fx=scale, fy=scale)

            cv2.imshow("stereo-cal", disp)
            key = cv2.waitKey(1) & 0xFF
            cmd = read_ssh_cmd()
            if cmd is None and key != 0xFF:
                cmd = chr(key)

            if cmd == "q":
                break
            elif cmd == "u":
                if objpoints:
                    objpoints.pop(); ptsA.pop(); ptsB.pop()
                    n_pairs -= 1
                    print("angret siste par")
            elif cmd == "c":
                if foundA and foundB:
                    cv2.imwrite(str(out_dir / f"pair_{n_pairs:03d}_a.png"), fa)
                    cv2.imwrite(str(out_dir / f"pair_{n_pairs:03d}_b.png"), fb)
                    objpoints.append(objp.copy())
                    ptsA.append(cA)
                    ptsB.append(cB)
                    n_pairs += 1
                    print(f"lagret par {n_pairs} (skjevhet {(tb - ta) / 1e6:+.1f} ms)")
                else:
                    print("  c — brettet må være FUNNET i BEGGE kameraer "
                          "(juster avstand/vinkel/lys)")
            elif cmd == "k":
                break
    finally:
        camA.close()
        camB.close()
        cv2.destroyAllWindows()
        if old_tc is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_tc)

    if n_pairs < 8:
        print(f"Bare {n_pairs} par — trenger minst 8-15. Avslutter uten kalibrering.")
        return

    print(f"\nkjører stereoCalibrate med faste intrinsics ({n_pairs} par) ...")
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)
    ret, _, _, _, _, R, T, E, F = cv2.stereoCalibrate(
        objpoints, ptsA, ptsB,
        K_A, d_A, K_B, d_B, (w, h),
        criteria=criteria, flags=cv2.CALIB_FIX_INTRINSIC)

    baseline_mm = float(np.linalg.norm(T))
    print(f"\n=== RESULTAT ===")
    print(f"RMS-reprojeksjon: {ret:.3f} px   (mål < 1.0)")
    print(f"R =\n{np.round(R, 4)}")
    print(f"T = {np.round(T.ravel(), 1)} (mm, siden rutene er {args.square:.0f} mm)")
    print(f"|T| = {baseline_mm / 10:.1f} cm")
    if args.baseline_cm is not None:
        diff = abs(baseline_mm / 10 - args.baseline_cm)
        print(f"linjal-målt basislinje: {args.baseline_cm} cm → avvik: {diff:.1f} cm "
              f"{'OK' if diff < max(1.0, 0.1 * args.baseline_cm) else '— SJEKK RIGGEN/KALIBRERINGEN'}")

    out = CALIB_DIR / "stereo.npz"
    np.savez(out, R=R, T=T, K_A=K_A, d_A=d_A, K_B=K_B, d_B=d_B,
             rms=ret, n_pairs=n_pairs, square_mm=args.square,
             setup=args.setup, timestamp=__import__("time").strftime("%Y-%m-%d %H:%M:%S"))
    print(f"\nlagret til {out}")
    print("HUSK: kameraene skal ikke flyttes etter dette (R/t er i mm-skala).")


if __name__ == "__main__":
    main()
