"""
Steg 1 — begge kameraene i live, side om side.

Sjekker: fungerer begge strømmene samtidig? Hva er realistisk fps?
Hva er tidsavviket mellom rammene som parres?

Taster:  q = avslutt

Bruk:  python3 scripts/01_preview.py [--usb 0] [--framos 0] [--width 1280] [--height 720]
"""
import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cams import open_pair, read_pair  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--usb", type=int, default=0, help="USB-kamera index (v4l2-ctl --list-devices)")
    ap.add_argument("--framos", type=int, default=0, help="CSI-kameranummer (rpicam-hello --list-cameras)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()

    usb, framos = open_pair(args.usb, args.framos,
                             width=args.width, height=args.height, fps=args.fps)
    print("Begge kameraer åpne. Trykk 'q' i vinduet for å avslutte.")

    n_pairs = 0
    skew_sum = 0.0
    t_start = time.monotonic()
    skew_max = 0.0

    try:
        while True:
            pair = read_pair(usb, framos, max_skew_ms=40, timeout_s=1.0)
            if pair is None:
                print("Ingen ramer ennå ...")
                time.sleep(0.2)
                continue
            fu, tu, ff, tf = pair
            skew_ms = (tf - tu) / 1e6

            n_pairs += 1
            skew_sum += abs(skew_ms)
            skew_max = max(skew_max, abs(skew_ms))
            elapsed = time.monotonic() - t_start
            pair_fps = n_pairs / elapsed if elapsed > 1 else 0.0

            # stryk på informasjon
            def tag(img, lines):
                out = img.copy()
                for i, txt in enumerate(lines):
                    cv2.putText(out, txt, (10, 28 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX,
                                0.8, (0, 0, 0), 4, cv2.LINE_AA)
                    cv2.putText(out, txt, (10, 28 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX,
                                0.8, (0, 255, 255), 2, cv2.LINE_AA)
                return out

            h = cv2.hconcat([
                tag(fu, [f"USB", f"{args.width}x{args.height}"]),
                tag(ff, [f"FRAMOS IR", f"skjevhet: {skew_ms:+.1f} ms"]),
            ])
            # kanskje for bredt for skjermen? skaler ned.
            max_w = 1600
            if h.shape[1] > max_w:
                scale = max_w / h.shape[1]
                h = cv2.resize(h, None, fx=scale, fy=scale)

            cv2.putText(h, f"par-fps: {pair_fps:.1f}  |  snitt |skjevhet|: {skew_sum/max(n_pairs,1):.1f} ms"
                        f"  |  maks: {skew_max:.1f} ms",
                        (10, h.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(h, f"par-fps: {pair_fps:.1f}  |  snitt |skjevhet|: {skew_sum/max(n_pairs,1):.1f} ms"
                        f"  |  maks: {skew_max:.1f} ms",
                        (10, h.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 0), 2, cv2.LINE_AA)

            cv2.imshow("skylark-mvp steg1", h)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        usb.close()
        framos.close()
        cv2.destroyAllWindows()

    print(f"\n--- FUNN Å NOTERE ---")
    print(f"par-fps til slutt: {n_pairs / max(time.monotonic() - t_start, 0.1):.1f}")
    print(f"snitt |skjevhet|: {skew_sum / max(n_pairs, 1):.1f} ms, maks: {skew_max:.1f} ms")


if __name__ == "__main__":
    main()
