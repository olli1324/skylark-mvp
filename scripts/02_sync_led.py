"""
Steg 2 — mål tidsavviket mellom de to kamerastrømmene (LED-testen).

Slik gjør du:
 1. Mørk så mye du kan i rommet (skru av taklys).
 2. Start skriptet. Etter nedtelling på 5 s: blink en lommelykt / LED
    mot BEGGE kameraene (plasser dem side om side, lykten foran begge).
    Blink av-på ca. én gang i sekundet, i ca. 10 sekunder.
 3. Skriptet finner lysglimtene i hver strøm og sammenligner tidsstemplene.

Resultatet lagres i calib/sync_offset.json — offset brukes for å kompensere
når ramer parres i senere steg (les README om hvordan tallet brukes).

Bruk:  python3 scripts/02_sync_led.py [--duration 15]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cams import open_usb_pair  # noqa: E402

CALIB_DIR = Path(__file__).resolve().parents[1] / "calib"


def record_luma(usb, framos, duration_s):
    """Saml inn (ts_ns, luma) for hver nye ramme fra begge kameraer."""
    rec = {"usb": [], "framos": []}
    cams = {"usb": usb, "framos": framos}
    last_ts = {"usb": None, "framos": None}
    t_end = time.monotonic() + duration_s
    while time.monotonic() < t_end:
        for name, cam in cams.items():
            f, ts = cam.read()
            if f is None or last_ts[name] == ts:
                continue
            last_ts[name] = ts
            small = f[::4, ::4]  # sparkeling: nok for luma-måling
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            rec[name].append((ts, float(gray.mean())))
        time.sleep(0.001)
    return rec


def find_rising_edges(samples, edge_margin=15.0, min_gap_s=0.3):
    """Finn tidsstempler der luma hopper kraftig opp (lykten slås på)."""
    if len(samples) < 5:
        return []
    ts = np.array([s[0] for s in samples], dtype=np.int64)
    luma = np.array([s[1] for s in samples])
    baseline = np.percentile(luma, 20)
    thr = baseline + edge_margin
    edges = []
    last_edge_ns = None
    for i in range(1, len(luma)):
        if luma[i] > thr and luma[i - 1] <= thr:
            if last_edge_ns is not None and (ts[i] - last_edge_ns) / 1e9 < min_gap_s:
                continue
            edges.append(int(ts[i]))
            last_edge_ns = ts[i]
    return edges


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=15.0, help="sekunder opptak")
    ap.add_argument("--usb", type=int, default=0)
    ap.add_argument("--usb-b", type=int, default=1)
    args = ap.parse_args()

    usb, framos = open_usb_pair(args.usb, args.usb_b)

    print("Kameraer åpne. Plasser dem side om side mot der du skal blinke.")
    for i in range(5, 0, -1):
        print(f"  opptak starter om {i} s — gjør klar lommelykten ...", end="\r")
        time.sleep(1)
    print(f"\nOPPTAK: blink lommelykten mot BEGGE kameraer, ca 1 gang/sek, "
          f"i {args.duration:.0f} sekunder.")
    rec = record_luma(usb, framos, args.duration)

    usb.close()
    framos.close()

    edges_usb = find_rising_edges(rec["usb"])
    edges_framos = find_rising_edges(rec["framos"])

    print(f"\nFant {len(edges_usb)} blink i USB-strømmen, "
          f"{len(edges_framos)} i Framos-strømmen.")

    if not edges_usb or not edges_framos:
        print("For få blink funnet. Gjør rommet mørkere og blink tydeligere, "
              "eller øk --duration.")
        return

    # par hver usb-blink med nærmeste framos-blink
    fr_arr = np.array(edges_framos, dtype=np.int64)
    offsets_ms = []
    for ts_u in edges_usb:
        nearest = fr_arr[np.argmin(np.abs(fr_arr - ts_u))]
        offsets_ms.append((nearest - ts_u) / 1e6)  # positivt = framos er ETTER

    offsets = np.array(offsets_ms)
    # rammeintervall per strøm -> offset uttrykt i rammer
    def frame_interval_ms(name):
        ts = np.array([s[0] for s in rec[name]], dtype=np.int64)
        if len(ts) < 3:
            return float("nan")
        return float(np.median(np.diff(ts)) / 1e6)

    fi_usb = frame_interval_ms("usb")
    fi_framos = frame_interval_ms("framos")

    result = {
        "offset_ms_median": float(np.median(offsets)),
        "offset_ms_mean": float(offsets.mean()),
        "offset_ms_std": float(offsets.std()),
        "n_blinks_used": int(len(offsets)),
        "offset_in_frames_framos": float(np.median(offsets) / fi_framos)
        if fi_framos and fi_framos > 0 else None,
        "frame_interval_ms_usb": fi_usb,
        "frame_interval_ms_framos": fi_framos,
        "note": "positiv offset_ms = Framos-strømmen ligger ETTER USB-strømmen",
    }

    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    out = CALIB_DIR / "sync_offset.json"
    out.write_text(json.dumps(result, indent=2))

    print("\n=== RESULTAT ===")
    for k, v in result.items():
        if k != "note":
            print(f"  {k}: {v:.2f}" if isinstance(v, float) else f"  {k}: {v}")
    print(f"  (positiv offset = Framos etter USB)")
    print(f"\nLagret til {out}")


if __name__ == "__main__":
    main()
