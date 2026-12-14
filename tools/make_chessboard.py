"""
Lag et utskriftsklart sjakkbrett for kamerakalibrering (ingen avhengigheter).

Standard: 9x6 innerhjørner (10x7 ruter), 25 mm ruter, 300 dpi ≈ passer på A4.

Viktigst ved utskrift:
 - Brettet må være FLATT (lim det på brett/plast/papp).
 - Rutene må være like store — mål gjerne med linjal etter utskrift.
   (Nøyaktig 25 mm er ikke viktig; ens skala på tvers av alle ruter er det.)
 - Skriv ut i 100 % / «actual size», ikke «fit to page».

Bruk: python3 make_chessboard.py [--cols 9] [--rows 6] [--square-mm 25] [--out chessboard.png]
"""
import argparse
import struct
import zlib


def write_png(path, pixels, w, h):
    """Skriv en RGB-PNG (8-bit) uten eksterne biblioteker."""
    def chunk(tag, data):
        c = tag + data
        return (struct.pack(">I", len(data)) + c +
                struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF))

    raw = b"".join(
        b"\x00" + bytes(pixels[y * w * 3:(y + 1) * w * 3]) for y in range(h)
    )
    png = (b"\x89PNG\r\n\x1a\n" +
           chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
           chunk(b"IDAT", zlib.compress(raw, 9)) +
           chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cols", type=int, default=9, help="innerhjørner i bredden")
    ap.add_argument("--rows", type=int, default=6, help="innerhjørner i høyden")
    ap.add_argument("--square-mm", type=float, default=25.0)
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--out", type=str, default="chessboard.png")
    args = ap.parse_args()

    px_pr_mm = args.dpi / 25.4
    sq = int(round(args.square_mm * px_pr_mm))
    margin = int(round(10 * px_pr_mm))  # 10 mm hvit kant

    squares_x = args.cols + 1  # ruter = innerhjørner + 1
    squares_y = args.rows + 1
    w = margin * 2 + squares_x * sq
    h = margin * 2 + squares_y * sq

    white = (255, 255, 255)
    black = (0, 0, 0)
    row = bytearray(w * 3)
    pixels = bytearray()
    for y in range(h):
        row[:] = b""
        for x in range(w):
            in_board = (margin <= x < margin + squares_x * sq and
                       margin <= y < margin + squares_y * sq)
            dark = in_board and ((x - margin) // sq + (y - margin) // sq) % 2 == 1
            row += bytes(black if dark else white)
        pixels += row

    write_png(args.out, pixels, w, h)
    print(f"skrev {args.out}: {w}x{h} px ved {args.dpi} dpi "
          f"({squares_x}x{squares_y} ruter a {args.square_mm} mm, 10 mm kant)")
    print(f"utskriftsstørrelse: {(w / args.dpi) * 25.4:.0f} x {(h / args.dpi) * 25.4:.0f} mm "
          f"— velg 'actual size'/100 % ved utskrift")


if __name__ == "__main__":
    main()
