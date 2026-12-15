"""
cams.py — felles kameraabstraksjon for USB-kamera (V4L2) og Framos IR Mega (CSI-2/libcamera).

Begge kildene leverer (frame, ts_ns) der ts_ns = time.monotonic_ns() idet rammen
ble hentet ut av kameraet. Alt du trenger å vite:

    usb = USBCamera(index=0)
    framos = FramosCamera(camera_num=0)
    frame, ts = usb.read()          # nyeste ramme + tidsstempel
    usb.close(); framos.close()
"""
import threading
import time

import cv2

import select
import sys


def read_ssh_cmd():
    """
    Les én bokstav fra SSH-terminalen (stdin) uten å blokkere.
    Gjør at man kan styre c/k/u/q uten fysisk tastatur på Pi-en.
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


class USBCamera:
    """Vanlig UVC-webkamera via V4L2."""

    def __init__(self, index=0, width=1280, height=720, fps=30):
        self.cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Kunne ikke åpne USB-kamera index={index}. "
                "Finn riktig index med: v4l2-ctl --list-devices"
            )
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # lav latens
        self.label = f"USB-{index}"
        self._frame = None
        self._ts = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            ts = time.monotonic_ns()
            if ok:
                with self._lock:
                    self._frame, self._ts = frame, ts
            else:
                time.sleep(0.005)

    def read(self):
        """Returner (kopi av nyeste ramme, ts_ns) eller (None, None)."""
        with self._lock:
            if self._frame is None:
                return None, None
            return self._frame.copy(), self._ts

    def close(self):
        self._stop.set()
        self._thread.join(timeout=1.0)
        self.cap.release()


class FramosCamera:
    """Framos IR Mega (eller annen CSI-2-kameramodul) via picamera2/libcamera."""

    def __init__(self, camera_num=0, width=1280, height=720, fps=30):
        try:
            from picamera2 import Picamera2
        except ImportError as e:
            raise RuntimeError(
                "picamera2 er ikke installert: sudo apt install python3-picamera2"
            ) from e
        self.picam2 = Picamera2(camera_num)
        cfg = self.picam2.create_video_configuration(
            main={"size": (width, height), "format": "BGR888"},
            controls={"FrameRate": fps},
        )
        self.picam2.configure(cfg)
        self.picam2.start()
        self.label = f"FRAMOS-{camera_num}"
        self._frame = None
        self._ts = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while not self._stop.is_set():
            try:
                frame = self.picam2.capture_array()
                ts = time.monotonic_ns()
            except Exception:
                time.sleep(0.005)
                continue
            if frame is not None:
                if frame.ndim == 3 and frame.shape[2] == 4:  # XRGB -> BGR
                    frame = frame[:, :, :3]
                with self._lock:
                    self._frame, self._ts = frame, ts

    def read(self):
        with self._lock:
            if self._frame is None:
                return None, None
            return self._frame.copy(), self._ts

    def close(self):
        self._stop.set()
        self._thread.join(timeout=1.0)
        self.picam2.stop()


def open_pair(usb_index=0, framos_num=0, width=1280, height=720, fps=30):
    """Åpne begge kameraene. Gir nyttig feilmelding hvis ett av dem feiler."""
    usb = USBCamera(index=usb_index, width=width, height=height, fps=fps)
    try:
        framos = FramosCamera(camera_num=framos_num, width=width, height=height, fps=fps)
    except Exception:
        usb.close()
        raise
    return usb, framos


def open_usb_pair(index_a=0, index_b=1, width=1280, height=720, fps=30):
    """
    To USB-webkameraer (f.eks. C270 som deteksjonskamera + enda en webcam som
    målkamera). Reneste løsning — ingen CSI/driver-avhengigheter.
    Finn indeksene med: v4l2-ctl --list-devices
    """
    a = USBCamera(index=index_a, width=width, height=height, fps=fps)
    try:
        b = USBCamera(index=index_b, width=width, height=height, fps=fps)
    except Exception:
        a.close()
        raise
    return a, b


def open_setup(setup="usb-usb", usb_a=0, usb_b=1, csi_a=0, csi_b=1,
              width=1280, height=720, fps=30):
    """
    Åpne kameraparet etter oppsett:
      usb-usb        to USB-webkameraer   (camA=USB[usb_a], camB=USB[usb_b])
      usb-framos     USB + Framos/CSI     (camA=USB[usb_a], camB=CSI[csi_b])
      framos-framos  to Framos/CSI        (camA=CSI[csi_a], camB=CSI[csi_b])
    """
    kw = dict(width=width, height=height, fps=fps)
    if setup == "usb-usb":
        return open_usb_pair(usb_a, usb_b, **kw)
    if setup == "usb-framos":
        a = USBCamera(index=usb_a, **kw)
        try:
            b = FramosCamera(camera_num=csi_b, **kw)
        except Exception:
            a.close()
            raise
        return a, b
    if setup == "framos-framos":
        return open_csi_pair(csi_a, csi_b, **kw)
    raise ValueError(f"ukjent setup: {setup!r} (gyldige: usb-usb, usb-framos, framos-framos)")


def add_camera_args(ap):
    """Legg til felles kameraargumenter på en argparse ArgumentParser."""
    ap.add_argument("--setup", choices=["usb-usb", "usb-framos", "framos-framos"],
                    default="usb-usb",
                    help="kamerapar: to USB-webkameraer (usb-usb), webcam + Framos "
                         "(usb-framos) eller to Framos/CSI (framos-framos)")
    ap.add_argument("--usb", type=int, default=0,
                    help="USB-index for camA (finn med v4l2-ctl --list-devices)")
    ap.add_argument("--usb-b", type=int, default=1,
                    help="USB-index for camB (kun setup usb-usb)")
    ap.add_argument("--csi", type=int, default=0,
                    help="CSI-nummer for camA (kun setup framos-framos)")
    ap.add_argument("--csi-b", type=int, default=0,
                    help="CSI-nummer for camB (setup usb-framos og framos-framos)")


def open_from_args(args, width=1280, height=720, fps=30):
    """Åpne kameraparet valgt av argumentene fra add_camera_args()."""
    return open_setup(args.setup,
                      usb_a=args.usb, usb_b=args.usb_b,
                      csi_a=args.csi, csi_b=args.csi_b,
                      width=width, height=height, fps=fps)


def open_csi_pair(num_a=0, num_b=1, width=1280, height=720, fps=30):
    """
    To CSI-kameraer (f.eks. to Framos IR Mega på cam0 og cam1).
    Returnerer (kamera_a, kamera_b) — kamera_a er 'primær-/deteksjonskameraet'
    (der hvor YOLO kjører), kamera_b er 'målkameraet' som posisjonene projiseres til.
    """
    a = FramosCamera(camera_num=num_a, width=width, height=height, fps=fps)
    try:
        b = FramosCamera(camera_num=num_b, width=width, height=height, fps=fps)
    except Exception:
        a.close()
        raise
    return a, b


def read_pair(usb, framos, max_skew_ms=40, timeout_s=3.0):
    """
    Les et par med ramer tatt omtrent samtidig fra begge kameraene.
    Returnerer (frame_usb, ts_usb, frame_framos, ts_framos) eller None.
    Hvis skjevheten aldri kommer under max_skew_ms returneres det beste paret
    som finnes innen timeout (sjekk skjevheten i overlayet!).
    """
    deadline = time.monotonic() + timeout_s
    best = None
    best_skew = None
    while time.monotonic() < deadline:
        fu, tu = usb.read()
        ff, tf = framos.read()
        if fu is None or ff is None:
            time.sleep(0.005)
            continue
        skew_ms = abs(tu - tf) / 1e6
        if skew_ms <= max_skew_ms:
            return fu, tu, ff, tf
        if best_skew is None or skew_ms < best_skew:
            best = (fu, tu, ff, tf)
            best_skew = skew_ms
        time.sleep(0.002)
    return best
