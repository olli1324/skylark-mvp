#!/usr/bin/env bash
# Installerer alt som trengs på Raspberry Pi 5 (Bookworm 64-bit).
# Kjør på Pi-en:  bash install.sh
set -e

echo "=== apt-pakker ==="
sudo apt update
sudo apt install -y \
    python3-picamera2 python3-opencv python3-numpy python3-pip \
    v4l-utils python3-gpiozero

echo ""
echo "=== ultralytics (kun nødvendig for steg 6 / app med --yolo) ==="
echo "(tar 10-20 min på Pi 5 — torch er stor; hopp over med Ctrl+C hvis du"
echo " vil gjøre steg 1-5 først, og kjør linjen under manuelt senere)"
pip3 install --break-system-packages ultralytics || \
    echo "ADVARSEL: ultralytics-installasjon feilet — steg 6 fungerer ikke ennå."

echo ""
echo "Ferdig. Sjekk kameraene:"
echo "  rpicam-hello --list-cameras     (Framos IR Mega skal vises her)"
echo "  v4l2-ctl --list-devices         (USB-kameraet skal vises her)"
