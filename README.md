# Skylark MVP — to kameraer på én Raspberry Pi 5

Fysisk MVP for å avklare problemstillingene rundt kameraene:
**detektér et objekt (bil) i USB-kameraet → systemet vet hvor det er i
Framos IR Mega-bildet.** Metoden er samme prinsipp som i AMOT-papiret
(arXiv:2202.10881): homografi/invers projeksjon av bakkeplanet mellom
kameraene.

## Filstruktur

```
skylark-mvp/
├── cams.py                  felles kameraabstraksjon (USB + Framos, tidsstempler)
├── scripts/
│   ├── 01_preview.py        begge kameraer i live — fps + tidsavvik
│   ├── 02_sync_led.py      LED-test: måler synkroniseringsavviket i ms
│   ├── 03_intrinsics.py    intrinsisk kalibrering per kamera (sjakkbrett)
│   ├── 04_homography.py    homografi USB→Framos (klikk teipkryss)
│   ├── 05_click_map.py     klikk i USB → markør i Framos (MVP-bevis)
│   ├── 06_yolo_track.py     YOLO i USB → posisjoner i Framos
│   └── 07_app.py            alt i ett: live + kalibrering via UI-knapp,
│                           tast 'k' eller FYSISK GPIO-knapp (hold 2 s)
├── tools/make_chessboard.py genererer kalibreringsbrett (ingen avhengigheter)
├── calib/                  output: intrinsics, homography.npz, sync_offset.json
└── install.sh
```

`07_app.py` er driftsversionen: kalibrering kan trigges **fra UI-en
(«KALIBRER»-knapp), med tast `k`, eller med en fysisk knapp på GPIO 17 —
trykk og hold i 2 sekunder.** Knappen kobles mellom GPIO17 og GND (intern
pull-up, ingen motstand nødvendig). Bytt pinne med `--gpio <n>`.

## Kamera-oppsett (oppdatert)

Alle skriptene velger kamerapar med `--setup`:

| `--setup` | camA (deteksjon) | camB (mål) |
|-----------|------------------|------------|
| `usb-usb` (standard) | USB-webcam `--usb 8` | USB-webcam `--usb-b 10` |
| `usb-framos` | USB-webcam `--usb 8` | Framos/CSI `--csi-b 0` |
| `framos-framos` | Framos/CSI `--csi 0` | Framos/CSI `--csi-b 1` |

USB-indekser finnes med `v4l2-ctl --list-devices`, CSI-numre med
`rpicam-hello --list-cameras`. Eksempel: `python3 scripts/07_app.py
--setup usb-usb --usb 8 --usb-b 10`.

## Før du starter (på Mac-en)

1. Skriv SD-kortet med Raspberry Pi Imager — **Raspberry Pi OS Bookworm,
   64-bit**. Åpne tannhjul-innstillingene og sett brukernavn/passord,
   Wi-Fi og aktiver SSH *før* du skriver, så slipper du skjerm+keyboard.
2. Kopier over pakken:
   `scp -r ~/skylark-mvp <bruker>@raspberrypi.local:~`
3. Print sjakkbrettet: kjør `python3 tools/make_chessboard.py` på Mac-en
   (fungerer uten installasjon), skriv ut i 100 %, lim på noe flatt.

## Oppsett på Pi-en

```bash
cd ~/skylark-mvp
bash install.sh

# verifiser at kameraene er synlige:
rpicam-hello --list-cameras   # Framos IR Mega skal listes (CSI-2 port 0 eller 1)
v4l2-ctl --list-devices       # USB-kameraet skal listes (husk index)
```

Fysisk: Framos-modulen i én av de to CSI-portene (22-pin FPC). USB-kameraet
i en USB-port. Feste begge godt — de skal ikke røres etter kalibrering.
Justér fokus på 8 mm-linsen (skru på fronten) mens du ser steg 1-preview.

## DAGPLAN — alt i dag

**Kl. ~0:00 — bekreft strømmene (10 min)**
```bash
python3 scripts/01_preview.py
```
Noter: par-fps, snitt/maks tidsavvik. Justér `--width/--height` ned hvis
det hakker.

**Kl. ~0:15 — synkroniseringsmåling (15 min)**
```bash
python3 scripts/02_sync_led.py
```
Mørkt rom, blink lommelykt mot begge, 1 gang/sek i 15 sek.
Resultat → `calib/sync_offset.json`. **Funn 1:** hvor stor er skjevheten,
og betyr den noe for Skylark-bruken? (bil i 50 km/h = 14 m/s → 10 ms = 14 cm)

**Kl. ~0:30 — intrinsisk kalibrering (20 min, valgfri men anbefalt)**
```bash
python3 scripts/03_intrinsics.py --camera usb
python3 scripts/03_intrinsics.py --camera framos
```
15–25 bilder per kamera, mange vinkler. **Funn 2:** reprojeksjonsfeil
(mål < 0.5 px). I IR/mørke: ser Framos brettet i det hele tatt?

**Kl. ~1:00 — homografi (30 min, hjertet i MVP)**
```bash
python3 scripts/04_homography.py
```
Legg 6–10 teipkryss PÅ BAKKEN i det overlappende synsfeltet. Klikk kryss i
usb-vinduet, deretter samme kryss i framos-vinduet. Lagre med `s`.
**Funn 3:** reprojeksjonsfeil (px), og hvor mye vokser den når du vipper
lett på stativet? (dette avgjør re-kalibreringsbehov / stivhetskrav til rigg)

**Kl. ~1:30 — MVP-beviset**
```bash
python3 scripts/05_click_map.py
```
Klikk på et punkt på bakken i USB-bildet → markør + zoom i Framos-bildet.
La en bil (eller en som går) passere og klikk på den.

**Kl. ~1:45 — full pipeline + fysisk knapp**
Monter knapp mellom GPIO17 og GND, deretter:
```bash
python3 scripts/07_app.py            # live + klikk-mapping
python3 scripts/07_app.py --yolo     # + YOLOv8n automatisk (krever ultralytics)
```
Test re-kalibrering i UI: trykk KALIBRER, legg nye teipkryss, LAGRE —
og se at mappingen fortsatt stemmer. **Funn 4:** hvor lang tid tar en
re-kalibrering i praksis? God nok til Skylark-drift?

**Kl. ~2:15 — (hvis ultralytics er ferdig installert)**
```bash
python3 scripts/06_yolo_track.py
```
**Funn 5:** YOLO-fps på Pi 5, og treffer IR-kameraet natt-objektene der
USB-kameraet er blind? (homografien gjelder bakkeplanet — bunn-punktet av
bbox er alltid på bakken, derfor virker det også i mørket)

## Funn-dokumentasjon (fyll ut)

| # | Spørsmål | Resultat | Konsekvens for Skylark |
|---|----------|----------|------------------------|
| 1 | tidsavvik ms | | |
| 2 | intrinsics-feil px | | |
| 3 | homografi-feil px / stivhet | | |
| 4 | re-kalibreringstid | | |
| 5 | YOLO-fps / IR-nattsyn | | |

## Feilsøking

- **Framos vises ikke:** sjekk FPC-kabelretning (kontakter bort fra
  ethernet-porten), `rpicam-hello --list-cameras`. Prøv `--framos 1` hvis
  Pi-en har flere kameraer. Formatet i `cams.py` er BGR888 — bytt til
  YUV420 hvis modulen krever det.
- **USB-kamera feil index:** `v4l2-ctl --list-devices`, prøv `--usb 1` osv.
- **IR-bildet svart:** 8 mm-linsen har justerbar iris/fokus — åpne og
  sjekk at IR-lys finnes (IR-Mega trenger litt IR-belysning i full mørke).
- **Klikk-mapping feil i kantene:** homografien gjelder BAKKEPLANET —
  punkter høyt oppe (på vegger, i trær) vil alltid avvike.
- **GPIO-knapp virker ikke:** `sudo apt install python3-gpiozero`; bryter
  skal gå GPIO17↔GND; hold i 2 sekunder (hold_time).
- **ultralytics treg å installere:** det er torch (~800 MB). Kjør steg 1–5
  først; pip-installasjonen kan gå i bakgrunnen.

## Neste steg etter MVP (Skylark-skalering)

- Kalibrering per kameraparring i egen `calib/*.yaml` (allerede npz per
  parring — bare navngi: `homography_cam0_cam1.npz`).
- Sync-offset fra `calib/sync_offset.json` kan brukes aktivt til å
  kompensere paring (dropp par med |skew| > grense).
- Hvis kameraene skal bevege seg (PTZ/mast): lagre R/t per posisjon eller
  måle posisjon med IMU/encoder — da må homografi regnes per posisjon,
  nøyaktig som AMOT-papiret gjør med kjent kamerapose per steg.
