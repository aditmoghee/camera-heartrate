# Webcam Heart Rate Monitor

A lightweight, non-clinical Python app that estimates a person's resting heart rate from a standard webcam using remote photoplethysmography (rPPG) and presents it in a plain-language interface.

> **Disclaimer:** Casual wellness and demo tool only. Not intended for medical diagnosis, monitoring, or clinical decisions.

## What It Does
- **Camera-based pulse estimation:** Tracks forehead and cheek regions with smooth box stabilization and extracts a pulse signal using Plane-Orthogonal-to-Skin (POS) projection, resampling, zero-phase bandpass filtering, and outlier-resistant tracking (`final.py`).
- **Jargon-free HUD:** Shows BPM, a casual zone label (`Low`, `Calm`, `Elevated`), reading confidence (`Steady`, `Fair`, `Weak`), a pulsing beat dot, reading progress, and an optional toggleable pulse wave (`h`).
- **Helpful nudges & guards:** Warns on `TOO DARK`, `BRIGHT BACKLIGHT`, `MOVE CLOSER`, and `HOLD STILL`, skips motion jumps, and auto-pauses when you step away.
- **Everyday controls:**
  - `b` — Set/refresh personal baseline
  - `h` — Toggle live pulse wave
  - `c` — Save a snapshot PNG
  - `p` — Pause / resume
  - `r` — Restart reading window
  - `d` — Toggle demo test pulse
  - `q` — Quit and print session summary
- **Session records & charts:** Optional CSV logs, plain-text reports, JSON summaries, an append-only `history.csv`, `--no-save` privacy mode, and `plot_session.py` to render BPM-over-time charts.

## Project Structure
- `final.py` — Signal extraction, filtering, BPM estimation, clarity labels, and `BPMTracker`
- `run.py` — Camera fallback, face/ROI tracking, HUD, hotkeys, logging, and exports
- `plot_session.py` — Generates a PNG heart-rate chart from a saved CSV
- `config.json` — Optional default settings (`camera`, `duration`, `min_clarity`, `buffer_sec`, paths)

## Quick Start
```bash
pip install opencv-python numpy scipy matplotlib
python run.py --demo
