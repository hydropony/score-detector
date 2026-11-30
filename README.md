# ftc-scores

Extracts per-match FTC scores (auto / teleop / final + breakdown) from a recorded
livestream, using the in-match overlay during the AUTO→TELEOP transition and the
post-match results screen.

```bash
uv sync
uv run ftc-scores download                                   # -> data/stream.mp4 (1080p, video only)
uv run ftc-scores calibrate data/stream.mp4 --at 5:13:19 --at 5:17:36   # boxes + reads -> out/calibration
uv run ftc-scores scan data/stream.mp4 --out out [--start 5:10:00 --end 5:20:00] [--debug]
uv run pytest
```

Outputs in `out/`: `matches.csv`, `matches.xlsx` (flagged rows highlighted),
`report.txt` (gaps, flags), `frames/` (annotated evidence frame per row),
`events.json` (raw per-event reads), `timeline.json` (cached coarse scan),
`debug/` (every sampled frame with boxes, with `--debug`).

Requires `tesseract` and `ffmpeg` on PATH. If the overlay design changes,
re-measure `layout.py` and re-cut templates with `ftc-scores make-templates`.
