# ftc-scores

Extracts per-match FTC scores from a recorded livestream and splits each
alliance's score into autonomous and teleop. It reads the in-match overlay
during the AUTO→TELEOP transition (auto scores) and the post-match results
screen (final score and breakdown).

Set up for the "Лига Инженеров" stream:
https://www.youtube.com/watch?v=7IL1FFmmytY (about 6 h, Qualification 1–23).

## Requirements

- [uv](https://docs.astral.sh/uv/)
- `ffmpeg` / `ffprobe` and `tesseract` on your `PATH`
- About 7 GB of free disk space for the video

## Scanning the whole stream

Run these from the repository root.

```bash
# 1. Install Python dependencies into .venv
uv sync

# 2. Download the stream: 1080p60, video only, about 6.1 GB -> data/stream.mp4
#    (10-15 min, depending on your connection)
uv run ftc-scores download

# 3. (Optional) Check the calibration on the two reference frames (Qualification 19).
#    Annotated images go to out/calibration/, and the values read are printed.
#    Expected: auto 13/13 (at 5:13:22.5), final blue 95 / red 69 (at 5:17:36).
uv run ftc-scores calibrate data/stream.mp4 --at 5:13:19 --at 5:13:22.5 --at 5:17:36

# 4. Scan the full video (about 30-35 min on 8 cores; -v prints progress)
uv run ftc-scores -v scan data/stream.mp4 --out out/full
```

When it finishes, the scan prints a summary of flagged rows and gaps. Results are
in `out/full/`:

| File | Contents |
|---|---|
| `matches.csv` | One row per match: teams, auto, final, teleop (= final − auto), breakdown (leave_park, hive, flower, garden, foul), video timestamps, flags, notes |
| `matches.xlsx` | The same table; rows with flags are highlighted |
| `report.txt` | Missing matches, missing transition or results screens, flagged rows |
| `frames/` | The annotated frame each row was read from, one for the transition and one for the results screen |
| `events.json` | Raw per-event readings, including the score at every sampled transition frame |
| `timeline.json` | Cached 1 s screen classification. Re-running with the same arguments skips the slow pass |

### Flags

| Flag | Meaning |
|---|---|
| `breakdown_mismatch` | The breakdown doesn't add up to the final score |
| `auto_gt_final` | The auto score is higher than the final score |
| `low_ocr_confidence` | Frames disagree on a value, or Tesseract confidence is low |
| `no_transition` / `no_results` | That screen was not found for the match |
| `replayed` | Several transitions had the same match name; the last one before the results screen is used |
| `results_shown_twice_differ` | The results screen was shown more than once with different scores; the last one is used |
| `teams_mismatch` | The team numbers on the overlay and the results screen differ |
| `auto_changed_during_transition` | Informational. Referees changed the auto score during the transition; the last stable value is used, and the first value is in `auto_first_seen` |

## Other useful options

```bash
# Scan only part of the video (e.g. Qualification 19), saving every sampled frame with boxes drawn
uv run ftc-scores scan data/stream.mp4 --start 5:10:00 --end 5:20:00 --out out/q19 --debug

# Run the tests (Qualification 19 ground truth)
uv run pytest
```

`scan` options: `--step` (coarse step, default 1 s), `--fine-step` (step around
transitions, default 0.25 s), `--workers` (default: CPU count − 1).

## Another stream

Crop boxes in `src/ftc_scores/layout.py` are fractions of the frame size, so other
resolutions work. A different overlay design needs new boxes and templates:

```bash
uv run ftc-scores download --url <youtube-url>
# Re-measure the boxes in layout.py, then cut new templates from frames that show
# each state (robot icon / hand icon / gamepad icon / results screen):
uv run ftc-scores make-templates data/stream.mp4 --auto H:MM:SS --transition H:MM:SS --teleop H:MM:SS --results H:MM:SS
uv run ftc-scores calibrate data/stream.mp4 --at H:MM:SS
```

## Code layout

```
src/ftc_scores/
  cli.py       subcommands: download, calibrate, make-templates, scan
  layout.py    crop boxes (fractions of the frame)
  detect.py    screen classification by template matching (templates/)
  ocr.py       preprocessing and digit-only Tesseract reads
  readers.py   reads one frame of a screen, works out which side is blue
  video.py     ffmpeg pipe for the coarse scan, OpenCV seeking for fine sampling
  scan.py      timeline, segments, sampling around transitions, voting
  pairing.py   pairs transitions with results screens, sets flags, finds gaps
  report.py    CSV / XLSX / report.txt
  debug.py     draws boxes and values on frames
tests/test_q19.py
```
