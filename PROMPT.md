I want a Python tool that pulls per-match FTC scores out of a recorded livestream
and splits each alliance's score into autonomous and teleop. The official results
aren't on FTC Events or any other public site, so the stream is the only source.

VIDEO
https://www.youtube.com/watch?v=7IL1FFmmytY  (about 6 hours, Russian-language event
"Лига Инженеров", 23 qualification matches plus whatever playoffs follow)
Download with yt-dlp at 720p or 1080p, video only.

THE TWO SCREENS TO READ (the layout stays the same for the whole stream)

1. In-match overlay, during the AUTO -> TELEOP transition
   Example: video time 5:13:19, Qualification 19.
   - A bar along the bottom of the frame. Header row: event logo, Russian event name,
     then "Qualification 19 of 23" on the right.
   - Score row, left to right: blue-side indicators (lock icon, "0 /4" counter),
     blue team numbers stacked in yellow boxes (18742, 11044), "Blue" with a big
     score (13), a white center box with the match timer (0:03) and a HAND icon
     above it, "Red" with a big score (16), red team numbers (33689, 33333),
     red-side indicators.
   - The hand icon appears to mark the transition period (FTC: 30 s auto, then an
     8 s transition, then 2:00 teleop). Check what icon or state the timer box shows
     during auto and during teleop, and use that to find the transition reliably.
   - The scores shown during the transition are the auto scores. Referees can
     still be entering points early in the transition, so read the LAST stable
     value before teleop starts, not the first one.

2. Post-match results screen
   Example: video time 5:17:36, Qualification 19.
   - Full-screen. Top: "Qualification 19 of 23". BLUE IS ON THE LEFT, RED ON THE RIGHT.
   - "Blue" final score 95, "Red" final score 69.
   - A center table with the blue value in the left column, the label in the middle
     and the red value in the right column:
       LEAVE & PARK 23 | 23
       HIVE         72 | 44
       FLOWER        0 | 0
       GARDEN        0 | 2
       FOUL          0 | 0
     (Check: 23+72+0+0+0 = 95 and 23+44+0+2+0 = 69.)
   - Team numbers with ranking-point badges, a "WINNER" box, and a ranking-points
     icon row.
   - This screen does NOT split auto and teleop, which is why I need screen 1 as well.

GROUND TRUTH FOR TESTING (Qualification 19)
  Transition (~5:13:19): Blue 13, Red 16 (the timer shows 0:03 here; the final
  transition value may differ slightly, so check the frames up to 0:00).
  Final: Blue 95 (23/72/0/0/0), Red 69 (23/44/0/2/0).
  Teams: Blue 18742 + 11044, Red 33689 + 33333.
Before running the whole video, extract frames around both timestamps and get these
exact numbers out.

APPROACH I WANT
- Don't OCR the whole frame. A previous attempt with full-frame Tesseract misread
  "72" as "v2" on the light table background. Instead:
  * Detect which screen is showing cheaply, e.g. by template-matching a small fixed
    region (the "Qualification" header bar, the hand icon, the results-table
    labels) against reference crops taken from real frames.
  * Define fixed crop boxes for each number (as fractions of frame width/height, so
    resolution doesn't matter). Read them with digit-only OCR (Tesseract
    --psm 7 with a 0-9 whitelist, or EasyOCR with an allowlist), after upscaling
    and thresholding. White text on red/blue and dark text on white need different
    preprocessing.
  * Add a --debug mode that saves frames with the crop boxes drawn on them, so I
    can check the calibration.
- Scan at ~1 s steps to find matches. Sample more finely (~0.25 s) around each
  transition.
- Read the match name ("Qualification N of M", plus whatever playoffs are called)
  from the header on both screens, and use it to pair each transition with its
  results screen. Handle replayed matches, missing results screens and repeated
  results screens, and report any gaps.
- For each value, read several frames and take the majority vote.

OUTPUT
CSV (and an .xlsx if it's easy), one row per match:
  match, blue_teams, red_teams,
  blue_auto, red_auto,                       (from the transition screen)
  blue_final, red_final,                     (from the results screen)
  blue_teleop = final - auto, red_teleop,    (includes endgame and fouls)
  per-element breakdown for both alliances: leave_park, hive, flower, garden, foul,
  video timestamps of the transition and results frames used,
  flags: breakdown doesn't add up to final, auto > final, low OCR confidence,
         no transition found, no results screen found.
Also save the frames each row was read from to a folder, so any flagged row can be
checked by eye.

Notes
- My screenshots were taken in the browser, so the YouTube progress bar covers part
  of the score bar. The downloaded video won't have that, so calibrate on frames
  taken from the actual video file.
- The auto scores from the live overlay are unofficial. Referees can still change
  them after the match, so keep that in mind if anything doesn't add up.
- Start by downloading the video and checking the two example timestamps. Show me
  the crop calibration on those frames before running the full 6 hours.