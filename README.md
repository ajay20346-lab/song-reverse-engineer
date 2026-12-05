# song-reverse-engineer

Extracts a song's musical skeleton (tempo, key, bar-by-bar chords, energy/section shape)
using only numpy + scipy + ffmpeg, so you can write new lyrics in the same style.

## Run
```bash
pip install -r requirements.txt   # also needs ffmpeg on PATH
python analyze.py path/to/song.mp3 --out output/analysis.json
python analyze.py song.mp3 --bpm 89   # override tempo if detection picks a wrong multiple
```

## Output (`output/analysis.json`)
tempo candidates, key candidates, one triad per bar, RMS energy per 8-bar block.

## Caveats
Chords come from simple chroma template matching, so treat them as a rough guide
(inversions, 7ths and sus chords get collapsed to triads). Audio files are git-ignored.

## Included
- `output/analysis.json` — result for the analysed track
- `lyrics/aavani_tamil.md` — original Tamil lyrics in the same mood and structure
## Next steps
- Add MIDI backing track generator
