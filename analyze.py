#!/usr/bin/env python3
"""Reverse-engineer the musical skeleton of a song: tempo, key, chords, sections.
Needs: ffmpeg on PATH, numpy, scipy.   Usage: python analyze.py song.mp3 [--out output/analysis.json]
"""
import argparse, json, subprocess, tempfile, os
import numpy as np
from scipy.signal import find_peaks

SR, WIN, HOP = 11025, 4096, 1024
NOTES = ['C','Db','D','Eb','E','F','F#','G','Ab','A','Bb','B']
KS_MAJ = np.array([6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88])
KS_MIN = np.array([6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17])

def load(path):
    with tempfile.TemporaryDirectory() as d:
        raw = os.path.join(d, "a.raw")
        subprocess.run(["ffmpeg","-v","error","-y","-i",path,"-ac","1","-ar",str(SR),"-f","f32le",raw], check=True)
        return np.fromfile(raw, dtype=np.float32)

def stft_mag(y, win=WIN, hop=HOP):
    w = np.hanning(win)
    n = 1 + (len(y)-win)//hop
    idx = np.arange(win)[None,:] + hop*np.arange(n)[:,None]
    return np.abs(np.fft.rfft(y[idx]*w, axis=1))

def chroma_from_mag(S, win=WIN):
    freqs = np.fft.rfftfreq(win, 1/SR)
    ok = (freqs > 65) & (freqs < 2000)
    pc = (np.round(12*np.log2(freqs[ok]/440)+69).astype(int)) % 12
    C = np.zeros((S.shape[0], 12))
    for k in range(12):
        C[:, k] = S[:, ok][:, pc == k].sum(axis=1)
    return C

def tempo(y, hop=256, win=1024):
    w = np.hanning(win); n = 1 + (len(y)-win)//hop
    idx = np.arange(win)[None,:] + hop*np.arange(n)[:,None]
    S = np.abs(np.fft.rfft(y[idx]*w, axis=1))
    flux = np.maximum(np.diff(np.log1p(S*10), axis=0), 0).sum(axis=1); flux -= flux.mean()
    ac = np.correlate(flux, flux, 'full')[len(flux)-1:]
    fps = SR/hop; lo, hi = int(fps*60/180), int(fps*60/60)
    seg = ac[lo:hi]; pk, _ = find_peaks(seg)
    top = sorted(pk, key=lambda p: -seg[p])[:3]
    return [round(60*fps/(p+lo), 1) for p in top]

def key_of(chroma_mean):
    res = []
    for i in range(12):
        res.append((np.corrcoef(chroma_mean, np.roll(KS_MAJ,i))[0,1], f"{NOTES[i]} major"))
        res.append((np.corrcoef(chroma_mean, np.roll(KS_MIN,i))[0,1], f"{NOTES[i]} minor"))
    return sorted(res, reverse=True)[:3]

def triad_templates():
    T, names = [], []
    for r in range(12):
        for q, third in (("", 4), ("m", 3)):
            v = np.zeros(12); v[[r, (r+third)%12, (r+7)%12]] = 1
            T.append(v/np.linalg.norm(v)); names.append(NOTES[r]+q)
    return np.array(T), names

def chords_per_bar(C, bpm, beats_per_bar=4):
    T, names = triad_templates()
    sec_per_frame = HOP/SR
    bar_sec = 60/bpm*beats_per_bar
    n_bars = int(len(C)*sec_per_frame // bar_sec)
    out = []
    for b in range(n_bars):
        a, z = int(b*bar_sec/sec_per_frame), int((b+1)*bar_sec/sec_per_frame)
        v = C[a:z].mean(axis=0); v = v/(np.linalg.norm(v)+1e-9)
        out.append(names[int(np.argmax(T@v))])
    return out, bar_sec

def sections(y, bar_sec, bars=8):
    hop = int(bar_sec*bars*SR)
    return [round(float(np.sqrt((y[i:i+hop]**2).mean())), 3) for i in range(0, len(y), hop)]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("audio"); ap.add_argument("--out", default="output/analysis.json")
    ap.add_argument("--bpm", type=float, help="override detected tempo")
    a = ap.parse_args()
    y = load(a.audio)
    cands = tempo(y); bpm = a.bpm or cands[0]
    C = chroma_from_mag(stft_mag(y))
    chords, bar_sec = chords_per_bar(C, bpm)
    res = {"file": os.path.basename(a.audio), "duration_sec": round(len(y)/SR,1),
           "tempo_candidates_bpm": cands, "tempo_used": bpm,
           "key_candidates": [(round(float(s),3), k) for s, k in key_of(C.mean(axis=0))],
           "bar_seconds": round(bar_sec,2), "chords_per_bar": chords,
           "energy_per_8_bars": sections(y, bar_sec)}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out,"w"), indent=2); print(json.dumps(res, indent=2))
