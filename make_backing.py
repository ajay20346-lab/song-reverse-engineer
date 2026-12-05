#!/usr/bin/env python3
"""Render an instrumental backing track (pads + bass + soft beat) from analysis.json.
Needs: numpy, scipy, ffmpeg (for mp3).  Usage:
    python make_backing.py output/analysis.json --out output/backing.mp3
"""
import argparse, json, os, subprocess
import numpy as np
from scipy.io import wavfile

SR = 44100
NOTES = {'C':0,'Db':1,'D':2,'Eb':3,'E':4,'F':5,'F#':6,'G':7,'Ab':8,'A':9,'Bb':10,'B':11}

def chord_notes(name):
    root = name[:-1] if name.endswith('m') else name
    minor = name.endswith('m')
    r = NOTES[root]
    return r, [r, r + (3 if minor else 4), r + 7]

def midi_hz(m): return 440.0 * 2 ** ((m - 69) / 12)

def tone(freq, n, detune=(0.0, 0.004, -0.004)):
    t = np.arange(n) / SR
    return sum(np.sin(2*np.pi*freq*(1+d)*t) + 0.3*np.sin(4*np.pi*freq*(1+d)*t) for d in detune) / len(detune)

def envelope(n, attack=0.6, release=0.8):
    a, r = int(attack*SR), int(release*SR)
    e = np.ones(n); a = min(a, n//2); r = min(r, n//2)
    e[:a] = np.linspace(0, 1, a); e[-r:] = np.linspace(1, 0, r)
    return e

def kick(n=int(0.3*SR)):
    t = np.arange(n)/SR
    return np.sin(2*np.pi*(55 + 90*np.exp(-t*30))*t) * np.exp(-t*12)

def hat(n=int(0.05*SR)):
    return np.random.default_rng(1).standard_normal(n) * np.exp(-np.arange(n)/SR*90)

def render(chords, bpm, loud_curve):
    beat = 60/bpm; bar = int(beat*4*SR)
    out = np.zeros(bar*len(chords) + SR*2)
    for i, c in enumerate(chords):
        root, notes = chord_notes(c)
        s = i*bar
        gain = loud_curve[min(i*len(loud_curve)//len(chords), len(loud_curve)-1)]
        pad = sum(tone(midi_hz(60 + ((n - 60) % 12 if n >= 60 else n % 12) + (0 if n % 12 >= 5 else 12)), bar + SR) for n in notes)
        out[s:s+len(pad)] += pad * envelope(len(pad)) * 0.12 * gain
        bass = tone(midi_hz(36 + root % 12 + (12 if root % 12 < 5 else 0)), bar) * envelope(bar, 0.05, 0.4)
        out[s:s+bar] += bass * 0.22 * gain
        for b in range(4):                      # soft kick on 1 & 3, hat on offbeats
            p = s + int(b*beat*SR)
            if b in (0, 2) and i >= 4:
                k = kick(); out[p:p+len(k)] += k * 0.35 * gain
            h = hat(); q = p + int(beat*SR/2); out[q:q+len(h)] += h * 0.05 * gain
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("analysis"); ap.add_argument("--out", default="output/backing.mp3")
    ap.add_argument("--bpm", type=float)
    a = ap.parse_args()
    d = json.load(open(a.analysis))
    bpm = a.bpm or d["tempo_used"]
    energy = np.array(d["energy_per_8_bars"]); curve = 0.35 + 0.65*energy/energy.max()
    audio = render(d["chords_per_bar"], bpm, curve)
    audio = audio/np.max(np.abs(audio))*0.85
    wav = os.path.splitext(a.out)[0] + ".wav"
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    wavfile.write(wav, SR, (audio*32767).astype(np.int16))
    subprocess.run(["ffmpeg","-v","error","-y","-i",wav,"-b:a","192k",a.out], check=True)
    os.remove(wav); print(f"wrote {a.out}  ({len(audio)/SR:.0f}s at {bpm} BPM)")
