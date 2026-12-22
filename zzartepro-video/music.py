# Musica originale per il video di ZZArtePro (sintesi, nessun campione esterno)
import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve
import wave

SR = 44100
BPM = 110.0
BEAT = 60.0 / BPM
BAR = 4 * BEAT
DUR = 55.0
N = int(SR * DUR)
rng = np.random.default_rng(7)

L = np.zeros(N); R = np.zeros(N)
send = np.zeros(N)  # mandata al riverbero (mono)

def hz(m): return 440.0 * 2 ** ((m - 69) / 12)

def add(sig, t0, pan=0.0, gain=1.0, rev=0.0):
    i = int(t0 * SR)
    if i >= N: return
    s = sig[: N - i] * gain
    l = np.cos((pan + 1) * np.pi / 4); r = np.sin((pan + 1) * np.pi / 4)
    L[i:i + len(s)] += s * l * 1.414
    R[i:i + len(s)] += s * r * 1.414
    send[i:i + len(s)] += s * rev

def env_adsr(n, a, d, s, r_len):
    e = np.ones(n) * s
    na, nd = int(a * SR), int(d * SR)
    na = min(na, n); e[:na] = np.linspace(0, 1, na, endpoint=False)
    nd = min(nd, n - na)
    if nd > 0: e[na:na + nd] = np.linspace(1, s, nd)
    nr = int(r_len * SR)
    if nr > 0 and nr < n: e[-nr:] *= np.linspace(1, 0, nr)
    return e

def lp(x, fc, order=2):
    return sosfilt(butter(order, min(fc, SR * 0.45), 'low', fs=SR, output='sos'), x)

def hp(x, fc, order=2):
    return sosfilt(butter(order, fc, 'high', fs=SR, output='sos'), x)

def saw(f, n, ph=0.0):
    t = np.arange(n) / SR
    return 2 * np.mod(f * t + ph, 1.0) - 1

# ---------------- strumenti ----------------
def pad(notes, dur, cutoff):
    n = int((dur + 0.8) * SR)
    s = np.zeros(n)
    for m in notes:
        for d in (-0.08, 0.0, 0.07):
            s += saw(hz(m) * 2 ** (d / 12), n, ph=rng.random())
    s = lp(s / (3 * len(notes)), cutoff, 2)
    return s * env_adsr(n, 0.35, 0.3, 0.85, 0.8)

def pluck(m, length=0.5, bright=1.0):
    n = int(length * SR); t = np.arange(n) / SR
    f = hz(m); s = np.zeros(n)
    for k in range(1, 7):
        if f * k > 15000: break
        s += np.sin(2 * np.pi * f * k * t) / k ** (1.3 / bright) * np.exp(-t * (5 + 4 * k))
    s *= np.minimum(1, t / 0.003)
    return s * 0.5

def bell(m, length=2.5):
    n = int(length * SR); t = np.arange(n) / SR; f = hz(m)
    s = (np.sin(2 * np.pi * f * t) + 0.35 * np.sin(2 * np.pi * f * 2.76 * t) * np.exp(-t * 3) + 0.2 * np.sin(2 * np.pi * f * 5.4 * t) * np.exp(-t * 6))
    return s * np.exp(-t * 1.6) * np.minimum(1, t / 0.004) * 0.35

def bass(m, length):
    n = int(length * SR); t = np.arange(n) / SR; f = hz(m)
    s = np.sin(2 * np.pi * f * t) + 0.25 * np.sin(2 * np.pi * 2 * f * t)
    s = np.tanh(1.6 * s) * np.exp(-t * 2.2) * np.minimum(1, t / 0.005)
    rel = min(n, int(0.03 * SR)); s[-rel:] *= np.linspace(1, 0, rel)
    return s * 0.5

def kick():
    n = int(0.45 * SR); t = np.arange(n) / SR
    f = 45 + 95 * np.exp(-t * 28)
    ph = 2 * np.pi * np.cumsum(f) / SR
    return np.sin(ph) * np.exp(-t * 7.5) * 0.9

def clap():
    n = int(0.3 * SR); t = np.arange(n) / SR
    s = rng.standard_normal(n)
    s = hp(lp(s, 5200), 900)
    e = np.exp(-t * 22) + 0.6 * np.exp(-((t - 0.012) ** 2) / 0.00002)
    return s * e * 0.35

def hat(open_=False):
    n = int((0.25 if open_ else 0.07) * SR); t = np.arange(n) / SR
    s = hp(rng.standard_normal(n), 7500, 3)
    return s * np.exp(-t * (14 if open_ else 60)) * 0.18

def riser(length):
    n = int(length * SR); t = np.arange(n) / SR
    s = rng.standard_normal(n)
    out = np.zeros(n); seg = 2048
    for i in range(0, n, seg):
        fc = 500 + 7000 * (i / n) ** 2
        out[i:i + seg] = lp(s[i:i + seg], fc)
    return out * (t / length) ** 2 * 0.25

# ---------------- armonia ----------------
# I – vi – IV – V in Do maggiore, con settime morbide
CH = [
    ([48], [60, 64, 67, 71]),  # Cmaj7
    ([45], [57, 60, 64, 67]),  # Am7
    ([41], [57, 60, 65, 69]),  # Fmaj7 (voicing alto)
    ([43], [59, 62, 67, 69]),  # G6 / Gadd9
]
ARP = [0, 2, 1, 3, 2, 1, 3, 2]  # indici sulle note dell'accordo (+12)

bars = int(np.ceil(DUR / BAR))
END_BAR = 22  # da qui: chiusura
for b in range(bars):
    t0 = b * BAR
    if t0 >= DUR: break
    root, chord = CH[b % 4]
    final = b >= END_BAR
    # pad: si apre lentamente nell'intro
    cutoff = 900 + 2600 * min(1, b / 4) if not final else 1800
    if b < END_BAR + 1:
        add(pad(chord, BAR, cutoff), t0, 0, 0.32, rev=0.35)
    # arpeggio pluck in sedicesimi (ottavi nell'intro)
    step = BEAT / 4 if b >= 4 else BEAT / 2
    if not final:
        k = 0
        while k * step < BAR - 1e-6:
            m = chord[ARP[k % 8] % 4] + 12
            if b >= 4 and k % 4 == 3: m = chord[(ARP[k % 8] + 1) % 4] + 24
            add(pluck(m, 0.45, 1.0 if b >= 4 else 0.7), t0 + k * step, pan=(-0.45 if k % 2 else 0.45), gain=0.33 if b >= 4 else 0.38, rev=0.25)
            k += 1
    # basso e batteria dalla battuta 4 (~8.7 s, inizio della scena 2)
    if 4 <= b < END_BAR:
        for k in range(8):
            if k in (0, 3, 4, 6):
                add(bass(root[0] + (12 if k == 6 else 0), BEAT / 2 * (1.5 if k == 0 else 0.95)), t0 + k * BEAT / 2, 0, 0.55)
        for k in range(4):
            if k in (0, 2) or (b % 4 == 3 and k == 3):
                add(kick(), t0 + k * BEAT, 0, 0.55)
            if k in (1, 3):
                add(clap(), t0 + k * BEAT, 0.05, 0.4, rev=0.15)
        for k in range(8):
            add(hat(open_=(k % 4 == 2)), t0 + k * BEAT / 2 + (0.012 if k % 2 else 0), pan=0.3, gain=0.7 if k % 2 else 1.0)
    # campanella sull'inizio di ogni frase
    if b % 4 == 0 and not final:
        add(bell(chord[3] + 12), t0, -0.2, 0.5, rev=0.5)

# riser prima dell'entrata della batteria e della chiusura
add(riser(2.0), 4 * BAR - 2.0, 0, 0.8, rev=0.2)
add(riser(1.6), END_BAR * BAR - 1.6, 0, 0.7, rev=0.2)
# chiusura: accordo finale lungo + campanelle
tE = END_BAR * BAR
add(kick(), tE, 0, 0.5)
fin = pad([60, 64, 67, 71, 74], DUR - tE + 0.5, 2200)
add(fin, tE, 0, 0.36, rev=0.5)
add(bass(36, 3.0), tE, 0, 0.6)
for i, m in enumerate([72, 76, 79, 83, 84]):
    add(bell(m, 3.0), tE + 0.25 + i * BEAT / 2, (-0.4 + 0.2 * i), 0.45, rev=0.6)

# ---------------- riverbero ----------------
irn = int(2.2 * SR); t = np.arange(irn) / SR
ir = rng.standard_normal(irn) * np.exp(-t * 2.6)
ir = lp(ir, 6000); ir /= np.sqrt(np.sum(ir ** 2))
wet = fftconvolve(hp(send, 200), ir)[:N] * 0.35
pre = int(0.02 * SR)
L[pre:] += wet[:-pre]; R[pre:] += np.roll(wet, int(0.011 * SR))[:-pre]

# ---------------- master ----------------
mix = np.stack([L, R], 1)
mix = hp(mix.T, 30).T
t = np.arange(N) / SR
fade = np.ones(N)
fade[t < 0.6] = t[t < 0.6] / 0.6
fo = t > DUR - 2.5
fade[fo] = ((DUR - t[fo]) / 2.5) ** 1.5
mix *= fade[:, None]
mix = np.tanh(mix * 1.1) / np.tanh(1.1)
mix /= np.max(np.abs(mix)) / 0.89
pcm = (mix * 32767).astype('<i2')
with wave.open('/home/claude/vid/musica.wav', 'wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm.tobytes())
print('ok', DUR, 'bar', BAR, 'drums at', 4 * BAR, 'ending at', END_BAR * BAR)
