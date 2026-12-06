"""Render the website thumbnail for Sculpting the Latent Space as a looping animated WebP.

Data: the two real MNIST training runs (2 latents, lambda = 20) replayed in the SDM talk, slide 12, and in the
explainer video v2 (mmd_data.js): codes of the same 500 test images at 78 logged steps, quantised to bytes.
Run 1 fits an 8-Gaussian-blob prior, run 2 a ring prior. Prior samples are drawn faint amber; codes violet.
Usage: python render_sculpt_thumb.py <mmd_data.js> <out.webp> [preview_dir]
"""
import base64, json, sys, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

src, out = sys.argv[1], sys.argv[2]
prev = sys.argv[3] if len(sys.argv) > 3 else None
s = open(src).read()
runs = json.loads(s[s.index('['):s.rindex(']') + 1])

OUT = 400            # output px (square); shown at ~200-230 css px on the home page
SS = 3               # supersampling factor
W = OUT * SS
FPS = 15
EXT = 3.45           # data half-extent shown (talk panel: +-3.39)
LABEL_H = 0          # label drawn inside the square
BG = np.array([255, 255, 255], float)
VIO = np.array([0x5B, 0x3F, 0xA8], float)
AMB = np.array([0xB4, 0x53, 0x09], float)
GRID = (0xE6, 0xE2, 0xD8)
A_CODE, A_PRIOR = 0.72, 0.28
R_CODE, R_PRIOR = 2.9 * SS, 2.5 * SS

U = lambda b: b.astype(float) / 255 * 6.4 - 3.2
def to_px(xy):
    sc = (W / 2) / EXT
    return np.stack([W / 2 + xy[:, 0] * sc, W / 2 - xy[:, 1] * sc], 1)

def stamp(r):
    k = int(np.ceil(r)) + 1
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    d = np.sqrt(xx ** 2 + yy ** 2)
    return np.clip(r + 0.5 - d, 0, 1), k     # anti-aliased disc coverage

ST_C, KC = stamp(R_CODE)
ST_P, KP = stamp(R_PRIOR)

def splat(px, st, k):
    """Per-pixel 'transparency product' for overlapping discs: returns prod(1 - a*cov) with a applied later."""
    acc = np.zeros((W + 2 * k + 2, W + 2 * k + 2))
    ix = np.round(px).astype(int) + k
    for (x, y) in ix:
        if 0 <= x < W + k and 0 <= y < W + k:
            acc[y - k:y + k + 1, x - k:x + k + 1] += st
    return acc[k:k + W, k:k + W]

def compose(prior_xy, code_xy, a_prior, a_code):
    img = np.tile(BG, (W, W, 1))
    if a_prior > 0:
        cov = splat(to_px(prior_xy), ST_P, KP)
        t = (1 - A_PRIOR * a_prior) ** cov
        img = img * t[..., None] + AMB * (1 - t[..., None])
    if a_code > 0:
        cov = splat(to_px(code_xy), ST_C, KC)
        t = (1 - A_CODE * a_code) ** cov
        img = img * t[..., None] + VIO * (1 - t[..., None])
    return img

def axes_layer():
    im = Image.new('RGBA', (W, W), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    m = int(W * 0.03)
    d.line([(m, W // 2), (W - m, W // 2)], fill=GRID + (255,), width=SS)
    d.line([(W // 2, m), (W // 2, W - m)], fill=GRID + (255,), width=SS)
    return im
AX = axes_layer()

FONT = None
for f in ['/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf']:
    if os.path.exists(f):
        FONT = ImageFont.truetype(f, 23 * SS); break

def eio(p): return 4 * p ** 3 if p < .5 else 1 - (-2 * p + 2) ** 3 / 2

def codes_at(r, prog):
    F, N = r['F'], r['N']
    fp = prog * (F - 1); f0 = min(int(fp), F - 2); fr = fp - f0
    c = r['_c']
    a = U(c[f0 * N * 2:(f0 + 1) * N * 2].reshape(N, 2)); b = U(c[(f0 + 1) * N * 2:(f0 + 2) * N * 2].reshape(N, 2))
    return a * (1 - fr) + b * fr

for r in runs:
    r['_c'] = np.frombuffer(base64.b64decode(r['codes']), np.uint8)
    r['_p'] = U(np.frombuffer(base64.b64decode(r['prior']), np.uint8).reshape(-1, 2))
LABELS = ['8-blob prior', 'ring prior']

# timeline per run (seconds): fade in, hold start, sculpt, hold end, fade out
T_IN, T_H0, T_TR, T_H1, T_OUT = 0.35, 0.5, 4.2, 1.6, 0.35
frames = []
for ri, r in enumerate(runs):
    tot = T_IN + T_H0 + T_TR + T_H1 + T_OUT
    for i in range(int(round(tot * FPS))):
        t = i / FPS
        a = min(1, t / T_IN, (tot - t) / T_OUT) if T_IN > 0 else 1
        a = max(0.0, a)
        prog = eio(min(1, max(0, (t - T_IN - T_H0) / T_TR)))
        img = compose(r['_p'], codes_at(r, prog), a, a)
        im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).convert('RGBA')
        # axes go under the points: draw axes on a white base, then multiply the points' darkening on top
        base = Image.new('RGBA', (W, W), (255, 255, 255, 255)); base = Image.alpha_composite(base, AX)
        pts = np.asarray(im.convert('RGB'), float) / 255.0
        bas = np.asarray(base.convert('RGB'), float) / 255.0
        comp = Image.fromarray(np.clip(bas * pts * 255, 0, 255).astype(np.uint8))
        d = ImageDraw.Draw(comp)
        if FONT is not None:
            col = tuple(int(255 - (255 - v) * a) for v in AMB)
            d.text((int(W * 0.04), int(W * 0.955)), LABELS[ri], font=FONT, fill=col, anchor='ls')
        frames.append(comp.resize((OUT, OUT), Image.LANCZOS))

# start the loop on the fitted 8-blob state, so a viewer that shows only the first frame sees the result
k0 = int(round((T_IN + T_H0 + T_TR) * FPS))
frames = frames[k0:] + frames[:k0]
dur = int(round(1000 / FPS))
variants = {'q82': dict(quality=82), 'q70': dict(quality=70), 'lossless': dict(lossless=True, quality=100)}
for name, kw in variants.items():
    p = out.replace('.webp', f'_{name}.webp')
    frames[0].save(p, save_all=True, append_images=frames[1:], duration=dur, loop=0, method=6, **kw)
    print(name, 'frames', len(frames), 'loop s', round(len(frames) / FPS, 1), 'bytes', os.path.getsize(p))
frames[0].save(out.replace('.webp', '_first.png'))
if prev:
    os.makedirs(prev, exist_ok=True)
    n = len(frames)
    picks = [0, n // 8, n // 4, int(n * 0.45), int(n * 0.55), int(n * 0.7), int(n * 0.85), n - 6]
    strip = Image.new('RGB', (OUT * 4, OUT * 2), 'white')
    for j, k in enumerate(picks):
        strip.paste(frames[k], ((j % 4) * OUT, (j // 4) * OUT))
    strip.save(os.path.join(prev, 'sculpt_thumb_strip.png'))
