# Home-page thumbnail for Sculpting the Latent Space (2026-12-06)

`images/SculptingLatentSpaces.webp` = the two real MNIST training runs from the SDM talk (slide 12) and the explainer
video v2: codes of the same 500 test images (violet) fitting an 8-blob prior, then a ring prior (amber samples).
MNIST, 2 latents, lambda = 20. 400 px, 15 fps, 14 s loop, WebP quality 70; the loop starts on the fitted 8-blob state.

Data: `RESUME/outreach/sculpting_explainer/v2/mmd_data.js`. Rebuild:

    python render_sculpt_thumb.py <path>/mmd_data.js out.webp [preview_dir]   # writes out_q70.webp (+ q82, lossless)

The patent tile on the home page keeps the old static `images/SculptingLatentSpaces.png`.
