What HarmoniaCodec does

Corrected against the harmonia.py pasted earlier in this thread. Where a claim can't be supported from that file, this page says so instead of hedging. Corrections to my own earlier drafts are collected at the end so the reader can see what changed.

---

Overview

HarmoniaCodec transforms audio into a stream of discrete indices, quantizes those indices through a configurable number of residual stages, and reconstructs the audio by looking up codebook entries and inverse-transforming them back to a waveform. The shipped code runs on random weights, so a round trip through the codec produces a valid-length audio signal that is not a reconstruction of the input — it is a reconstruction of whatever the random codebooks and projections happen to produce.

Encode path — numpy codec (harmonia.py)

Framing

The numpy codec slices audio into Hann-windowed frames of n_fft=1024 samples with hop=256 samples. The frame count for N input samples at sample rate sr is:

```
n_frames = 1 + max(0, (N - n_fft) // hop)
```

For 1 second of 24 kHz audio (24000 samples), that is 1 + (24000 - 1024) // 256 = 90 frames.

Asymptotically, the numpy path produces sr / hop = 93.75 frames per second. The exact count for a given signal is always slightly below that because of the -n_fft offset at the head.

The neural path is different. AcousticEncoderNN uses strides (2, 4, 5, 5) — a 200× temporal downsample. At 24 kHz, that is 24000 / 200 = 120 frames per second, asymptotically. So the neural path produces ~33% more frames per second than the numpy path. Any claim that "both paths produce 120 frames/sec" is wrong; only the neural path does.

Latent projection

Each numpy frame's STFT magnitude (n_fft // 2 + 1 = 513 bins) is log-scaled (log1p) and multiplied by a fixed random matrix down of shape (513, 64) to produce a 64-dimensional latent per frame. The neural path learns this projection via its convolutional encoder, producing a latent of latent_dim per frame (default 64).

Quantization — MERVQ

The latent is quantized through preset["stages"] residual vector quantization stages. Each stage:

1. Computes the current residual (input minus what previous stages have reconstructed).
2. Routes the residual through _route(), which computes n_experts candidate scores from a normalized per-frame mean vector and returns the indices of the top-top_k experts.
3. Evaluates each candidate expert's codebook (Codebook.nearest) to find the closest embedding per frame.
4. Picks the winning candidate per frame (whichever expert's codebook produces the smallest distance).
5. Stores (expert_index, codebook_index) per frame.
6. Adds the quantized value to the reconstruction and updates the residual.

What is stored per frame, per stage: one expert index (log2(n_experts) bits) and one codebook index (log2(codebook_size) bits). With the shipped Config defaults (n_experts=4, codebook_size=1024), that is 2 + 10 = 12 bits per frame per stage.

Bit rate per frame: stages × 12 bits, before any stage mask. For the seven shipped modes:

Mode Preset stages Bits/frame
archival 12 144
transparent 12 144
high 9 108
good 6 72
low 3 36
ultra_low 1 12
extreme 0 0

VRVQ — per-frame stage masking

Before MERVQ runs, VRVQRouter.stage_mask computes a (T, n_stages) boolean mask from per-frame energy. Frames with more energy get a higher stage count; frames with less energy get fewer stages. MERVQ.encode skips stages that the mask has zeroed out for a frame. So the above per-frame bit counts are maxima; the actual average is lower when the audio has quiet passages.

The seven modes — presets vs actual bitrates

What MODE_PRESETS contains

```python
Mode.ARCHIVAL:    dict(stages=12, experts=4, top_k=2, gen=False, lossless=True)
Mode.TRANSPARENT: dict(stages=12, experts=4, top_k=2, gen=False, lossless=False)
Mode.HIGH:        dict(stages=9,  experts=4, top_k=2, gen=False, lossless=False)
Mode.GOOD:        dict(stages=6,  experts=4, top_k=1, gen=False, lossless=False)
Mode.LOW:         dict(stages=3,  experts=2, top_k=1, gen=True,  lossless=False)
Mode.ULTRA_LOW:   dict(stages=1,  experts=2, top_k=1, gen=True,  lossless=False)
Mode.EXTREME:     dict(stages=0,  experts=1, top_k=1, gen=True,  lossless=False)
```

What HarmoniaCodec.encode actually applies

```python
saved = self.quantizer.cfg.n_stages
self.quantizer.cfg.n_stages = preset["stages"]
quant = self.quantizer.encode(z, stage_mask=stage_mask)
self.quantizer.cfg.n_stages = saved
```

Only preset["stages"] is applied. The preset["experts"] and preset["top_k"] fields are read but not used by the encode path. MERVQ._route uses self.cfg.n_experts and self.cfg.top_k (from Config, defaults 4 and 2) regardless of the preset.

What MODE_BITRATE claims

```python
Mode.ARCHIVAL: 1024.0, Mode.TRANSPARENT: 128.0, Mode.HIGH: 32.0,
Mode.GOOD: 8.0, Mode.LOW: 2.0, Mode.ULTRA_LOW: 0.65, Mode.EXTREME: 0.20,
```

What the code actually produces

Frame rate at 24 kHz numpy: 90 frames/sec for exactly 1 second, ~93.75 fps asymptotically. Using 90 fps:

Mode bits/frame actual kbps MODE_BITRATE Ratio (actual / claimed)
archival 144 12.96 (pre-escape) 1024.0 0.013×
transparent 144 12.96 128.0 0.10×
high 108 9.72 32.0 0.30×
good 72 6.48 8.0 0.81×
low 36 3.24 2.0 1.62×
ultra_low 12 1.08 0.65 1.66×
extreme 0 0.00 0.20 0

archival is the special case: it adds a lossless escape blob to the lossy stream, so its total output includes escape.encode(x, recon) bytes on top of the 12.96 kbps base. The escape blob's size depends on the residual, which for random weights can be large. The 1024 kbps claim is not derivable from the code; it may have been a nominal target for the escape-residual case with a very particular signal, or a placeholder.

transparent, high, and good are overstated by the table by 10×, 3.3×, and 1.2× respectively. low and ultra_low are understated by 1.6×. extreme has no quantization stages and its actual bitrate is whatever the semantic token stream costs (not computed here).

Every row's number is wrong. The table does not approximate the code. It should be considered nominal-only, or removed.

Decode path

1. Look up codebook entries per stage from stored expert/codebook indices. Skip stages the VRVQ mask disabled.
2. Sum the stage outputs into a reconstructed latent.
3. (In generative modes only) GenerativeRefinementHead.refine perturbs the latent with diffusion_steps rounds of "blend toward condition + noise." The condition is derived from the semantic codebook indices stored in the frame (sem_idx).
4. Inverse-transform back to audio. Numpy path: inverse STFT with Hann-window overlap-add, window-sum-normalized. Neural path: transposed convolutions.
5. (Archival mode only) LosslessEscapeLayer.decode reconstructs the residual, sums it into the int16-quantized waveform, and produces a bit-exact recovery of the original.

What you can actually run today

Working CLI

python harmonia.py encode in.wav out.harm --mode good — works. cmd_encode reads the WAV via soundfile, encodes with the specified mode, and pickles the resulting dict to the output path.

python harmonia.py decode out.harm out.wav — works. cmd_decode reads the pickle, runs codec.decode with the length from enc["_n"] (or a --length override), and writes a WAV via soundfile.

python harmonia.py selftest --expanded — works. Exercises every mode's round-trip, escape-layer exactness on both identity and non-identity reconstruction, HARP partitioning, VRVQ mask monotonicity, stereo input.

python harmonia.py bench — works. Prints per-mode encode/decode time and SNR against the default test signal.

python harmonia.py demo, python harmonia.py info, python harmonia.py inspect --mode good — all work.

Non-working CLI

harmonia encode ... (as a console-script entry point) — does not work. There is no [project.scripts] entry in the tree because there is no pyproject.toml. The harmonia command does not exist; only python harmonia.py does.

make test-smoke — does not work. No Makefile, no scripts/run_smoke_gate.sh.

What the output sounds like

Unknown. No listening test has been performed on any output of this codec. The codec runs on random codebooks and random projections, so a round trip cannot be expected to preserve perceptual identity with the input. Whether the output sounds like white noise, like a tonal drone, like a garbled version of the input, or like something else entirely — none of that has been measured. Earlier drafts of this project used "smooth, noise-like" as an impression; that phrase is not a listening result and should not appear in documentation until a listening test has been run.

The pickle is not a bitstream

The file written by cmd_encode is pickle.dump(enc, f) of a Python dict containing:

· tokens: list of dicts, one per stage, each with expert, index, skip fields
· stage_mask: nested list, (T, n_stages) booleans
· semantic_idx: list of ints, one per frame
· mode: string
· _n: int, original sample count
· _sr: int, sample rate
· lossless_blob: bytes (archival mode only)
· encode_ms: float

This format is Python-specific. No other language can decode it. There is no header, no version field, no fixed-width encoding, no framing. A different program cannot decode it. A different version of the same program cannot decode it if the pickle schema changes.

What codec_probe_v31.py does (separately)

The benchmark harness measures other codecs against a fixed test signal: FLAC, ALAC, WavPack, MP3, AAC-LC, Vorbis, Opus, and optionally DAC and Encodec. HarmoniaCodec is not in the harness's CODEC_UNIVERSE. Adding Harmonia to the table requires:

1. A trained checkpoint (produced by harmonia_neural.py train after the three portable fixes land).
2. A harmonia_adapter that exposes encode/decode functions matching the harness's expected signatures.
3. A row in CODEC_UNIVERSE with python_package="harmonia".

None of these exist. The harness has been verified against real ffmpeg subprocess calls for the classical codecs (MP3 @ 128 kbps → 11.80× observed compression vs 12.0× predicted, with the difference being header overhead). It has not measured Harmonia against anything.

Corrections to earlier drafts

These are corrections to claims I made earlier in this thread that turned out to be wrong or unsupported by the pasted code.

Frame rate. I said "either way, roughly 120 frames per second." Wrong. The numpy path produces ~90 frames for 1 second at 24 kHz (asymptote 93.75 fps); only the neural path produces ~120 fps. The two paths differ by ~30%.

Bit allocation. I said "~90 bits at full strength" for HIGH mode. Wrong. HIGH mode stores 12 bits per frame per stage (2 for expert index + 10 for codebook index), 9 stages → 108 bits per frame. The 90 figure omitted the expert index.

"2× bitrate for LOW/ULTRA_LOW." Wrong. The preset's experts and top_k fields do not change bits per frame — _route and MERVQ.encode store one expert and one codebook index per frame regardless of top_k. So the actual bitrate for low is 3.24 kbps whether the preset is applied or not. The preset-vs-config bug is quality-relevant (fewer candidate experts, better match vs worse) but not bitrate-relevant. My earlier claim of "2×" and my subsequent correction of "9%" were both wrong; the correct statement is that preset experts and top_k are ignored by the encode path but do not affect bitrate.

MODE_BITRATE table. I used it earlier as if it described actual bitrate. It does not. Every row's value diverges from what the code computes.

harmonia encode. I documented harmonia encode input.wav output.harm as if it were a working command. It is not — no console-script entry point exists. The working form is python harmonia.py encode input.wav output.harm.

"Smooth, noise-like." I stated what the output sounds like. No listening test was run. Corrected above to "unknown."

What this page does not cover

· What the neural path's output actually is (would require running it, which requires torch, which wasn't available when this page was written).
· Per-mode quality (would require a trained checkpoint and a quality metric, neither of which exists).
· Bitstream format (no bitstream exists — see the pickle section above).
· Cross-codec comparison (see the codec_probe_v31.py section above).
· Anything in harmonia_neural.py's training stack beyond the three portable fixes (those are in the wiki, not this page).