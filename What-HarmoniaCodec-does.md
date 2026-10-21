What HarmoniaCodec does

In one sentence: it takes audio in, turns it into a compact stream of numbers that describe the audio's shape, and turns those numbers back into audio.

The actual pipeline

Encode — audio to a compressed stream

1. Slice the audio into overlapping frames. harmonia.py uses an STFT with n_fft=1024, hop=256. The neural path uses a convolutional encoder with stride 2,4,5,5 — a 200× downsample. Either way, one second of 24 kHz audio becomes roughly 120 frames of features.
2. Project each frame into a small latent vector. In the numpy path, a fixed random matrix projects the ~513 STFT magnitude bins down to 64 dimensions. In the neural path, learned convolutions do this. Result: (T/200, 64).
3. Quantize the latent through nine residual stages. This is the MERVQ step. For each stage:
   · Look at the current residual (what's left after the previous stages did their best).
   · Pick one of four codebooks ("experts") via a top-k routing heuristic.
   · Find the nearest entry in that codebook to each frame's residual.
   · Add that entry to what's been reconstructed so far.
   · Subtract and repeat with the remainder.
   After nine stages you have nine discrete codebook indices per frame. Those indices are the compressed representation — each one is ~10 bits, so a frame costs ~90 bits at full strength.
4. Decide per frame how many stages to actually use. This is the VRVQ step. Frames with lots of energy get more stages; frames that are near-silence or low-detail get fewer. Loud complex audio uses all nine; a quiet tail might use two or three. The mask is stored alongside the tokens.
5. Optionally, encode the difference losslessly. In archival mode, an LPC + Rice-coded residual is computed between the original waveform and the decoder's best reconstruction of it, so the round-trip is bit-exact.

Decode — compressed stream to audio

1. Look up the codebook entries for each frame's index set.
2. Sum them back into a latent vector, skipping stages the VRVQ mask said to skip.
3. Inverse-transform back to audio. In the numpy path, that's an inverse STFT with overlap-add. In the neural path, transposed convolutions that mirror the encoder.

What each mode does differently

Mode Stages Behavior
archival 12 Full-quality + lossless residual → exact recovery of the original WAV
transparent 12 Full-quality lossy, no escape layer
high 9 High quality
good 6 Default. Reasonable quality at ~1/3 the bitrate
low 3 Small file, coarse reconstruction
ultra_low 1 One codebook entry per frame, aggressive compression
extreme 0 Just the semantic token stream, no quantization stages at all

The mode selection is what the MODE_BITRATE table claims to describe. As the README notes under Known Issues #1, low and ultra_low currently use more experts than their presets say, so the actual bitrate on those two modes is about 2× what the table reports — the high, transparent, and archival modes are correct.

What you can actually run today

```bash
# Encode a file
python harmonia.py encode input.wav out.harm --mode good

# Decode it back
python harmonia.py decode out.harm roundtrip.wav
```

The file that gets written is a pickle of a Python dict containing the tokens, the stage mask, the semantic indices, the mode, and (in archival mode) the lossless blob. It's not a proper bitstream format — there's no header, no version field, no fixed-width encoding — so a different program couldn't decode it. That's a known gap.

What the output sounds like

Because the codec ships with random codebooks and random projection matrices, the audio that comes back will not resemble the input. It will be the same length, it will be audio-shaped, and it will be smooth (quantization through Gaussian-noise codebooks tends to produce a noise-like result), but it won't be recognizable as whatever went in. That's not a bug in the code — it's the direct consequence of shipping without a trained model.

The codec is complete enough to run, test, and instrument. It is not complete enough to encode music you'd want to listen to. Getting from the current state to competitive quality requires:

1. Fixing the three known codec bugs (mode top_k, HARP shape, WavLM guard).
2. Getting the smoke gate green.
3. Running a smoke-train on real audio to produce a checkpoint.
4. Bridging that checkpoint into the numpy codec.
5. Benchmarking it against DAC at matched bitrates.

Steps 1–4 are the missing scaffolding between "the pipeline exists" and "the pipeline produces a codec." Step 5 is the only step that produces a number anyone can compare to anything.

What the benchmark harness does (separately)

codec_probe_v31.py runs a fixed test signal through FLAC, MP3, Opus, Vorbis, AAC-LC, ALAC, and WavPack via ffmpeg, measures each one's compression ratio, SNR, and encode/decode time, and writes a codec_report.json plus a printed table. It's the tool that would answer "does Harmonia beat DAC at 8 kbps" — but only after Harmonia itself is in the table, which requires a trained model and a harmonia_adapter.

Everything the harness measures about FLAC, MP3, Opus, etc. is measured at runtime against real ffmpeg encodes. Nothing in that table is a fabricated number — the MP3 row at 11.80× is what an actual subprocess run produced.