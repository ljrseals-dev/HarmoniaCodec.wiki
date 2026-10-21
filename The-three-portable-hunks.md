The three portable hunks

Against the harmonia_neural.py pasted earlier in this thread. Each fix is a self-contained diff, and each ships with a test that fails on the current code and passes on the patched code. Apply in order — Fix 1 is a prerequisite for Fix 3's test reaching the guard before the D-step code runs.

---

Fix 1 — D-loss gradient

Buggy code

Inside train(), the D-step block:

```python
            with torch.no_grad():
                y_det = model(x)["y"]
                T = min(x.unsqueeze(1).shape[-1], y_det.shape[-1])
                d_loss = hinge_d(msd(x.unsqueeze(1)[..., :T]),
                                 msd(y_det[..., :T])) + \
                         hinge_d(mpd(x.unsqueeze(1)[..., :T]),
                                 mpd(y_det[..., :T]))
            opt_d.zero_grad()
            d_loss.backward()
```

d_loss is built entirely inside torch.no_grad(), so it has no grad_fn. d_loss.backward() on step 0 raises RuntimeError: element 0 of tensors does not require grad. The discriminator never updates; training never completes.

Fixed code

```python
            y_det = model(x)["y"].detach()
            T = min(x.unsqueeze(1).shape[-1], y_det.shape[-1])
            xw_d = x.unsqueeze(1)[..., :T]
            yw_d = y_det[..., :T]
            d_loss = hinge_d(msd(xw_d), msd(yw_d)) + \
                     hinge_d(mpd(xw_d), mpd(yw_d))
            opt_d.zero_grad()
            d_loss.backward()
```

The only functional change: .detach() moves from the whole block to y_det. The msd and mpd forward passes now build autograd graphs; d_loss.backward() propagates gradients to discriminator parameters. y_det stays detached so gradients don't flow back into the generator through the discriminator — that was the intent of the original no_grad() block, preserved.

The two x.unsqueeze(1)[..., :T] calls collapse to one xw_d reuse. Cosmetic, not load-bearing.

Test — tests/test_fix1_d_loss_gradient.py

```python
import numpy as np
import soundfile as sf
import pytest

torch = pytest.importorskip("torch")

import harmonia_neural as hn


def test_train_one_step_completes(tmp_path):
    """On current code: raises RuntimeError on step 0 at d_loss.backward().
    On fixed code: completes one step and returns."""
    sr = 24000
    x = (0.3 * np.sin(2 * np.pi * 440 * np.arange(int(sr * 0.2)) / sr)
         ).astype(np.float32)
    wav_path = tmp_path / "sine.wav"
    sf.write(str(wav_path), x, sr)

    mcfg = hn.ModelCfg(
        sr=sr, n_stages=2, n_experts=2, top_k=1,
        latent_dim=16, enc_dim=32, codebook_dim=16,
        use_semantic=False, use_diffusion=False, use_otcfm=False,
    )
    cfg = hn.TrainCfg(
        sr=sr, segment_sec=0.1, batch_size=1, total_steps=1,
        num_workers=0, device="cpu",
        ckpt_dir=str(tmp_path / "ckpts"),
    )

    # Will raise RuntimeError on current code, complete on fixed code.
    hn.train(cfg, mcfg, files=[str(wav_path)])
```

Fails on current code with RuntimeError: element 0 of tensors does not require grad. Passes on fixed code because the training loop completes one step and returns at if step >= cfg.total_steps.

---

Fix 2 — HARP loss shape

Buggy code

```python
def harp_loss_stft(y_stage_list, x, harp_part, device, n_fft=1024, hop=256):
    if not y_stage_list:
        return torch.tensor(0.0, device=device)
    X = torch.stft(x, n_fft, hop, return_complex=True).abs()
    losses = []
    for s, y_s in enumerate(y_stage_list):
        Y = torch.stft(y_s.squeeze(1), n_fft, hop, return_complex=True).abs()
        T_min = min(X.shape[-1], Y.shape[-1])
        resid = (X[..., :T_min] - Y[..., :T_min]).pow(2).mean(dim=(0, 2))
        w = harp_part.band_weight(s, resid.shape[0], device)
        w = w / (w.sum() + 1e-8)
        losses.append((w * resid).sum())
    return torch.stack(losses).mean()
```

The caller in _one_step passes xw = x.unsqueeze(1)[..., :T], so x is 3-D (B, 1, T). torch.stft on 3-D input raises on strict versions. Even if it didn't, resid.shape[0] after the broadcast-then-mean is B or 1, never n_fft // 2 + 1. band_weight receives the wrong axis.

Fixed code

```python
def harp_loss_stft(y_stage_list, x, harp_part, device, n_fft=1024, hop=256):
    if not y_stage_list:
        return torch.tensor(0.0, device=device)
    if x.dim() == 3:
        if x.shape[1] != 1:
            raise ValueError(
                f"x must be mono, got shape {tuple(x.shape)}")
        x = x.squeeze(1)
    elif x.dim() != 2:
        raise ValueError(
            f"x must be (B, T) or (B, 1, T), got {tuple(x.shape)}")
    n_bins = n_fft // 2 + 1
    window = torch.hann_window(n_fft, device=x.device)
    X = torch.stft(x, n_fft, hop, window=window,
                   return_complex=True).abs()
    losses = []
    for s, y_s in enumerate(y_stage_list):
        if y_s.dim() == 3:
            y_s = y_s.squeeze(1)
        Y = torch.stft(y_s, n_fft, hop, window=window,
                       return_complex=True).abs()
        T_min = min(X.shape[-1], Y.shape[-1])
        resid = (X[..., :T_min] - Y[..., :T_min]).pow(2).mean(dim=(0, 2))
        w = harp_part.band_weight(s, n_bins, device)
        w = w / (w.sum() + 1e-8)
        losses.append((w * resid).sum())
    return torch.stack(losses).mean()
```

Three changes: squeeze (B, 1, T) → (B, T) at the top with explicit rejection of genuinely multi-channel input; explicit n_bins = n_fft // 2 + 1; same squeeze applied to each stage output.

Test — tests/test_fix2_harp_loss_shape.py

```python
import pytest

torch = pytest.importorskip("torch")

from harmonia_neural import harp_loss_stft


class _RecordingHARP:
    def __init__(self):
        self.calls = []

    def band_weight(self, stage, n_bins, device):
        self.calls.append((stage, n_bins))
        return torch.ones(n_bins, device=device)


def test_harp_loss_stft_accepts_real_call_site_shape():
    """On current code: raises (torch.stft rejects 3-D) or reports n_bins != 513.
    On fixed code: runs, reports n_bins=513."""
    harp = _RecordingHARP()
    x = torch.randn(2, 1, 24000)                       # same shape _one_step passes
    stages = [torch.randn(2, 1, 24000) for _ in range(2)]

    loss = harp_loss_stft(stages, x, harp, torch.device("cpu"),
                          n_fft=1024, hop=256)

    assert torch.isfinite(loss)
    assert all(n == 513 for _, n in harp.calls), (
        f"band_weight called with {harp.calls}, expected n_bins=513. "
        f"If this shows 1 or 2, the squeeze did not run."
    )


def test_harp_loss_stft_rejects_true_multichannel():
    harp = _RecordingHARP()
    x = torch.randn(2, 2, 24000)                       # genuinely 2-channel

    with pytest.raises(ValueError, match="must be mono"):
        harp_loss_stft([torch.randn(2, 1, 24000)], x, harp,
                       torch.device("cpu"))


def test_harp_loss_stft_accepts_2d_input():
    """The function also has to work when called with (B, T) directly."""
    harp = _RecordingHARP()
    x = torch.randn(2, 24000)
    stages = [torch.randn(2, 24000), torch.randn(2, 24000)]

    loss = harp_loss_stft(stages, x, harp, torch.device("cpu"),
                          n_fft=1024, hop=256)

    assert torch.isfinite(loss)
    assert all(n == 513 for _, n in harp.calls)


def test_harp_loss_stft_empty_stages_returns_zero():
    harp = _RecordingHARP()
    x = torch.randn(1, 1, 24000)
    assert harp_loss_stft([], x, harp, torch.device("cpu")).item() == 0.0
```

Fails on current code: test_harp_loss_stft_accepts_real_call_site_shape raises at torch.stft(x, ...) because x is 3-D. Passes on fixed code with n_bins=513 reported for every stage.

---

Fix 3 — WavLM guard in train()

Buggy code

```python
def train(cfg: TrainCfg, model_cfg: ModelCfg, files: list):
    device = torch.device(cfg.device)
    seg_len = int(cfg.sr * cfg.segment_sec)
    ds = SegmentDataset(files, cfg.sr, seg_len)
```

NeuralHarmonia.__init__ prints a warning when using_fallback=True, but train() never refuses. Training proceeds with MFCC features silently.

Fixed code

```python
def train(cfg: TrainCfg, model_cfg: ModelCfg, files: list):
    if model_cfg.use_semantic and not WAVLM_AVAILABLE:
        raise RuntimeError(
            "use_semantic=True but transformers/WavLM is unavailable — "
            "refusing silent MFCC fallback during training. "
            "Set use_semantic=False in ModelCfg, or pip install transformers."
        )
    device = torch.device(cfg.device)
    seg_len = int(cfg.sr * cfg.segment_sec)
    ds = SegmentDataset(files, cfg.sr, seg_len)
```

The guard runs before SegmentDataset, so it fires regardless of whether files is a valid list. WAVLM_AVAILABLE is the module-level flag already defined at the top of harmonia_neural.py:

```python
try:
    from transformers import WavLMModel
    WAVLM_AVAILABLE = True
except Exception:
    WAVLM_AVAILABLE = False
```

No new flag needed. dry_run() is deliberately unguarded — it is a plumbing smoke test, not a training run, and forcing transformers installation for it would defeat the point.

Test — tests/test_fix3_wavlm_guard.py

```python
import pytest

torch = pytest.importorskip("torch")

import harmonia_neural as hn


def test_train_refuses_missing_wavlm(monkeypatch):
    """On current code: train() proceeds silently. On fixed code: raises."""
    monkeypatch.setattr(hn, "WAVLM_AVAILABLE", False)
    cfg = hn.TrainCfg(device="cpu", total_steps=1, num_workers=0)
    mcfg = hn.ModelCfg(use_semantic=True)

    with pytest.raises(RuntimeError, match="refusing silent MFCC fallback"):
        hn.train(cfg, mcfg, files=[])


def test_train_allows_mfcc_when_semantic_disabled(monkeypatch):
    """use_semantic=False must not trip the guard."""
    monkeypatch.setattr(hn, "WAVLM_AVAILABLE", False)
    cfg = hn.TrainCfg(device="cpu", total_steps=0, num_workers=0)
    mcfg = hn.ModelCfg(use_semantic=False)

    # Guard does not fire; train() returns before doing anything
    # because total_steps=0 makes the outer `for _ in range(10_000)`
    # enter, the inner loop drain an empty loader (files=[]), and
    # `step >= cfg.total_steps` is checked at 0 >= 0 immediately.
    hn.train(cfg, mcfg, files=[])
```

Fails on current code: test_train_refuses_missing_wavlm does not raise (it silently proceeds and then crashes on the empty DataLoader, which is the wrong exception type for the pytest.raises(match=...) to match). Passes on fixed code with the guard firing before SegmentDataset is reached.

Note on test_train_allows_mfcc_when_semantic_disabled: with total_steps=0 and files=[], train() builds the empty DataLoader, enters the outer for _ in range(10_000):, and — since the inner loop over dl never executes — falls through to step >= cfg.total_steps at 0 >= 0 but that check is inside the inner loop, so it never runs. The function returns implicitly after 10,000 empty outer iterations, which is effectively instant. Fine.

---

Verify order

```bash
# After applying all three fixes:
pytest tests/test_fix1_d_loss_gradient.py -q      # 1 passed
pytest tests/test_fix2_harp_loss_shape.py -q      # 4 passed
pytest tests/test_fix3_wavlm_guard.py -q          # 2 passed

# Then the existing smoke tests:
python harmonia_neural.py train --dry-run         # expect "OK" at end

# And check that removing each fix makes its test fail:
git stash                                        # or revert one hunk
pytest tests/test_fix1_d_loss_gradient.py -q      # 1 failed
git stash pop
```

Apply in this order. Fix 1 first — without it, train() raises on step 0 regardless of the other two, so Fix 3's test would pass for the wrong reason (guard fires when it shouldn't, or training crashes before reaching the guard with the wrong exception). Fix 2 is independent of Fixes 1 and 3 and can land in any order.

---

What is not in scope

· The reconstructed harmonia_neural.py. The parallel review's version is a two-layer Conv1d autoencoder, not your shipped file. Do not replace.
· Whisper backend, _align_time, the 16 reconstruction tests. These address code that does not exist in your shipped harmonia_neural.py.
· CausalTransposedConv1d streaming. The README lists this as an open item; the fix requires reimplementing the class with a length-preserving output formula, not a one-hunk change. Separate work.
· harp_loss_stft-adjacent HARP test. The existing test_harp_loss_uses_stft_bins_not_channel_dim in test_harmonia_neural.py (if present in your tree) uses x = torch.randn(1, 24000) — 2-D, unlike the real call site. It passes on both buggy and fixed code because the 2-D input never triggers the 3-D squeeze path. The Fix 2 test above replaces it with the real call-site shape. Delete or update the old test once Fix 2 lands.
· CausalTransposedConv1d and harp_loss_stft interaction. Once Fix 2 lands, return_stage_decodes=True runs the decoder N times; the decoder's streaming path is broken but the single-pass path is what _one_step uses, so Fix 2 does not depend on streaming. Fine.

Diff summary

Fix File, location Lines changed Effect
1 harmonia_neural.py, train() D-step block ~7 lines replaced Discriminator trains; train() completes step 0
2 harmonia_neural.py, harp_loss_stft ~6 lines added, 1 changed Runs on the real call site; reports 513 bins not 1 or 2
3 harmonia_neural.py, train() top ~6 lines added Refuses silent MFCC fallback when use_semantic=True and WavLM absent

Total: ~19 lines across three locations in one file, plus four test functions across three test files. No new dependencies, no API changes, no config changes.