"""Upstream's automatic window choice with the fork's extra stage-2 memory (CPU: the GPU's free memory is faked)."""
import torch

from corridorkey import runtime as RT


def choose(monkeypatch, free_gb, extra_per_mp, hw=(2048, 2048)):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (int(free_gb * 2**30), int(96 * 2**30)))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 0)
    cfg = RT.InferenceConfig(auto_vram=True, stage2_extra_gb_per_mp=extra_per_mp)
    RT.apply_auto_vram(cfg, hw, 200)
    return cfg.hann_chunk, cfg.low_vram


def test_no_extra_is_upstream(monkeypatch):
    want = RT.select_vram_profile((2048, 2048), 200, 20.0)[:3:2]
    assert choose(monkeypatch, 20.0, 0.0) == (want[0], want[1])


def test_refiner_memory_counts_in_normal_mode_only(monkeypatch):
    """The refiner sits beside stage 1's window only in normal mode (low-VRAM runs stage 2 in its own phase, the
    refiner in stripes), so it must not push a 2048 clip from a large low-VRAM window to a small normal one."""
    extra = 1.2 * 2048 * 2048 / 1e6                     # REFINER_GB_PER_MP at 2048 x 2048
    for free in (8.0, 12.0, 16.0, 20.0, 24.0, 32.0, 48.0):
        chunk, low = choose(monkeypatch, free, 1.2)
        stock_chunk, _ = choose(monkeypatch, free, 0.0)
        assert chunk <= stock_chunk
        if not low:                                     # a normal-mode window leaves room for the refiner
            est = RT.estimate_peak_vram_gb(2048 * 2048 / 1e6, chunk, False)
            assert est * RT._VRAM_MARGIN_SCALE + RT._VRAM_MARGIN_GB + extra <= free
    assert choose(monkeypatch, 16.0, 1.2) == (24, True)  # was (8, False) when the refiner shrank every budget
    assert choose(monkeypatch, 8.0, 1.2) == (8, True)    # was a single-frame window


# What runs actually held (PyTorch's reserved peak, GiB), measured 2026-12-25 with one window each: stock at its native
# 1152 x 1920 (the 1080p test clip padded), ck2-2048 at 2048 x 2048, ck2-1024 at 1024 x 1024. The table holds allocated
# peaks, and these allocated peaks matched it; the allocator reserves more, and CUDA's handles (about 0.4 GB, not in
# the reserved figure) come on top.
MEASURED = [  # (model, megapixels, window, low_vram, reserved GiB)
    ("stock", 1152 * 1920 / 1e6, 8, True, 4.76),
    ("stock", 1152 * 1920 / 1e6, 24, True, 9.29),
    ("stock", 1152 * 1920 / 1e6, 8, False, 8.13),
    ("ck2-2048", 2048 * 2048 / 1e6, 1, True, 3.71),
    ("ck2-2048", 2048 * 2048 / 1e6, 8, True, 5.84),
    ("ck2-2048", 2048 * 2048 / 1e6, 24, True, 11.37),
    ("ck2-2048", 2048 * 2048 / 1e6, 8, False, 14.10),
    ("ck2-1024", 1024 * 1024 / 1e6, 24, True, 5.17),
    ("ck2-1024", 1024 * 1024 / 1e6, 48, True, 7.87),
    ("ck2-1024", 1024 * 1024 / 1e6, 24, False, 8.04),
    ("ck2-1024", 1024 * 1024 / 1e6, 48, False, 10.88),
]


def test_margin_covers_what_runs_held():
    """A window is only chosen if the budget holds the estimate with its margin; that must cover the measured runs
    plus CUDA's own handles. Upstream's margin (1.1 x + 0.3 GB) fell short for 6 of these 11 runs."""
    for model, mp, window, low, reserved in MEASURED:
        extra = 0.0 if low or model != "ck2-2048" else 1.2 * mp     # the refiner, normal mode only
        need = RT.estimate_peak_vram_gb(mp, window, low) * RT._VRAM_MARGIN_SCALE + RT._VRAM_MARGIN_GB + extra
        assert need >= reserved + 0.4, (model, window, low, need, reserved)


def test_16gb_windows_card_gets_8_frame_windows(monkeypatch):
    """The reported out-of-memory: ck2-2048 at 2048 x 2048 on a 16 GB Windows GPU picked 24-frame low-VRAM windows
    (they reserve 11.4 GB here, more on Windows). With the margin they need 13.9 GB, so such a budget gets 8."""
    assert choose(monkeypatch, 13.0, 1.2) == (8, True)
    assert choose(monkeypatch, 14.0, 1.2) == (24, True)
