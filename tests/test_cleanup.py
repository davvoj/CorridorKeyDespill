"""Cleanup after a failed run (CPU). Windows cannot delete a file that is still memory-mapped; Linux can, so the
`windows_files` fixture makes os.remove refuse, as Windows does, while a memory map of the file is alive."""
import os
import weakref

import numpy as np
import pytest

from corridorkey.video_io import safe_remove
from corridorkey_respill.outputs import release_all, release_failed_run


@pytest.fixture
def windows_files(monkeypatch):
    live = []  # (path, weakref to the memmap that maps it); a view keeps its memmap, and so the mapping, alive

    class TrackedMemmap(np.memmap):
        def __new__(cls, filename, *args, **kwargs):
            m = super().__new__(cls, filename, *args, **kwargs)
            live.append((os.path.abspath(os.fspath(filename)), weakref.ref(m)))
            return m

    real_remove = os.remove

    def remove(path):
        p = os.path.abspath(os.fspath(path))
        if any(q == p and ref() is not None for q, ref in live):
            raise PermissionError(13, "The process cannot access the file because it is being used by another "
                                      "process", os.fspath(path))
        real_remove(path)

    monkeypatch.setattr(np, "memmap", TrackedMemmap)
    monkeypatch.setattr(os, "remove", remove)


def stage(path):  # stands in for the stage-1 stream: maps a temp file, then runs out of GPU memory
    feat = np.memmap(path, dtype=np.float16, mode="w+", shape=(4, 8))
    window = feat[0:2]  # noqa: F841 - a view of the map, held by this frame like the real windows
    raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")


def run(path, release=True):  # the shape of run_inference's cleanup
    try:
        stage(path)
    except BaseException as exc:
        if release:
            release_failed_run(exc)
        raise
    finally:
        safe_remove(path)


def test_failed_run_keeps_its_error_and_removes_temp_files(windows_files, tmp_path):
    path = tmp_path / "clip_rvm_feat.f16"
    with pytest.raises(RuntimeError, match="out of memory"):
        run(path)
    assert not path.exists()


def test_without_release_the_file_stays_but_the_error_survives(windows_files, tmp_path, capsys):
    """What the report saw, minus the hidden error: the traceback keeps the map open, so removal fails; safe_remove now
    only warns, and the run's own error still comes out."""
    path = tmp_path / "clip_baton.f16"
    with pytest.raises(RuntimeError, match="out of memory"):
        run(path, release=False)
    assert path.exists()
    assert "Could not remove the temporary file" in capsys.readouterr().out


def test_safe_remove_warns_instead_of_raising(monkeypatch, tmp_path, capsys):
    path = tmp_path / "x.f32"
    path.write_bytes(b"0")

    def refuse(_path):
        raise PermissionError(13, "in use", str(_path))

    monkeypatch.setattr(os, "remove", refuse)
    assert safe_remove(path) is False
    assert "Could not remove the temporary file" in capsys.readouterr().out
    monkeypatch.undo()
    assert safe_remove(path) is True and not path.exists()
    assert safe_remove(path) is True  # already gone


class Writer:
    def __init__(self, fail):
        self.fail, self.released = fail, False

    def release(self):
        self.released = True
        if self.fail:
            raise RuntimeError("ffmpeg exited with status 1")


def test_writer_errors_after_a_failed_run_are_warnings(capsys):
    writers = {"fg": Writer(True), "alpha": Writer(False)}
    release_all(writers, raise_errors=False)
    assert all(w.released for w in writers.values())
    assert "Could not finish an output file" in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="ffmpeg"):
        release_all({"fg": Writer(True), "alpha": Writer(False)})
