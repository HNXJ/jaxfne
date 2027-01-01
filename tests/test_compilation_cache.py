"""jaxfne.enable_compilation_cache: opt-in JAX persistent compilation cache."""

import importlib.util
import os
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import jax
import pytest

import jaxfne
from jaxfne import compilation_cache
from jaxfne.compilation_cache import enable_compilation_cache

OPTIONS = (
    "jax_compilation_cache_dir",
    "jax_persistent_cache_min_compile_time_secs",
    "jax_compilation_cache_max_size",
)

def _read(name):
    return getattr(jax.config, name)


posix_only = pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")


@pytest.fixture
def restore_jax_cache_config(monkeypatch):
    # Config-only tests never compile; they run where filelock is not installed too.
    monkeypatch.setattr(compilation_cache, "_filelock_available", lambda: True)
    saved = {name: _read(name) for name in OPTIONS}
    yield
    for name, value in saved.items():
        jax.config.update(name, value)


def test_off_by_default_and_reachable_from_the_root():
    assert jaxfne.enable_compilation_cache is enable_compilation_cache
    code = "import jax, jaxfne; print(jax.config.jax_compilation_cache_dir)"
    env = {k: v for k, v in os.environ.items() if k != "JAX_COMPILATION_CACHE_DIR"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env, timeout=120)
    assert out.stdout.strip() == "None"


def test_sets_folder_zero_threshold_and_size_limit(tmp_path, restore_jax_cache_config):
    target = tmp_path / "cache"
    report = enable_compilation_cache(target, max_size_bytes=123_456_789)
    assert _read("jax_compilation_cache_dir") == str(target)
    assert _read("jax_persistent_cache_min_compile_time_secs") == 0.0
    assert _read("jax_compilation_cache_max_size") == 123_456_789
    assert report["cache_dir"] == str(target)
    assert report["min_compile_time_secs"] == 0.0
    assert report["max_size_bytes"] == 123_456_789
    assert report["status"] == "enabled"


@posix_only
def test_created_folder_is_private_to_the_user(tmp_path, restore_jax_cache_config):
    old = os.umask(0)  # a permissive umask must not leak into the cache folder
    try:
        target = tmp_path / "a" / "cache"
        enable_compilation_cache(target)
    finally:
        os.umask(old)
    assert (os.stat(target).st_mode & 0o777) == 0o700


@posix_only
@pytest.mark.parametrize("mode", [0o770, 0o757, 0o777])
def test_existing_folder_writable_by_others_is_refused(tmp_path, restore_jax_cache_config, mode):
    target = tmp_path / "shared"
    target.mkdir()
    os.chmod(target, mode)
    before = _read("jax_compilation_cache_dir")
    with pytest.raises(PermissionError, match="writable"):
        enable_compilation_cache(target)
    assert _read("jax_compilation_cache_dir") == before


@posix_only
def test_a_folder_another_process_makes_first_is_checked_like_an_existing_one(
    tmp_path, monkeypatch, restore_jax_cache_config
):
    target = tmp_path / "race"
    real_mkdir = type(target).mkdir

    def mkdir_after_a_rival(self, mode=0o777, **kwargs):
        if self == target:  # the rival creates the leaf between the existence check and our mkdir
            real_mkdir(self, 0o777)
            os.chmod(self, 0o777)
        return real_mkdir(self, mode, **kwargs)

    monkeypatch.setattr(type(target), "mkdir", mkdir_after_a_rival)
    before = _read("jax_compilation_cache_dir")
    with pytest.raises(PermissionError, match="writable"):
        enable_compilation_cache(target)
    assert _read("jax_compilation_cache_dir") == before


@posix_only
def test_existing_private_folder_is_accepted_and_left_alone(tmp_path, restore_jax_cache_config):
    target = tmp_path / "mine"
    target.mkdir()
    os.chmod(target, 0o750)
    enable_compilation_cache(target)
    assert (os.stat(target).st_mode & 0o777) == 0o750


def test_a_file_in_place_of_the_folder_is_refused(tmp_path, restore_jax_cache_config):
    f = tmp_path / "file"
    f.write_text("x")
    with pytest.raises((NotADirectoryError, FileExistsError)):
        enable_compilation_cache(f)


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "1"])
def test_size_limit_must_be_a_positive_integer(tmp_path, restore_jax_cache_config, bad):
    before = _read("jax_compilation_cache_dir")
    with pytest.raises(ValueError, match="max_size_bytes"):
        enable_compilation_cache(tmp_path / "c", max_size_bytes=bad)
    assert _read("jax_compilation_cache_dir") == before
    assert not (tmp_path / "c").exists()


def test_default_folder_is_under_the_user_cache_home(tmp_path, monkeypatch, restore_jax_cache_config):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    report = enable_compilation_cache()
    assert report["cache_dir"].startswith(str(tmp_path))
    assert os.path.isdir(report["cache_dir"])


def test_missing_filelock_is_refused_before_anything_changes(tmp_path, monkeypatch, restore_jax_cache_config):
    monkeypatch.setattr(compilation_cache, "_filelock_available", lambda: False)
    before = _read("jax_compilation_cache_dir")
    with pytest.raises(ImportError, match="filelock"):
        enable_compilation_cache(tmp_path / "c")
    assert _read("jax_compilation_cache_dir") == before
    assert not (tmp_path / "c").exists()


def test_docstring_warns_that_writers_can_run_code():
    doc = enable_compilation_cache.__doc__.lower()
    assert "write" in doc and "run code" in doc


@pytest.mark.skipif(importlib.util.find_spec("filelock") is None, reason="JAX needs filelock for the size limit")
def test_a_fresh_process_writes_cache_entries(tmp_path):
    target = tmp_path / "pcache"
    script = textwrap.dedent(
        f"""
        import jax, jax.numpy as jnp
        import jaxfne
        jaxfne.enable_compilation_cache({str(target)!r})
        jax.jit(lambda x: jnp.sin(x) * 3.0 + x ** 2)(jnp.arange(8.0)).block_until_ready()
        """
    )
    env = dict(os.environ, JAX_PLATFORMS="cpu")
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, env=env, timeout=120)
    assert any(target.iterdir()), "no cache entry was written"


@pytest.mark.skipif(importlib.util.find_spec("filelock") is None, reason="JAX needs filelock for the size limit")
def test_a_second_call_moves_an_already_active_cache(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    script = textwrap.dedent(
        f"""
        import os, jax, jax.numpy as jnp
        import jaxfne
        jaxfne.enable_compilation_cache({str(a)!r})
        jax.jit(lambda x: jnp.sin(x) * 3.0 + x ** 2)(jnp.arange(8.0)).block_until_ready()
        n_a = len(os.listdir({str(a)!r}))
        jaxfne.enable_compilation_cache({str(b)!r}, max_size_bytes=2 * 10**9)
        jax.jit(lambda x: jnp.cos(x) * 5.0 + x ** 3)(jnp.arange(8.0)).block_until_ready()
        assert len(os.listdir({str(a)!r})) == n_a, "the first folder kept growing"
        """
    )
    env = dict(os.environ, JAX_PLATFORMS="cpu")
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, env=env, timeout=120)
    assert any(b.iterdir()), "the second folder got no entry"


@posix_only
def test_missing_parent_folders_are_private_too(tmp_path, restore_jax_cache_config):
    old = os.umask(0)
    try:
        target = tmp_path / "p" / "q" / "cache"
        enable_compilation_cache(target)
    finally:
        os.umask(old)
    for folder in (tmp_path / "p", tmp_path / "p" / "q", target):
        assert (os.stat(folder).st_mode & 0o777) == 0o700, folder


@posix_only
def test_existing_parent_writable_by_others_is_reported(tmp_path, restore_jax_cache_config):
    open_parent = tmp_path / "open"
    open_parent.mkdir()
    os.chmod(open_parent, 0o777)
    with pytest.warns(UserWarning, match="writable"):
        enable_compilation_cache(open_parent / "cache")


@posix_only
def test_a_link_into_a_folder_below_a_writable_parent_reports_that_parent(tmp_path, restore_jax_cache_config):
    open_parent = tmp_path / "open"
    open_parent.mkdir()
    private = open_parent / "private"
    private.mkdir(mode=0o700)
    os.chmod(open_parent, 0o777)
    link = tmp_path / "link"
    os.symlink(private, link)  # the link's own parents are private; the folder's real parent is not
    with pytest.warns(UserWarning, match="writable") as caught:
        enable_compilation_cache(link)
    assert any(str(open_parent) in str(w.message) for w in caught)


@posix_only
def test_sticky_or_private_parents_are_not_reported(tmp_path, restore_jax_cache_config):
    sticky = tmp_path / "sticky"
    sticky.mkdir()
    os.chmod(sticky, 0o1777)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        enable_compilation_cache(sticky / "cache")
        enable_compilation_cache(tmp_path / "plain" / "cache")
    # Folders above tmp_path belong to the machine (a --basetemp made under umask 002 is group
    # writable): only a warning about tmp_path or a folder below it counts. The message names the
    # cache path too, which is below tmp_path, so the offending folder is read from the message.
    reported = [
        Path(str(w.message)[len("folder "):].split(" above the compilation cache")[0])
        for w in caught
        if str(w.message).startswith("folder ")
    ]
    assert not [p for p in reported if p == tmp_path or tmp_path in p.parents]
