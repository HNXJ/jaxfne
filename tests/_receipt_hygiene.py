"""Shared receipt-hygiene and strict JSON helpers for benchmark regression tests."""

from __future__ import annotations

import re

_LOCAL_PATH_RE = re.compile(r"/(?:home|mnt|Users)/[^\s'\",]+|[A-Za-z]:\\")
_JOB_LABEL_RE = re.compile(r"\blabel\s*=\s*['\"]?[^\s,;)]+", re.IGNORECASE)


def _reject_non_rfc8259_constant(token: str) -> None:
    raise ValueError(f"Non-RFC-8259 JSON constant rejected: {token!r}")


def _assert_no_private_strings(text: str, label: str) -> None:
    m_path = _LOCAL_PATH_RE.search(text)
    assert m_path is None, f"Local filesystem path {m_path.group(0)!r} found in {label}"
    m_lbl = _JOB_LABEL_RE.search(text)
    assert m_lbl is None, f"Job label token {m_lbl.group(0)!r} found in {label}"
