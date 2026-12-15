"""Immutable Hybrid run descriptor persistence and pre-actor validation.

The descriptor pins the run's code/runtime, initial data inputs and exclusive
supplier output namespace. It is deliberately standalone so production startup
can validate it before importing Ray or creating actors.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from types import MappingProxyType

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_SCHEMA = "hybrid-run-descriptor-v1"


def canonical_sha(value) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                     allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _no_symlink(path):
    path = Path(path).absolute()
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("Descriptor paths cannot traverse symlinks")
    return path


def _root(value, *, must_exist=True):
    candidate = _no_symlink(value)
    resolved = candidate.resolve(strict=must_exist)
    if must_exist and not resolved.is_dir():
        raise ValueError("Descriptor-owned path must be a directory")
    return resolved


def _validate_body(body):
    if not isinstance(body, dict) or body.get("schema") != _SCHEMA:
        raise ValueError("Unsupported Hybrid run descriptor schema")
    for key in ("recipe_sha256", "initial_manifest_sha256", "initial_acquisition_sha256",
                "initial_data_checkpoint_sha256", "pool_identity_sha256", "protocol_sha256",
                "metadata_inventory_sha256", "xfeat_sha256"):
        if not isinstance(body.get(key), str) or not _SHA256.fullmatch(body[key]):
            raise ValueError("Descriptor requires exact SHA-256 for " + key)
    if not isinstance(body.get("source_commit"), str) or not re.fullmatch(r"[0-9a-f]{40}", body["source_commit"]):
        raise ValueError("Descriptor requires pinned source commit")
    for key in ("source_snapshot", "native_root", "metadata_root", "supplier_input_root", "supplier_root"):
        if not isinstance(body.get(key), str) or not body[key]:
            raise ValueError("Descriptor requires owned path " + key)
    run_id = body.get("run_id")
    if not isinstance(run_id, str) or not run_id.startswith("hybrid-"):
        raise ValueError("Descriptor requires unique Hybrid run ID")
    if type(body.get("optimizer_updates_target")) is not int or body["optimizer_updates_target"] < 1:
        raise ValueError("Invalid immutable optimizer target")
    if type(body.get("window_updates")) is not int or not 1 <= body["window_updates"] <= 1000:
        raise ValueError("Invalid bounded supplier window")


def make_descriptor(body):
    """Return an immutable mapping with a canonical digest over its body."""
    body = dict(body)
    _validate_body(body)
    return MappingProxyType({**body, "descriptor_sha256": canonical_sha(body)})


def persist_descriptor(path, descriptor):
    """Create once; never replace a descriptor, including during resume."""
    path = _no_symlink(path)
    if not path.parent.is_dir():
        raise FileNotFoundError("Descriptor parent must already exist")
    data = dict(descriptor)
    digest = data.pop("descriptor_sha256", None)
    _validate_body(data)
    if digest != canonical_sha(data):
        raise ValueError("Descriptor digest mismatch")
    raw = (json.dumps({**data, "descriptor_sha256": digest}, sort_keys=True,
                      ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    # O_EXCL ensures concurrent startup cannot replace another run's identity.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        directory = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except BaseException:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        raise
    return descriptor


def validate_descriptor(path, *, expected, source_root, runtime_file, initial_manifest,
                         initial_acquisition, initial_checkpoint, supplier_input_root,
                         supplier_output_parent):
    """Validate immutable identity and ownership before any actor is created.

    ``expected`` is the caller's freshly-derived descriptor body; it must match
    every persisted field, preventing changes to CLI paths or training intent.
    """
    path = _no_symlink(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    digest = value.pop("descriptor_sha256", None)
    _validate_body(value)
    if digest != canonical_sha(value):
        raise ValueError("Persisted descriptor SHA-256 mismatch")
    if value != dict(expected):
        raise ValueError("Resume arguments/source/runtime differ from immutable run descriptor")
    source = _root(source_root)
    if _root(value["source_snapshot"]) != source:
        raise ValueError("Descriptor source snapshot differs from validated source root")
    for artifact, key in ((initial_manifest, "initial_manifest_sha256"),
                          (initial_acquisition, "initial_acquisition_sha256"),
                          (initial_checkpoint, "initial_data_checkpoint_sha256"),
                          (runtime_file, "xfeat_sha256")):
        candidate = _no_symlink(artifact)
        if not candidate.is_file() or file_sha256(candidate) != value[key]:
            raise ValueError("Pinned descriptor input/runtime SHA mismatch: " + key)
    supplier_in = _root(supplier_input_root)
    output_parent = _root(supplier_output_parent)
    if output_parent == supplier_in or output_parent.is_relative_to(supplier_in):
        raise ValueError("Supplier output parent must be outside read-only supplier inputs")
    supplier = _root(value["supplier_root"], must_exist=False)
    if supplier.parent != output_parent or not supplier.name.startswith("hybrid-window-supply-"):
        raise ValueError("Supplier root must be the exact unique run-owned child")
    if supplier.exists() and not supplier.is_dir():
        raise ValueError("Existing supplier root must be a directory")
    return MappingProxyType({**value, "descriptor_sha256": digest})
