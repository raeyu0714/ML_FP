#!/usr/bin/env python3
"""Convert pinned MegaDepth-X samples into pickle-free pair metadata.

The official 24_mix files contain NumPy object arrays. This converter first
verifies every file against the SHA-256 recorded by R2.2, then deserializes it
with a restricted unpickler. Outputs contain only numeric and Unicode arrays.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import pickle
import shutil
import struct
import time
import zipfile
from collections import Counter, OrderedDict
from pathlib import Path, PurePosixPath
from typing import BinaryIO

import numpy as np


CONTRACT_VERSION = "g2l-megadepthx-metadata-conversion-v1"
ALLOWED_NUMPY_GLOBALS = {
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy.core.numeric", "_frombuffer"),
    ("numpy._core.numeric", "_frombuffer"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--stage-inventory", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--converted-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--minimum-images", type=int, default=20)
    parser.add_argument("--minimum-pairs", type=int, default=50)
    parser.add_argument("--projection-pairs", type=int, default=16)
    parser.add_argument("--projection-grid", type=int, default=12)
    parser.add_argument("--reserve-free-gib", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=20260905)
    return parser.parse_args()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_key(seed: int, value: str) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode("utf-8")).hexdigest()


def safe_relative(value: str) -> str:
    path = PurePosixPath(value.replace("\\", "/"))
    if path.is_absolute() or not path.parts or ".." in path.parts or "." in path.parts:
        raise ValueError(f"unsafe relative image name: {value!r}")
    return path.as_posix()


class RestrictedNumpyUnpickler(pickle.Unpickler):
    """Allow only the NumPy constructors required by np.save object arrays."""

    def __init__(self, file: BinaryIO, globals_used: list[str]):
        super().__init__(file, fix_imports=False, encoding="ASCII", errors="strict")
        self.globals_used = globals_used

    def find_class(self, module: str, name: str):
        key = (module, name)
        self.globals_used.append(f"{module}.{name}")
        if key not in ALLOWED_NUMPY_GLOBALS:
            raise pickle.UnpicklingError(f"forbidden pickle global: {module}.{name}")
        imported = importlib.import_module(module)
        return getattr(imported, name)

    def persistent_load(self, pid):
        raise pickle.UnpicklingError(f"persistent pickle IDs are forbidden: {pid!r}")


def restricted_object_member(npz_path: Path, key: str) -> tuple[np.ndarray, dict]:
    member = f"{key}.npy"
    globals_used: list[str] = []
    with zipfile.ZipFile(npz_path) as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError(f"CRC failure in {bad_member}")
        if member not in archive.namelist():
            raise KeyError(f"missing {member}")
        with archive.open(member) as handle:
            version = np.lib.format.read_magic(handle)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(handle)
            elif version in {(2, 0), (3, 0)}:
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(handle)
            else:
                raise ValueError(f"unsupported NPY format {version}")
            if not dtype.hasobject:
                raise ValueError(
                    "sampled_cases is expected to be the official object-array schema"
                )
            array = RestrictedNumpyUnpickler(handle, globals_used).load()
    if not isinstance(array, np.ndarray):
        raise TypeError("restricted payload did not produce a NumPy array")
    if tuple(array.shape) != tuple(shape) or bool(array.flags.f_contiguous and not array.flags.c_contiguous) != bool(fortran):
        raise ValueError("deserialized object-array header does not match payload")
    return array, {
        "member": member,
        "format_version": list(version),
        "shape": list(shape),
        "dtype": str(dtype),
        "allowed_globals_used": sorted(set(globals_used)),
    }


def image_dimensions(path: Path) -> tuple[int, int]:
    """Return (height, width) for JPEG, PNG, or PNM using only stdlib."""
    with path.open("rb") as handle:
        signature = handle.read(24)
        if signature.startswith(b"\x89PNG\r\n\x1a\n"):
            width, height = struct.unpack(">II", signature[16:24])
            return int(height), int(width)
        if signature[:2] == b"\xff\xd8":
            handle.seek(2)
            while True:
                byte = handle.read(1)
                while byte == b"\xff":
                    byte = handle.read(1)
                if not byte:
                    break
                marker = byte[0]
                if marker in {0xD8, 0xD9}:
                    continue
                length_raw = handle.read(2)
                if len(length_raw) != 2:
                    break
                length = struct.unpack(">H", length_raw)[0]
                if length < 2:
                    raise ValueError(f"invalid JPEG segment in {path}")
                if marker in {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}:
                    payload = handle.read(5)
                    if len(payload) != 5:
                        break
                    height, width = struct.unpack(">HH", payload[1:5])
                    return int(height), int(width)
                handle.seek(length - 2, os.SEEK_CUR)
        if signature[:2] in {b"P5", b"P6"}:
            handle.seek(0)
            tokens: list[bytes] = []
            while len(tokens) < 4:
                line = handle.readline()
                if not line:
                    break
                line = line.split(b"#", 1)[0]
                tokens.extend(line.split())
            if len(tokens) >= 4:
                return int(tokens[2]), int(tokens[1])
    raise ValueError(f"unsupported or corrupt image header: {path}")


def read_depth(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        if "depth" not in data.files:
            raise KeyError(f"depth key missing: {path}")
        depth = np.asarray(data["depth"], dtype=np.float32)
    if depth.ndim != 2:
        raise ValueError(f"depth is not two-dimensional: {path}")
    return depth


def validate_matrix(name: str, value: object, shape: tuple[int, int]) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"invalid {name}: expected finite {shape}, got {array.shape}")
    return array


def find_component_root(scene_root: Path, component: str) -> Path:
    candidates = []
    for path in [scene_root, *scene_root.rglob(component)]:
        if not path.is_dir() or path.name != component:
            continue
        names = {item.name for item in path.iterdir() if item.is_dir()}
        if {"images", "depths", "sparse"}.issubset(names):
            candidates.append(path)
    candidates = sorted(set(candidates), key=str)
    if len(candidates) != 1:
        raise RuntimeError(f"expected one component {component} under {scene_root}, found {candidates}")
    return candidates[0]


def expected_hash_map(stage_inventory: dict) -> dict[tuple[str, str, str], str]:
    result = {}
    for asset in stage_inventory.get("assets", []):
        kind = str(asset.get("kind", ""))
        scene = str(asset.get("scene", ""))
        component = str(asset.get("component", ""))
        digest = asset.get("sha256")
        if digest:
            result[(kind, scene, component)] = str(digest)
    return result


def collect_component(
    *,
    sample_path: Path,
    component_root: Path,
    data_root: Path,
) -> tuple[dict[str, dict], Counter[tuple[str, str]], list[int], dict]:
    sampled_cases, pickle_audit = restricted_object_member(sample_path, "sampled_cases")
    image_meta: dict[str, dict] = {}
    pair_counts: Counter[tuple[str, str]] = Counter()
    case_sizes: list[int] = []
    total_edges = 0
    for case_index, raw_case in enumerate(sampled_cases.reshape(-1).tolist()):
        if not isinstance(raw_case, dict) or set(raw_case) != {"imgs", "edges"}:
            raise ValueError(f"case {case_index} must contain exactly imgs and edges")
        raw_images = raw_case["imgs"]
        raw_edges = raw_case["edges"]
        if not isinstance(raw_images, dict) or not isinstance(raw_edges, (list, tuple)):
            raise TypeError(f"invalid case container types at index {case_index}")
        case_sizes.append(len(raw_images))
        case_names = set()
        for raw_name, raw_meta in raw_images.items():
            if not isinstance(raw_name, str) or not isinstance(raw_meta, dict):
                raise TypeError(f"invalid image metadata in case {case_index}")
            name = safe_relative(raw_name)
            K = validate_matrix("K", raw_meta.get("K"), (3, 3))
            c2w = validate_matrix("c2w", raw_meta.get("c2w"), (4, 4))
            image_path = component_root / "images" / Path(name)
            depth_path = component_root / "depths" / Path(f"{name}.npz")
            if not image_path.is_file() or not depth_path.is_file():
                raise FileNotFoundError(f"image/depth pair does not resolve for {name}")
            record = {
                "K": K,
                "c2w": c2w,
                "image_path": image_path.relative_to(data_root).as_posix(),
                "depth_path": depth_path.relative_to(data_root).as_posix(),
            }
            previous = image_meta.get(name)
            if previous is not None:
                if not np.allclose(previous["K"], K, rtol=0, atol=1e-8) or not np.allclose(
                    previous["c2w"], c2w, rtol=0, atol=1e-8
                ):
                    raise ValueError(f"inconsistent repeated camera metadata for {name}")
            else:
                image_meta[name] = record
            case_names.add(name)
        for edge in raw_edges:
            if not isinstance(edge, (list, tuple)) or len(edge) != 2:
                raise ValueError(f"invalid edge in case {case_index}: {edge!r}")
            first, second = (safe_relative(str(edge[0])), safe_relative(str(edge[1])))
            if first == second or first not in case_names or second not in case_names:
                raise ValueError(f"invalid edge endpoints in case {case_index}: {edge!r}")
            pair_counts[tuple(sorted((first, second)))] += 1
            total_edges += 1
    return image_meta, pair_counts, case_sizes, {
        "sample_case_count": len(case_sizes),
        "case_size_min": min(case_sizes, default=0),
        "case_size_max": max(case_sizes, default=0),
        "total_edge_occurrences": total_edges,
        "pickle_audit": pickle_audit,
    }


def camera_audit(names: list[str], metadata: dict[str, dict], data_root: Path) -> dict:
    valid_K = 0
    valid_pose = 0
    valid_depth = 0
    positive_depth_fractions = []
    depths_matching_image_shape = 0
    centers = []
    failures = []
    for name in names:
        meta = metadata[name]
        K = meta["K"]
        c2w = meta["c2w"]
        try:
            if K[0, 0] <= 0 or K[1, 1] <= 0 or not np.allclose(K[2], [0, 0, 1], atol=1e-6):
                raise ValueError("invalid focal length or K bottom row")
            valid_K += 1
            rotation = c2w[:3, :3]
            if not np.allclose(c2w[3], [0, 0, 0, 1], atol=1e-6):
                raise ValueError("invalid c2w bottom row")
            if not np.allclose(rotation.T @ rotation, np.eye(3), atol=2e-3):
                raise ValueError("rotation is not orthonormal")
            if not math.isclose(float(np.linalg.det(rotation)), 1.0, abs_tol=2e-3):
                raise ValueError("rotation determinant is not one")
            valid_pose += 1
            centers.append(c2w[:3, 3])
            image_path = data_root / meta["image_path"]
            depth_path = data_root / meta["depth_path"]
            height, width = image_dimensions(image_path)
            depth = read_depth(depth_path)
            finite_positive = np.isfinite(depth) & (depth > 0)
            fraction = float(finite_positive.mean())
            positive_depth_fractions.append(fraction)
            if fraction <= 0:
                raise ValueError("depth has no finite positive values")
            valid_depth += 1
            if depth.shape == (height, width):
                depths_matching_image_shape += 1
            else:
                raise ValueError(f"image/depth shape mismatch {(height, width)} vs {depth.shape}")
        except Exception as exception:
            failures.append({"name": name, "reason": f"{type(exception).__name__}: {exception}"})
    count = len(names)
    center_array = np.asarray(centers) if centers else np.empty((0, 3))
    center_spread = float(np.linalg.norm(np.std(center_array, axis=0))) if len(center_array) else 0.0
    return {
        "image_count": count,
        "valid_intrinsics_fraction": valid_K / max(count, 1),
        "valid_pose_fraction": valid_pose / max(count, 1),
        "valid_depth_fraction": valid_depth / max(count, 1),
        "image_depth_shape_match_fraction": depths_matching_image_shape / max(count, 1),
        "positive_depth_fraction_min": min(positive_depth_fractions, default=0.0),
        "positive_depth_fraction_median": float(np.median(positive_depth_fractions)) if positive_depth_fractions else 0.0,
        "camera_center_spread": center_spread,
        "failure_count": len(failures),
        "failure_examples": failures[:20],
    }


class DepthCache:
    def __init__(self, data_root: Path, capacity: int = 4):
        self.data_root = data_root
        self.capacity = capacity
        self.values: OrderedDict[str, np.ndarray] = OrderedDict()

    def get(self, relative: str) -> np.ndarray:
        if relative in self.values:
            self.values.move_to_end(relative)
            return self.values[relative]
        value = read_depth(self.data_root / relative)
        self.values[relative] = value
        if len(self.values) > self.capacity:
            self.values.popitem(last=False)
        return value


def project_pair(
    first: dict,
    second: dict,
    depths: DepthCache,
    grid_size: int,
) -> dict:
    depth0 = depths.get(first["depth_path"])
    depth1 = depths.get(second["depth_path"])
    height0, width0 = depth0.shape
    height1, width1 = depth1.shape
    ys = np.linspace(0, height0 - 1, grid_size + 2, dtype=np.int64)[1:-1]
    xs = np.linspace(0, width0 - 1, grid_size + 2, dtype=np.int64)[1:-1]
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    z0 = depth0[yy, xx].reshape(-1).astype(np.float64)
    source_valid = np.isfinite(z0) & (z0 > 0)
    if not source_valid.any():
        return {"source_valid": 0, "in_bounds": 0, "depth_consistent": 0}
    pixels = np.stack(
        [xx.reshape(-1), yy.reshape(-1), np.ones(xx.size, dtype=np.float64)], axis=0
    )[:, source_valid]
    z0 = z0[source_valid]
    camera0 = np.linalg.solve(first["K"], pixels) * z0[None]
    world = first["c2w"][:3, :3] @ camera0 + first["c2w"][:3, 3:4]
    w2c1 = np.linalg.inv(second["c2w"])
    camera1 = w2c1[:3, :3] @ world + w2c1[:3, 3:4]
    z1 = camera1[2]
    projected = second["K"] @ camera1
    u = projected[0] / np.maximum(z1, 1e-12)
    v = projected[1] / np.maximum(z1, 1e-12)
    in_bounds = (
        (z1 > 1e-6)
        & np.isfinite(u)
        & np.isfinite(v)
        & (u >= 0)
        & (u <= width1 - 1)
        & (v >= 0)
        & (v <= height1 - 1)
    )
    consistent = 0
    if in_bounds.any():
        ui = np.rint(u[in_bounds]).astype(np.int64)
        vi = np.rint(v[in_bounds]).astype(np.int64)
        observed = depth1[vi, ui].astype(np.float64)
        predicted = z1[in_bounds]
        observed_valid = np.isfinite(observed) & (observed > 0)
        relative_error = np.abs(observed - predicted) / np.maximum(
            np.maximum(observed, predicted), 1e-6
        )
        consistent = int(np.sum(observed_valid & (relative_error < 0.1)))
    return {
        "source_valid": int(source_valid.sum()),
        "in_bounds": int(in_bounds.sum()),
        "depth_consistent": consistent,
    }


def projection_audit(
    pairs: list[tuple[str, str]],
    metadata: dict[str, dict],
    data_root: Path,
    checks: int,
    grid_size: int,
    seed: int,
    label: str,
) -> dict:
    selected = sorted(pairs, key=lambda pair: stable_key(seed, f"{label}:{pair}"))[:checks]
    depth_cache = DepthCache(data_root)
    records = []
    for first, second in selected:
        forward = project_pair(metadata[first], metadata[second], depth_cache, grid_size)
        reverse = project_pair(metadata[second], metadata[first], depth_cache, grid_size)
        totals = {key: forward[key] + reverse[key] for key in forward}
        records.append({
            "pair": [first, second],
            **totals,
            "in_bounds_fraction": totals["in_bounds"] / max(totals["source_valid"], 1),
            "depth_consistent_fraction_of_in_bounds": totals["depth_consistent"] / max(totals["in_bounds"], 1),
        })
    return {
        "pairs_checked": len(records),
        "pairs_with_in_bounds_projection": sum(item["in_bounds"] > 0 for item in records),
        "median_in_bounds_fraction": float(np.median([item["in_bounds_fraction"] for item in records])) if records else 0.0,
        "median_depth_consistent_fraction_of_in_bounds": float(
            np.median([item["depth_consistent_fraction_of_in_bounds"] for item in records])
        ) if records else 0.0,
        "records": records,
    }


def save_numeric_metadata(
    path: Path,
    scene: str,
    component: str,
    names: list[str],
    metadata: dict[str, dict],
    pair_counts: Counter[tuple[str, str]],
    case_sizes: list[int],
) -> dict:
    index = {name: position for position, name in enumerate(names)}
    pairs = sorted(pair_counts)
    K = np.stack([metadata[name]["K"] for name in names]).astype(np.float64)
    c2w = np.stack([metadata[name]["c2w"] for name in names]).astype(np.float64)
    w2c = np.linalg.inv(c2w)
    arrays = {
        "contract_version": np.asarray(CONTRACT_VERSION),
        "scene_name": np.asarray(scene),
        "component_id": np.asarray(component),
        "image_names": np.asarray(names, dtype=np.str_),
        "image_paths": np.asarray([metadata[name]["image_path"] for name in names], dtype=np.str_),
        "depth_paths": np.asarray([metadata[name]["depth_path"] for name in names], dtype=np.str_),
        "intrinsics": K,
        "poses_c2w": c2w,
        "poses_w2c": w2c,
        "pair_indices": np.asarray([[index[a], index[b]] for a, b in pairs], dtype=np.int32).reshape(-1, 2),
        "pair_occurrences": np.asarray([pair_counts[pair] for pair in pairs], dtype=np.int32),
        "case_sizes": np.asarray(case_sizes, dtype=np.int32),
    }
    if any(value.dtype.hasobject for value in arrays.values()):
        raise AssertionError("converter attempted to save an object array")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)
    with np.load(path, allow_pickle=False) as verification:
        if set(verification.files) != set(arrays):
            raise RuntimeError("converted metadata keys changed during save")
        if any(verification[key].dtype.hasobject for key in verification.files):
            raise RuntimeError("converted metadata still contains object arrays")
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "keys": sorted(arrays),
        "contains_object_arrays": False,
    }


def optional_license_audit(path: Path, selected_paths: list[str]) -> dict:
    """Join license rows when PyArrow is already available; never install at runtime."""
    try:
        import pyarrow.parquet as pq
    except Exception as exception:
        return {
            "status": "dependency_unavailable",
            "coverage_fraction": None,
            "reason": f"{type(exception).__name__}: {exception}",
            "raw_image_redistribution_authorized": False,
        }
    try:
        table = pq.read_table(
            path,
            columns=["name_in_megadepth-x", "license_id", "license_url", "license_short_name"],
        )
    except Exception as exception:
        return {
            "status": "read_error",
            "coverage_fraction": None,
            "reason": f"{type(exception).__name__}: {exception}",
            "raw_image_redistribution_authorized": False,
        }
    wanted = set(selected_paths)
    names = table.column("name_in_megadepth-x").to_pylist()
    found_indices = [index for index, value in enumerate(names) if value in wanted]
    found = {names[index] for index in found_indices}
    licenses = Counter(
        str(table.column("license_short_name")[index].as_py()) for index in found_indices
    )
    return {
        "status": "joined",
        "selected_image_count": len(wanted),
        "matched_license_rows": len(found),
        "coverage_fraction": len(found) / max(len(wanted), 1),
        "license_short_name_counts": dict(sorted(licenses.items())),
        "raw_image_redistribution_authorized": False,
    }


def main() -> None:
    args = parse_args()
    manifest_path = args.manifest.expanduser().resolve()
    stage_inventory_path = args.stage_inventory.expanduser().resolve()
    data_root = args.data_root.expanduser().resolve()
    converted_root = args.converted_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    stage_inventory = json.loads(stage_inventory_path.read_text(encoding="utf-8"))
    if stage_inventory.get("manifest_sha256") != sha256_file(manifest_path):
        raise RuntimeError("R2.2 inventory was produced from a different manifest")
    if Path(stage_inventory.get("data_root", "")).resolve() != data_root:
        raise RuntimeError("R2.2 data root does not match this conversion root")
    hashes = expected_hash_map(stage_inventory)
    free_before = shutil.disk_usage(data_root).free / 2**30
    if free_before < args.reserve_free_gib:
        raise RuntimeError("storage reserve is already below the configured minimum")

    component_records = []
    selected_license_paths: list[str] = []
    for scene_entry in manifest["scenes"]:
        scene = scene_entry["name"]
        scene_root = data_root / "scenes" / scene
        archive_expected = hashes.get(("scene_archive", scene, ""))
        marker_path = scene_root / ".g2l_extract.json"
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        if marker.get("archive_sha256") != archive_expected:
            raise RuntimeError(f"archive extraction marker mismatch for {scene}")
        for component in scene_entry["components"]:
            print(f"Converting {scene}/{component}...", flush=True)
            component_root = find_component_root(scene_root, component)
            sample_path = data_root / "train_samples" / scene / component / "24_mix.npz"
            expected = hashes.get(("train_sample", scene, component))
            observed = sha256_file(sample_path)
            if expected is None or observed != expected:
                raise RuntimeError(f"pinned train-sample SHA-256 mismatch for {scene}/{component}")
            image_meta, pair_counts, case_sizes, sample_audit = collect_component(
                sample_path=sample_path,
                component_root=component_root,
                data_root=data_root,
            )
            names = sorted(image_meta)
            pairs = sorted(pair_counts)
            camera = camera_audit(names, image_meta, data_root)
            projection = projection_audit(
                pairs,
                image_meta,
                data_root,
                args.projection_pairs,
                args.projection_grid,
                args.seed,
                f"{scene}/{component}",
            )
            converted = save_numeric_metadata(
                converted_root / scene / f"{component}.npz",
                scene,
                component,
                names,
                image_meta,
                pair_counts,
                case_sizes,
            )
            checks = {
                "minimum_images": len(names) >= args.minimum_images,
                "minimum_unique_pairs": len(pairs) >= args.minimum_pairs,
                "all_intrinsics_valid": camera["valid_intrinsics_fraction"] == 1.0,
                "all_poses_valid": camera["valid_pose_fraction"] == 1.0,
                "all_depths_valid": camera["valid_depth_fraction"] == 1.0,
                "all_image_depth_shapes_match": camera["image_depth_shape_match_fraction"] == 1.0,
                "nonzero_camera_center_spread": camera["camera_center_spread"] > 1e-8,
                "projection_smoke_has_support": projection["pairs_with_in_bounds_projection"] > 0,
                "converted_output_pickle_free": not converted["contains_object_arrays"],
            }
            component_records.append(
                {
                    "scene": scene,
                    "split": scene_entry["split"],
                    "component": component,
                    "sample_path": str(sample_path),
                    "sample_sha256_verified": True,
                    "sample_audit": sample_audit,
                    "unique_images": len(names),
                    "unique_pairs": len(pairs),
                    "camera_depth_audit": camera,
                    "projection_audit": projection,
                    "converted": converted,
                    "checks": checks,
                    "eligible_for_geometry_smoke": all(checks.values()),
                }
            )
            selected_license_paths.extend(
                f"{scene}/{component}/images/{name}" for name in names
            )

    license_path = data_root / "license" / "license.parquet"
    license_expected = hashes.get(("license_metadata", "", ""))
    license_hash_verified = license_expected is not None and sha256_file(license_path) == license_expected
    if not license_hash_verified:
        raise RuntimeError("pinned license metadata SHA-256 mismatch")
    license_audit = optional_license_audit(license_path, selected_license_paths)
    free_after = shutil.disk_usage(data_root).free / 2**30
    split_scenes = {
        split: sorted({item["scene"] for item in component_records if item["split"] == split})
        for split in ("train", "validation")
    }
    checks = {
        "all_ten_components_converted": len(component_records) == 10,
        "all_components_geometry_eligible": all(
            item["eligible_for_geometry_smoke"] for item in component_records
        ),
        "six_train_scenes": len(split_scenes["train"]) == 6,
        "two_validation_scenes": len(split_scenes["validation"]) == 2,
        "scene_split_overlap_empty": not set(split_scenes["train"]).intersection(
            split_scenes["validation"]
        ),
        "all_sample_hashes_verified": all(
            item["sample_sha256_verified"] for item in component_records
        ),
        "license_metadata_hash_verified": license_hash_verified,
        "storage_reserve_preserved": free_after >= args.reserve_free_gib,
    }
    geometry_authorized = all(checks.values())
    decision = "go_to_geometry_only_training_smoke" if geometry_authorized else "repair_metadata_conversion"
    formal_training_authorized = bool(
        geometry_authorized
        and license_audit.get("coverage_fraction") == 1.0
        and False  # reserved until explicit source/evaluation overlap audit
    )
    report = {
        "contract_version": CONTRACT_VERSION,
        "status": "completed",
        "decision": decision,
        "geometry_only_training_smoke_authorized": geometry_authorized,
        "formal_training_authorized": formal_training_authorized,
        "formal_performance_claim_authorized": False,
        "checks": checks,
        "split_scenes": split_scenes,
        "observed": {
            "components": len(component_records),
            "unique_images_sum_by_component": sum(item["unique_images"] for item in component_records),
            "unique_pairs_sum_by_component": sum(item["unique_pairs"] for item in component_records),
            "converted_bytes": sum(item["converted"]["bytes"] for item in component_records),
            "free_storage_after_gib": free_after,
        },
        "license_audit": license_audit,
        "limitations": [
            "MegaDepth-X sample cases are multi-view graph edges, not dense per-pixel correspondence labels.",
            "Projection checks validate camera/depth compatibility but do not measure XFeat matching accuracy.",
            "Formal training and performance claims remain blocked until explicit source-image/evaluation overlap audit.",
            "Raw-image redistribution remains unauthorized regardless of license-row coverage.",
        ],
        "next_action": (
            "Run a short geometry-only direct sparse-assignment training smoke on the frozen six-scene train split "
            "and evaluate only on the two-scene pilot validation split. Keep RoMa KD and MegaDepth-1500 sealed."
            if geometry_authorized
            else "Inspect component checks, repair conversion or geometry assumptions, and rerun R2.3."
        ),
    }
    inventory = {
        "contract_version": CONTRACT_VERSION,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "manifest_sha256": sha256_file(manifest_path),
        "stage_inventory_sha256": sha256_file(stage_inventory_path),
        "data_root": str(data_root),
        "converted_root": str(converted_root),
        "free_storage_before_gib": free_before,
        "free_storage_after_gib": free_after,
        "components": component_records,
    }
    atomic_json(output_dir / "decision.json", report)
    atomic_json(output_dir / "inventory.json", inventory)
    lines = [
        "# R2.3 MegaDepth-X metadata and geometry gate",
        "",
        f"- Decision: **{decision}**",
        f"- Geometry-only training smoke authorized: **{geometry_authorized}**",
        f"- Formal training authorized: **{formal_training_authorized}**",
        f"- Components converted: `{len(component_records)}/10`",
        f"- Component image count sum: `{report['observed']['unique_images_sum_by_component']}`",
        f"- Component pair count sum: `{report['observed']['unique_pairs_sum_by_component']}`",
        f"- Free storage: `{free_after:.2f} GiB`",
        "",
        "All converted NPZ files contain numeric or Unicode arrays only and load with `allow_pickle=False`.",
        "R2.3 is a CPU data/geometry audit; zero GPU utilization is intentional.",
        "",
        "## Next action",
        "",
        report["next_action"],
    ]
    (output_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

