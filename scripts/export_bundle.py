"""Portable ``.binpkg`` bundle exporter, verifier, inspector, and importer for ``bin`` (§3.9)."""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime as dt
import importlib.metadata
import json
import math
import os
import pathlib
import pickle
import shutil
import sqlite3
import sys
import tempfile
import tomllib
import uuid
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from rich.console import Console
from rich.markup import escape as _esc
from rich.panel import Panel
from rich.table import Table

if TYPE_CHECKING:
    import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import _bundle_io as _bio  # noqa: E402
from scripts._bundle_io import (  # noqa: E402
    BASE_DB_FILENAME,
    BUNDLE_FORMAT_VERSION,
    CHUNK_BYTES,
    DEFAULT_MAX_BUNDLE_BYTES,
    MANIFEST_FILENAME,
    MAX_MANIFEST_BYTES,
    PACKS_DIRNAME,
    SIDECAR_SUFFIXES,
    SQLITE_MAGIC,
    TIED_EMA_PREFIXES,
    USER_DB_FILENAME,
    VALID_WEIGHT_DTYPES,
    VALID_WEIGHT_FORMATS,
    VECTORS_FILENAME,
    is_safetensors_available,
    is_tensor_dict,
    propagate_tied_ema,
    tensor_storage_sig,
)
from src import config as _cfg  # noqa: E402
from src.experiment import _unique_tmp_path, get_git_revision  # noqa: E402
from src.memory.store import MULTI_VALUED_REL_TYPES, SCHEMA_VERSION, MemoryStore  # noqa: E402

__all__ = [
    "BASE_DB_FILENAME",
    "BUNDLE_FORMAT_VERSION",
    "DEFAULT_MAX_BUNDLE_BYTES",
    "MANIFEST_FILENAME",
    "MAX_MANIFEST_BYTES",
    "PACKS_DIRNAME",
    "SIDECAR_SUFFIXES",
    "TIED_EMA_PREFIXES",
    "USER_DB_FILENAME",
    "VALID_WEIGHT_DTYPES",
    "VALID_WEIGHT_FORMATS",
    "VECTORS_FILENAME",
    "ExportResult",
    "ImportResult",
    "InspectResult",
    "default_package_version",
    "export_bundle",
    "extract_weights_from_checkpoint",
    "import_bundle",
    "inspect_bundle",
    "is_safetensors_available",
    "is_tensor_dict",
    "load_bundle_weights",
    "load_safetensors_dict",
    "main",
    "propagate_tied_ema",
    "read_verified_binpkg_weights",
    "tensor_storage_sig",
]


def _to_json_dict(dc: Any) -> dict[str, Any]:
    return {
        f.name: (str(v) if isinstance(v, pathlib.Path) else ([str(x) for x in v] if isinstance(v, tuple) else v))
        for f in dataclasses.fields(dc)
        for v in (getattr(dc, f.name),)
    }


@dataclass(frozen=True)
class ExportResult:
    """Summary returned by :func:`export_bundle`."""

    output_path: pathlib.Path
    manifest: dict[str, Any]
    members: tuple[str, ...]
    total_bytes: int
    to_dict = _to_json_dict


@dataclass(frozen=True)
class ImportResult:
    """Summary returned by :func:`import_bundle`."""

    bundle_path: pathlib.Path
    target_dir: pathlib.Path
    manifest: dict[str, Any]
    weights_path: pathlib.Path
    base_db_path: pathlib.Path
    user_db_path: pathlib.Path
    pack_paths: tuple[pathlib.Path, ...]
    vectors_path: pathlib.Path | None
    user_memory_action: str
    verified_files: int
    to_dict = _to_json_dict


@dataclass(frozen=True)
class InspectResult:
    """Summary returned by :func:`inspect_bundle`."""

    bundle_path: pathlib.Path
    manifest: dict[str, Any]
    members: tuple[str, ...]
    all_stored: bool
    total_bytes: int
    verified: bool
    to_dict = _to_json_dict


def default_package_version(repo_root: pathlib.Path | None = None) -> str:
    """Return ``[project].version`` from ``pyproject.toml`` (fallback ``0.1.0``)."""
    pp = (repo_root or ROOT).resolve() / "pyproject.toml"
    if pp.is_file():
        with contextlib.suppress(OSError, tomllib.TOMLDecodeError):
            ver = tomllib.loads(pp.read_text(encoding="utf-8")).get("project", {}).get("version")
            if isinstance(ver, str) and ver.strip():
                return ver.strip()
    with contextlib.suppress(importlib.metadata.PackageNotFoundError):
        return importlib.metadata.version("bin")
    return "0.1.0"


def load_safetensors_dict(
    path: str | pathlib.Path | bytes | bytearray,
    *,
    map_location: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    """Load a non-empty pure tensor dict from a ``.safetensors`` file or raw bytes."""
    return _bio.load_safetensors_dict(path, map_location=map_location, _st_avail_fn=lambda: is_safetensors_available())


def load_bundle_weights(
    weights_path: str | pathlib.Path,
    *,
    map_location: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    """Load an exported ``weights.pt`` (``weights_only=True``) or ``weights.safetensors`` file."""
    return _bio.load_bundle_weights(weights_path, map_location=map_location, _st_avail_fn=lambda: is_safetensors_available())


def _load_checkpoint_payload(
    checkpoint_or_payload: str | pathlib.Path | Mapping[str, Any], *, allow_unsafe_pickle: bool
) -> Mapping[str, Any]:
    if isinstance(checkpoint_or_payload, Mapping):
        return checkpoint_or_payload
    path = pathlib.Path(checkpoint_or_payload).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")
    if path.suffix.lower() == ".safetensors":
        return load_safetensors_dict(path, map_location="cpu")
    th = _bio._torch()
    try:
        loaded = th.load(path, map_location="cpu", weights_only=not allow_unsafe_pickle)
    except (pickle.UnpicklingError, RuntimeError, EOFError, zipfile.BadZipFile, TypeError, ValueError) as exc:
        if allow_unsafe_pickle:
            raise ValueError(f"Failed to load checkpoint {path.name}: {exc}") from exc
        raise ValueError(
            f"Checkpoint {path.name} rejected by weights_only=True (pass allow_unsafe_pickle=True "
            f"or --allow-unsafe-pickle only for trusted legacy checkpoints): {exc}"
        ) from exc
    _bio._req(isinstance(loaded, Mapping), f"Checkpoint at {path} must be a mapping, got {type(loaded).__name__}")
    return loaded


def extract_weights_from_checkpoint(
    checkpoint_or_payload: str | pathlib.Path | Mapping[str, Any],
    *,
    prefer_ema: bool = True,
    weights_dtype: str = "keep",
    allow_unsafe_pickle: bool = False,
) -> tuple[dict[str, torch.Tensor], str, dict[str, Any] | None]:
    """Extract independent CPU tensors, ``weights_source`` (``'ema'|'model'``), and embedded config.

    Loads ``.pt`` checkpoints strictly with ``weights_only=True`` by default. Set
    ``allow_unsafe_pickle=True`` only for trusted legacy checkpoints containing non-tensor pickles.
    """
    _bio._req_bool(prefer_ema, "prefer_ema")
    _bio._req_bool(allow_unsafe_pickle, "allow_unsafe_pickle")
    target_dtype = _bio._resolve_dtype(weights_dtype)
    payload = _load_checkpoint_payload(checkpoint_or_payload, allow_unsafe_pickle=allow_unsafe_pickle)

    emb_cfg = next((dict(payload[k]) for k in ("config_resolved", "resolved_config") if isinstance(payload.get(k), Mapping)), None)
    base_sd = next((payload[k] for k in ("model_state_dict", "model", "state_dict") if is_tensor_dict(payload.get(k))), None)
    ema_sd: Mapping[str, torch.Tensor] | None = None
    if prefer_ema:
        for k in ("ema_state_dict", "ema"):
            raw = payload.get(k)
            if isinstance(raw, Mapping):
                ema_sd = raw["shadow"] if is_tensor_dict(raw.get("shadow")) else (raw if is_tensor_dict(raw) else None)
                if ema_sd is not None:
                    break

    if ema_sd is not None:
        return propagate_tied_ema(base_sd, ema_sd, clone_tensors=True, target_device="cpu", target_dtype=target_dtype), "ema", emb_cfg
    if base_sd is not None:
        return propagate_tied_ema(base_sd, None, clone_tensors=True, target_device="cpu", target_dtype=target_dtype), "model", emb_cfg
    if is_tensor_dict(payload):
        return propagate_tied_ema(payload, None, clone_tensors=True, target_device="cpu", target_dtype=target_dtype), "model", None
    raise ValueError(f"No model or EMA tensors found in checkpoint (keys: {sorted(str(k) for k in payload)})")


_MODEL_STATE_PREFIXES: tuple[str, ...] = (
    "prelude.",
    "coda.",
    "reasoning_core.",
    "concept_encoder.",
    "fact_encoder.",
    "delta_memory.",
    "verifier.",
    "world_model.",
    "construction_scorer.",
)


def _staging_tmp_root(repo_root: pathlib.Path, paths_cfg: _cfg.PathsConfig | None = None) -> pathlib.Path:
    """Return configured staging temp root (``paths.cache['tmp']``), creating it if missing."""
    pc = paths_cfg if paths_cfg is not None else _cfg.load_paths_config(repo_root)
    tmp_root = pathlib.Path(pc.cache["tmp"])
    tmp_root.mkdir(parents=True, exist_ok=True)
    return tmp_root


def _validate_bundle_tensors(
    tensors: Mapping[str, Any],
    *,
    preset_name: str,
    variant_name: str,
    config_resolved: Mapping[str, Any] | None,
    model_cfg: _cfg.ModelConfig | None,
) -> None:
    """Reject non-finite/complex weights and mismatched preset/variant model state_dicts."""
    th = _bio._torch()
    _bio._req(isinstance(tensors, Mapping) and len(tensors) > 0, "Bundle weights must be a non-empty tensor mapping")
    for k, v in tensors.items():
        _bio._req(isinstance(v, th.Tensor), f"Non-tensor entry for bundle weight {k!r}: {type(v).__name__}")
        _bio._req(not v.is_complex(), f"Complex tensor forbidden in bundle weight {k!r}")
        if v.is_floating_point():
            _bio._req(bool(th.isfinite(v).all().item()), f"Non-finite values (NaN/Inf) in bundle weight {k!r}")
    if isinstance(config_resolved, Mapping):
        cp, cv = config_resolved.get("preset_name"), config_resolved.get("variant_name")
        _bio._req(cp is None or str(cp) == preset_name, f"Bundle preset mismatch: manifest has {preset_name!r}, config_resolved has {cp!r}")
        _bio._req(cv is None or str(cv) == variant_name, f"Bundle variant mismatch: manifest has {variant_name!r}, config_resolved has {cv!r}")
    if model_cfg is None:
        return
    _bio._req(preset_name in model_cfg.presets, f"Unknown bundle preset {preset_name!r}")
    _bio._req(variant_name in model_cfg.variants, f"Unknown bundle variant {variant_name!r}")
    if any(str(k).startswith(_MODEL_STATE_PREFIXES) for k in tensors):
        from src.core import build_variant_model

        ref_mc = model_cfg
        if isinstance(config_resolved, Mapping):
            cmem = config_resolved.get("memory")
            if isinstance(cmem, Mapping) and isinstance((dbs := cmem.get("delta_beta_scale")), (int, float)) and not isinstance(dbs, bool) and math.isfinite(float(dbs)) and 0.0 < float(dbs) <= 2.0:
                ref_mc = dataclasses.replace(ref_mc, memory=dataclasses.replace(ref_mc.memory, delta_beta_scale=float(dbs)))
            crea = config_resolved.get("reasoning")
            chalt = crea.get("halting") if isinstance(crea, Mapping) else None
            if isinstance(chalt, Mapping) and isinstance((hm := chalt.get("mode")), str) and hm in _cfg.VALID_HALTING_MODES:
                ref_mc = dataclasses.replace(ref_mc, reasoning=dataclasses.replace(ref_mc.reasoning, halting=dataclasses.replace(ref_mc.reasoning.halting, mode=str(hm))))
        ref_eff = _cfg.resolve_effective_config(
            ref_mc,
            cuda_available=False,
            preset_override=preset_name,
            variant_override=variant_name,
        )
        ref_sd = build_variant_model(ref_eff).state_dict()
        missing = sorted(set(ref_sd) - set(tensors))
        unexpected = sorted(set(tensors) - set(ref_sd))
        _bio._req(
            not missing and not unexpected,
            f"Bundle weight keys incompatible with {preset_name}/{variant_name}: missing={len(missing)}, unexpected={len(unexpected)}",
        )
        for k, ref in ref_sd.items():
            got = tuple(tensors[k].shape)
            exp = tuple(ref.shape)
            _bio._req(got == exp, f"Bundle weight shape mismatch for {k!r} ({preset_name}/{variant_name}): got {got}, expected {exp}")


def _merge_embedded_config_overrides(
    cfg_resolved: dict[str, Any],
    emb_cfg: Mapping[str, Any] | None,
    ckpt_extras: Mapping[str, Any],
    raw_payload: Mapping[str, Any] | None,
    *,
    d_model: int,
) -> dict[str, Any]:
    """Preserve ablation overrides, ``training.lr``, ``use_mup``, ``d_base``, and ``mup_logit_scale``."""
    out = dict(cfg_resolved)
    if isinstance(emb_cfg, Mapping):
        emem = emb_cfg.get("memory")
        if isinstance(emem, Mapping) and isinstance(out.get("memory"), Mapping):
            mem_d = dict(out["memory"])
            dbs = emem.get("delta_beta_scale")
            if isinstance(dbs, (int, float)) and not isinstance(dbs, bool) and math.isfinite(float(dbs)):
                mem_d["delta_beta_scale"] = float(dbs)
            eder = emem.get("der_pp")
            if isinstance(eder, Mapping) and isinstance(mem_d.get("der_pp"), Mapping):
                der_d = dict(mem_d["der_pp"])
                for dk in ("logit_mse_weight", "label_ce_weight"):
                    dv = eder.get(dk)
                    if isinstance(dv, (int, float)) and not isinstance(dv, bool) and math.isfinite(float(dv)):
                        der_d[dk] = float(dv)
                mem_d["der_pp"] = der_d
            out["memory"] = mem_d
        erea = emb_cfg.get("reasoning")
        if isinstance(erea, Mapping) and isinstance(out.get("reasoning"), Mapping):
            rea_d = dict(out["reasoning"])
            ehalt = erea.get("halting")
            if isinstance(ehalt, Mapping) and isinstance(rea_d.get("halting"), Mapping):
                halt_d = dict(rea_d["halting"])
                if isinstance(ehalt.get("mode"), str) and ehalt["mode"] in _cfg.VALID_HALTING_MODES:
                    halt_d["mode"] = str(ehalt["mode"])
                rea_d["halting"] = halt_d
            out["reasoning"] = rea_d
        etr = emb_cfg.get("training")
        if isinstance(etr, Mapping) and isinstance(out.get("training"), Mapping):
            tr_d = dict(out["training"])
            if isinstance(etr.get("rlvr_algorithm"), str) and etr["rlvr_algorithm"] in _cfg.VALID_RLVR_ALGORITHMS:
                tr_d["rlvr_algorithm"] = str(etr["rlvr_algorithm"])
            lr_v = etr.get("lr")
            if isinstance(lr_v, (int, float)) and not isinstance(lr_v, bool) and math.isfinite(float(lr_v)) and float(lr_v) > 0.0:
                tr_d["lr"] = float(lr_v)
            eema = etr.get("ema")
            if isinstance(eema, Mapping) and isinstance(tr_d.get("ema"), Mapping):
                ema_d = dict(tr_d["ema"])
                for ek in ("enabled", "eval_use_ema"):
                    if isinstance(eema.get(ek), bool):
                        ema_d[ek] = bool(eema[ek])
                tr_d["ema"] = ema_d
            out["training"] = tr_d
    meta_src = raw_payload.get("metadata") if (isinstance(raw_payload, Mapping) and isinstance(raw_payload.get("metadata"), Mapping)) else None
    for key in ("use_mup", "d_base", "mup_logit_scale"):
        for src in (ckpt_extras, emb_cfg, raw_payload, meta_src):
            if not isinstance(src, Mapping) or src.get(key) is None:
                continue
            val = src[key]
            if key == "use_mup" and isinstance(val, bool):
                out[key] = bool(val)
                break
            if key == "d_base" and isinstance(val, int) and not isinstance(val, bool) and val >= 1:
                out[key] = int(val)
                break
            if key == "mup_logit_scale" and isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)) and float(val) > 0.0:
                out[key] = float(val)
                break
    if isinstance(out.get("use_mup"), bool) and "mup_logit_scale" not in out:
        from src.core.dynamic_embed import mup_width_mult

        db = int(out["d_base"]) if isinstance(out.get("d_base"), int) and not isinstance(out.get("d_base"), bool) and int(out["d_base"]) >= 1 else 128
        out["mup_logit_scale"] = (1.0 / float(mup_width_mult(d_model, d_base=db))) if out["use_mup"] else 1.0
    out["local_override_used"] = None
    return out


def _stage_and_verify(
    bundle_path: pathlib.Path,
    staging_root: pathlib.Path,
    *,
    max_bundle_bytes: int = DEFAULT_MAX_BUNDLE_BYTES,
    model_cfg: _cfg.ModelConfig | None = None,
    return_weights: bool = False,
    map_location: str | torch.device = "cpu",
    st_avail_fn: Any = None,
) -> tuple[dict[str, Any], dict[str, pathlib.Path], bool, int, str, dict[str, torch.Tensor] | None]:
    """Delegate archive verification to ``_bundle_io`` and enforce tensor finiteness & variant match."""
    avail_fn = (lambda: is_safetensors_available()) if st_avail_fn is None else st_avail_fn
    load_now = bool(return_weights or avail_fn())
    manifest, staged, all_stored, base_dim, base_dtype, weights = _bio._stage_and_verify(
        bundle_path,
        staging_root,
        max_bundle_bytes=max_bundle_bytes,
        model_cfg=model_cfg,
        return_weights=load_now,
        map_location=map_location if return_weights else "cpu",
        st_avail_fn=avail_fn,
    )
    w_stage = staged[str(manifest["weights_file"])]
    check_w = weights
    if check_w is None and w_stage.suffix.lower() == ".pt":
        check_w = _bio.load_bundle_weights(w_stage, map_location="cpu", _st_avail_fn=avail_fn)
    if check_w is not None:
        _validate_bundle_tensors(
            check_w,
            preset_name=str(manifest["preset"]),
            variant_name=str(manifest["variant"]),
            config_resolved=manifest.get("config_resolved") if isinstance(manifest.get("config_resolved"), Mapping) else None,
            model_cfg=model_cfg,
        )
    return manifest, staged, all_stored, base_dim, base_dtype, (weights if return_weights else None)


def read_verified_binpkg_weights(
    bundle_path: str | pathlib.Path,
    *,
    map_location: str | torch.device = "cpu",
    max_bundle_bytes: int = DEFAULT_MAX_BUNDLE_BYTES,
    repo_root: pathlib.Path | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Run full ``.binpkg`` security/manifest/SHA-256/SQLite validation and return ``(weights, manifest)``.

    Stages inside ``paths.cache['tmp']`` so read-only bundle media is supported. Loads
    ``.pt`` strictly via ``weights_only=True`` (or ``safetensors`` via :func:`load_safetensors_dict`).
    """
    resolved = pathlib.Path(bundle_path).expanduser().resolve()
    root = (repo_root or ROOT).resolve()
    model_cfg = _cfg.load_model_config(root)
    tmp_root = _staging_tmp_root(root)
    with tempfile.TemporaryDirectory(prefix="binpkg_read_", dir=tmp_root) as td:
        manifest, _, _, _, _, weights = _stage_and_verify(
            resolved,
            pathlib.Path(td),
            max_bundle_bytes=max_bundle_bytes,
            model_cfg=model_cfg,
            return_weights=True,
            map_location=map_location,
            st_avail_fn=lambda: is_safetensors_available(),
        )
    assert weights is not None
    return weights, manifest


def _validate_vectors_input(
    vec_path: pathlib.Path,
    forbidden_paths: Sequence[pathlib.Path | None],
) -> None:
    if not vec_path.is_file():
        raise FileNotFoundError(f"Vectors index file not found: {vec_path}")
    vec_key = _bio._norm_key(vec_path)
    for fp in forbidden_paths:
        if fp is not None and vec_key == _bio._norm_key(fp):
            raise ValueError(f"--vectors path must not alias a SQLite database: {vec_path}")
    low = vec_path.name.lower()
    _bio._req(not low.endswith(".db") and not _bio._is_sidecar(low), f"--vectors must not point to a SQLite file: {vec_path.name}")
    with vec_path.open("rb") as fh:
        head = fh.read(len(SQLITE_MAGIC))
    _bio._req(head != SQLITE_MAGIC, f"--vectors must not be a SQLite database file: {vec_path.name}")


def _db_with_sidecars(db_path: pathlib.Path) -> tuple[pathlib.Path, ...]:
    return (db_path, *(pathlib.Path(f"{db_path}{s}") for s in SIDECAR_SUFFIXES))


def _clear_template_examples(raw_json: Any) -> str | None:
    """Clear ``example_en``/``example_vi`` inside a JSON object string if non-empty."""
    if not isinstance(raw_json, str) or not raw_json:
        return None
    try:
        parsed = json.loads(raw_json)
    except ValueError:
        return None
    if not isinstance(parsed, dict):
        return None
    changed = False
    for key in ("example_en", "example_vi"):
        if key in parsed and parsed[key] != "":
            parsed[key] = ""
            changed = True
    if not changed:
        return None
    return json.dumps(parsed, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _scrub_base_knowledge_for_export(
    base_stage_path: pathlib.Path,
    *,
    include_user_facts: bool = False,
) -> None:
    """Scrub private/unverified rows & metadata from a staged ``base_knowledge.db`` and ``VACUUM``."""
    _bio._req_bool(include_user_facts, "include_user_facts")
    conn = sqlite3.connect(str(base_stage_path), timeout=5.0)
    try:
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("PRAGMA secure_delete = ON")
        tables = {
            str(r[0])
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
        }
        if "semantic_facts" in tables:
            conn.execute("DELETE FROM semantic_facts WHERE status IN ('CANDIDATE', 'REJECTED')")
            if not include_user_facts:
                conn.execute("DELETE FROM semantic_facts WHERE LOWER(source) IN ('user', 'teach')")
            for fid, raw_meta in conn.execute(
                "SELECT fact_id, metadata_json FROM semantic_facts "
                "WHERE metadata_json IS NOT NULL AND metadata_json != '{}'"
            ).fetchall():
                try:
                    parsed = json.loads(raw_meta)
                except (TypeError, ValueError):
                    continue
                if isinstance(parsed, dict) and "session_id" in parsed:
                    parsed.pop("session_id", None)
                    cleaned = json.dumps(parsed, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                    conn.execute(
                        "UPDATE semantic_facts SET metadata_json = ? WHERE fact_id = ?",
                        (cleaned, int(fid)),
                    )
            for fid, src_id, rel_type, dst_id, fkind, pol, valid_to in conn.execute(
                "SELECT fact_id, src_id, rel_type, dst_id, fact_kind, polarity, valid_to_tick "
                "FROM semantic_facts WHERE conflict_flag = 1"
            ).fetchall():
                has_peer = False
                if valid_to is None and fkind == "DEFINITIONAL":
                    is_excl = str(rel_type) not in MULTI_VALUED_REL_TYPES
                    pol_i = int(pol)
                    peers = conn.execute(
                        "SELECT dst_id, polarity FROM semantic_facts "
                        "WHERE fact_id != ? AND src_id = ? AND rel_type = ? "
                        "AND fact_kind = 'DEFINITIONAL' AND valid_to_tick IS NULL "
                        "AND status IN ('SEED', 'VERIFIED')",
                        (int(fid), str(src_id), str(rel_type)),
                    ).fetchall()
                    has_peer = any(
                        (str(p_dst) == str(dst_id) and int(p_pol) != pol_i)
                        or (is_excl and pol_i == 1 and int(p_pol) == 1 and str(p_dst) != str(dst_id))
                        for p_dst, p_pol in peers
                    )
                if not has_peer:
                    conn.execute(
                        "UPDATE semantic_facts SET conflict_flag = 0, conflict_group = NULL WHERE fact_id = ?",
                        (int(fid),),
                    )
        if "concept_relations" in tables:
            conn.execute("DELETE FROM concept_relations WHERE status IN ('CANDIDATE', 'REJECTED')")
        if "induction_candidates" in tables:
            conn.execute("DELETE FROM induction_candidates WHERE status IN ('CANDIDATE', 'REJECTED')")
            conn.execute(
                "UPDATE induction_candidates SET sample_sentences_json = '[]' "
                "WHERE sample_sentences_json != '[]'"
            )
            for cid, raw_tmpl in conn.execute(
                "SELECT candidate_id, frame_template_json FROM induction_candidates"
            ).fetchall():
                cleaned = _clear_template_examples(raw_tmpl)
                if cleaned is not None:
                    conn.execute(
                        "UPDATE induction_candidates SET frame_template_json = ? WHERE candidate_id = ?",
                        (cleaned, int(cid)),
                    )
        if "constructions" in tables:
            conn.execute("DELETE FROM constructions WHERE status IN ('CANDIDATE', 'REJECTED')")
            for cx_id, raw_tmpl in conn.execute(
                "SELECT construction_id, frame_template_json FROM constructions WHERE status != 'SEED'"
            ).fetchall():
                cleaned = _clear_template_examples(raw_tmpl)
                if cleaned is not None:
                    conn.execute(
                        "UPDATE constructions SET frame_template_json = ? WHERE construction_id = ?",
                        (cleaned, str(cx_id)),
                    )
        conn.commit()
        mode = conn.execute("PRAGMA journal_mode = DELETE").fetchone()
        if str(mode[0] if mode else "").lower() != "delete":
            raise RuntimeError(f"Failed to switch staged {base_stage_path.name} to journal_mode=DELETE")
        conn.execute("VACUUM")
        conn.commit()
    finally:
        conn.close()
    for sfx in SIDECAR_SUFFIXES:
        pathlib.Path(f"{base_stage_path}{sfx}").unlink(missing_ok=True)


def export_bundle(
    *,
    name: str | None = None,
    output: str | pathlib.Path | None = None,
    db_dir: str | pathlib.Path | None = None,
    base_db: str | pathlib.Path | None = None,
    user_db: str | pathlib.Path | None = None,
    store: MemoryStore | None = None,
    checkpoint: str | pathlib.Path | None = None,
    state_dict: Mapping[str, torch.Tensor] | None = None,
    weights_source: str | None = None,
    init_weights: bool = False,
    prefer_ema: bool = True,
    allow_unsafe_pickle: bool = False,
    preset: str | None = None,
    variant: str | None = None,
    profile: str | None = None,
    version: str | None = None,
    weights_format: str = "pt",
    weights_dtype: str = "keep",
    packs: Sequence[str | pathlib.Path] = (),
    vectors: str | pathlib.Path | None = None,
    include_user_memory: bool = False,
    include_user_facts: bool = False,
    repo_root: pathlib.Path | None = None,
) -> ExportResult:
    """Export weights & WAL-clean SQLite snapshot(s) atomically into a ``ZIP_STORED`` ``.binpkg``.

    ``include_user_memory`` and ``include_user_facts`` are **strictly ``False`` by default**
    (enforced ``bool``). Whenever ``include_user_memory`` is ``False``, the staged copy of
    ``base_knowledge.db`` is scrubbed of unverified/rejected rows, ``session_id`` metadata,
    raw induction/non-``SEED`` example text, and (unless ``include_user_facts=True``)
    ``user``/``teach``-sourced semantic facts, then ``VACUUM``ed before integrity check and
    SHA-256 hashing. Live source SQLite files are never mutated in place.
    """
    _bio._req_bool(init_weights, "init_weights")
    _bio._req_bool(prefer_ema, "prefer_ema")
    _bio._req_bool(allow_unsafe_pickle, "allow_unsafe_pickle")
    _bio._req_bool(include_user_memory, "include_user_memory")
    _bio._req_bool(include_user_facts, "include_user_facts")
    _bio._req(
        int(checkpoint is not None) + int(state_dict is not None) + int(init_weights) == 1,
        "Provide exactly one weight source: --checkpoint, state_dict, or --init-weights.",
    )
    _bio._req(
        store is None or all(x is None for x in (db_dir, base_db, user_db)),
        "Pass either store or db_dir/base_db/user_db, not both.",
    )

    resolved_fmt = _bio._resolve_format(weights_format, st_avail_fn=lambda: is_safetensors_available())
    target_dtype = _bio._resolve_dtype(weights_dtype)
    root = (repo_root or ROOT).resolve()
    paths_cfg, model_cfg = _cfg.load_paths_config(root), _cfg.load_model_config(root)

    raw_ver = version.strip() if version is not None else default_package_version(root)
    bundle_ver = _bio._safe_name(raw_ver, "bundle version")

    emb_cfg: dict[str, Any] | None = None
    raw_payload: Mapping[str, Any] | None = None
    ckpt_extras: dict[str, Any] = {}
    detected_src = "model"
    if checkpoint is not None:
        raw_payload = _load_checkpoint_payload(checkpoint, allow_unsafe_pickle=allow_unsafe_pickle)
        ckpt_extras = _bio._extract_checkpoint_extras(raw_payload)
        tensors, detected_src, emb_cfg = extract_weights_from_checkpoint(
            raw_payload,
            prefer_ema=prefer_ema,
            weights_dtype=weights_dtype,
            allow_unsafe_pickle=allow_unsafe_pickle,
        )
    emb_p = emb_cfg.get("preset_name") if emb_cfg else None
    emb_v = emb_cfg.get("variant_name") if emb_cfg else None
    eff_cfg = _cfg.resolve_effective_config(
        model_cfg,
        cuda_available=False,
        profile_override=profile,
        preset_override=preset or (emb_p if isinstance(emb_p, str) and emb_p in model_cfg.presets else None),
        variant_override=variant or (emb_v if isinstance(emb_v, str) and emb_v in model_cfg.variants else None),
    )
    if eff_cfg.hardware.num_workers != 0:
        eff_cfg = dataclasses.replace(eff_cfg, hardware=dataclasses.replace(eff_cfg.hardware, num_workers=0))
    if checkpoint is None:
        if state_dict is not None:
            raw_sd = state_dict
        else:
            from src.core import build_variant_model

            raw_sd = build_variant_model(eff_cfg).state_dict()
        tensors = propagate_tied_ema(raw_sd, None, clone_tensors=True, target_device="cpu", target_dtype=target_dtype)

    cfg_resolved_dict = _merge_embedded_config_overrides(
        eff_cfg.to_dict(), emb_cfg, ckpt_extras, raw_payload, d_model=int(eff_cfg.preset.d_model)
    )
    _validate_bundle_tensors(
        tensors,
        preset_name=eff_cfg.preset_name,
        variant_name=eff_cfg.variant_name,
        config_resolved=cfg_resolved_dict,
        model_cfg=model_cfg,
    )

    final_src = detected_src if weights_source is None else weights_source
    _bio._req(final_src in {"ema", "model"}, f"weights_source must be 'ema' or 'model', got {final_src!r}")

    clean_name = _bio._safe_name(name.strip(), "bundle name") if name is not None else None
    if output is not None:
        output_path = pathlib.Path(output).expanduser().resolve()
    else:
        exports_dir = pathlib.Path(paths_cfg.storage["exports_dir"]).resolve()
        raw_fname = (
            (clean_name if clean_name.endswith(".binpkg") else f"{clean_name}.binpkg")
            if clean_name is not None
            else f"{eff_cfg.model_name}-{eff_cfg.preset_name}-{eff_cfg.variant_name}-v{bundle_ver}.binpkg"
        )
        fname = _bio._safe_name(raw_fname, "output filename")
        output_path = (exports_dir / fname).resolve()
        try:
            output_path.relative_to(exports_dir)
        except ValueError as exc:
            raise ValueError(f"Default output path escapes exports_dir: {output_path}") from exc
    model_name = (clean_name.removesuffix(".binpkg") or clean_name) if clean_name is not None else eff_cfg.model_name

    resolved_base = (
        store.base_db_path
        if store is not None
        else pathlib.Path(base_db or (pathlib.Path(db_dir) / BASE_DB_FILENAME if db_dir else paths_cfg.storage["base_knowledge_db"])).expanduser().resolve()
    )
    if store is None and not resolved_base.is_file():
        raise FileNotFoundError(f"base_knowledge.db not found: {resolved_base}")

    inferred_user_db = (
        store.user_db_path
        if store is not None
        else pathlib.Path(
            user_db or (pathlib.Path(db_dir) / USER_DB_FILENAME if db_dir else (resolved_base.parent / USER_DB_FILENAME if base_db else paths_cfg.storage["user_memory_db"]))
        ).expanduser().resolve()
    )
    resolved_user: pathlib.Path | None = inferred_user_db if include_user_memory else None
    if include_user_memory and store is None and resolved_user is not None and not resolved_user.is_file():
        raise FileNotFoundError(f"user_memory.db requested via --include-user-memory not found: {resolved_user}")

    pack_inputs: list[tuple[str, pathlib.Path]] = []
    seen_packs: set[str] = set()
    for raw_p in packs:
        p = pathlib.Path(raw_p).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Knowledge pack not found: {p}")
        fn = _bio._safe_name(p.name, "pack filename")
        _bio._req(fn.lower().endswith(".db") and not _bio._is_sidecar(fn), f"Knowledge pack must be a .db file: {p}")
        _bio._req(fn.lower() not in seen_packs, f"Duplicate knowledge pack filename: {fn!r}")
        seen_packs.add(fn.lower())
        pack_inputs.append((f"{PACKS_DIRNAME}/{fn}", p))
    pack_inputs.sort()

    resolved_vec: pathlib.Path | None = pathlib.Path(vectors).expanduser().resolve() if vectors is not None else None
    if resolved_vec is not None:
        _validate_vectors_input(
            resolved_vec,
            [resolved_base, inferred_user_db, *(p for _, p in pack_inputs)],
        )

    w_file = "weights.pt" if resolved_fmt == "pt" else "weights.safetensors"
    tmp_root = _staging_tmp_root(root, paths_cfg)
    tmp_zip = _unique_tmp_path(output_path)
    try:
        with tempfile.TemporaryDirectory(prefix="binpkg_exp_", dir=tmp_root) as td:
            staging = pathlib.Path(td)
            w_stage = staging / w_file
            if resolved_fmt == "safetensors":
                from safetensors.torch import save_file

                save_file(tensors, str(w_stage))
            else:
                with w_stage.open("wb") as fh:
                    _bio._torch().save(tensors, fh)
                    fh.flush()
                    os.fsync(fh.fileno())
            staged: list[tuple[str, pathlib.Path]] = [(w_file, w_stage)]

            exp_dim = int(eff_cfg.preset.concept_vec_dim)
            exp_dtype = str(eff_cfg.memory.retrieval.embed_storage_dtype)
            base_stage = staging / BASE_DB_FILENAME
            user_stage = staging / USER_DB_FILENAME

            if store is not None:
                store.safe_snapshot(base_stage, which="base", vacuum=include_user_memory)
                if not include_user_memory:
                    _scrub_base_knowledge_for_export(base_stage, include_user_facts=include_user_facts)
                _, base_dim, base_dtype, _ = _bio._inspect_sqlite_db(
                    base_stage, expected_role="base_knowledge", expected_dim=exp_dim,
                    expected_dtype=exp_dtype, require_embed_spec=True, require_delete_journal=True,
                )
            else:
                base_dim, base_dtype = _bio._snapshot_sqlite_db(
                    resolved_base, base_stage, expected_role="base_knowledge",
                    expected_dim=exp_dim, expected_dtype=exp_dtype, require_embed_spec=True,
                )
                if not include_user_memory:
                    _scrub_base_knowledge_for_export(base_stage, include_user_facts=include_user_facts)
                    _, base_dim, base_dtype, _ = _bio._inspect_sqlite_db(
                        base_stage, expected_role="base_knowledge", expected_dim=exp_dim,
                        expected_dtype=exp_dtype, require_embed_spec=True, require_delete_journal=True,
                    )
            staged.append((BASE_DB_FILENAME, base_stage))

            if include_user_memory:
                if store is not None:
                    store.safe_snapshot(user_stage, which="user", vacuum=True)
                    _bio._inspect_sqlite_db(
                        user_stage, expected_role="user_memory", expected_dim=base_dim,
                        expected_dtype=base_dtype, require_embed_spec=True, require_delete_journal=True,
                    )
                else:
                    assert resolved_user is not None
                    _bio._snapshot_sqlite_db(
                        resolved_user, user_stage, expected_role="user_memory",
                        expected_dim=base_dim, expected_dtype=base_dtype, require_embed_spec=True,
                    )
                staged.append((USER_DB_FILENAME, user_stage))

            if resolved_vec is not None:
                vec_stage = staging / VECTORS_FILENAME
                _bio._copy_file_fsync(resolved_vec, vec_stage)
                staged.append((VECTORS_FILENAME, vec_stage))

            for arc, psrc in pack_inputs:
                pstage = staging / PACKS_DIRNAME / pathlib.PurePosixPath(arc).name
                _bio._snapshot_sqlite_db(
                    psrc, pstage, expected_role="base_knowledge",
                    expected_dim=base_dim, expected_dtype=base_dtype, require_embed_spec=True,
                )
                staged.append((arc, pstage))

            sha_map: dict[str, str] = {}
            sizes: dict[str, int] = {}
            for arc, sf in staged:
                sha_map[arc], sizes[arc] = _bio._sha256_file(sf)

            now = dt.datetime.now(dt.UTC)
            manifest: dict[str, Any] = {
                "bundle_format_version": BUNDLE_FORMAT_VERSION,
                "model_name": model_name,
                "version": bundle_ver,
                "schema_version": SCHEMA_VERSION,
                "git_rev": get_git_revision(root),
                "created_at_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "preset": eff_cfg.preset_name,
                "variant": eff_cfg.variant_name,
                "weights_file": w_file,
                "weights_format": resolved_fmt,
                "weights_source": final_src,
                "weights_dtype": str(weights_dtype).strip().lower(),
                "config_resolved": cfg_resolved_dict,
                "include_user_memory": include_user_memory,
                "packs": [a for a, _ in pack_inputs],
                "sha256": sha_map,
                "sizes": sizes,
                **ckpt_extras,
            }
            m_bytes = (json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")

            output_path.parent.mkdir(parents=True, exist_ok=True)
            with tmp_zip.open("wb") as raw_fh:
                with zipfile.ZipFile(raw_fh, mode="w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
                    mi = zipfile.ZipInfo(MANIFEST_FILENAME, date_time=now.timetuple()[:6])
                    mi.compress_type, mi.external_attr = zipfile.ZIP_STORED, _bio._REG_ATTR
                    zf.writestr(mi, m_bytes, compress_type=zipfile.ZIP_STORED)
                    for arc, sf in staged:
                        zi = zipfile.ZipInfo.from_file(sf, arcname=arc)
                        zi.compress_type, zi.external_attr = zipfile.ZIP_STORED, _bio._REG_ATTR
                        with sf.open("rb") as rf, zf.open(zi, "w") as wf:
                            shutil.copyfileobj(rf, wf, length=CHUNK_BYTES)
                raw_fh.flush()
                os.fsync(raw_fh.fileno())
            os.replace(tmp_zip, output_path)
            members = (MANIFEST_FILENAME, *(a for a, _ in staged))
    except BaseException:
        _bio._cleanup(tmp_zip)
        raise

    return ExportResult(output_path, manifest, members, output_path.stat().st_size)


def inspect_bundle(
    bundle_path: str | pathlib.Path,
    *,
    verify: bool = True,
    max_bundle_bytes: int = DEFAULT_MAX_BUNDLE_BYTES,
    repo_root: pathlib.Path | None = None,
) -> InspectResult:
    """Inspect a ``.binpkg`` archive (stages in system temp dir so read-only media works)."""
    _bio._req_bool(verify, "verify")
    resolved = pathlib.Path(bundle_path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Bundle file not found: {resolved}")
    archive_size = resolved.stat().st_size
    root = (repo_root or ROOT).resolve()
    tmp_root = _staging_tmp_root(root)
    if verify:
        model_cfg = _cfg.load_model_config(root)
        with tempfile.TemporaryDirectory(prefix="binpkg_chk_", dir=tmp_root) as td:
            manifest, staged, all_stored, _, _, _ = _stage_and_verify(
                resolved,
                pathlib.Path(td),
                max_bundle_bytes=max_bundle_bytes,
                model_cfg=model_cfg,
                st_avail_fn=lambda: is_safetensors_available(),
            )
            return InspectResult(resolved, manifest, (MANIFEST_FILENAME, *sorted(staged)), all_stored, archive_size, True)

    _bio._req(archive_size <= max_bundle_bytes, f"Bundle size ({archive_size} B) exceeds max_bundle_bytes ({max_bundle_bytes} B)")
    probe_root = tmp_root / f".binpkg_probe_{uuid.uuid4().hex[:8]}"
    try:
        with zipfile.ZipFile(resolved, mode="r") as zf:
            entries, manifest, all_stored = _bio._read_zip_metadata(
                resolved, zf, probe_root, archive_size=archive_size, max_bundle_bytes=max_bundle_bytes
            )
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Invalid ZIP/.binpkg archive {resolved}: {exc}") from exc
    return InspectResult(resolved, manifest, tuple(entries), all_stored, archive_size, False)


def import_bundle(
    bundle_path: str | pathlib.Path,
    target_dir: str | pathlib.Path,
    *,
    keep_user_memory: bool = False,
    overwrite_user_memory: bool = False,
    verify_only: bool = False,
    max_bundle_bytes: int = DEFAULT_MAX_BUNDLE_BYTES,
    repo_root: pathlib.Path | None = None,
) -> ImportResult:
    """Verify and transactionally unpack a ``.binpkg`` into ``target_dir`` with full rollback.

    Never mutates or creates ``target_dir`` (or its parents) before verification completes.
    Refuses to silently overwrite an existing ``user_memory.db`` unless ``keep_user_memory=True``
    or explicit ``overwrite_user_memory=True`` is passed.
    """
    _bio._req_bool(keep_user_memory, "keep_user_memory")
    _bio._req_bool(overwrite_user_memory, "overwrite_user_memory")
    _bio._req_bool(verify_only, "verify_only")
    _bio._req(
        not (keep_user_memory and overwrite_user_memory),
        "Cannot set both keep_user_memory=True and overwrite_user_memory=True.",
    )

    r_bundle = pathlib.Path(bundle_path).expanduser().resolve()
    r_target = pathlib.Path(target_dir).expanduser().resolve()
    root = (repo_root or ROOT).resolve()
    paths_cfg, model_cfg = _cfg.load_paths_config(root), _cfg.load_model_config(root)

    tmp_root = _staging_tmp_root(root, paths_cfg)
    with tempfile.TemporaryDirectory(prefix="binpkg_imp_", dir=tmp_root) as td:
        staging = pathlib.Path(td)
        manifest, staged, _, base_dim, base_dtype, _ = _stage_and_verify(
            r_bundle,
            staging,
            max_bundle_bytes=max_bundle_bytes,
            model_cfg=model_cfg,
            st_avail_fn=lambda: is_safetensors_available(),
        )
        w_file = str(manifest["weights_file"])
        t_weights = r_target / w_file
        t_base = r_target / BASE_DB_FILENAME
        t_user = r_target / USER_DB_FILENAME
        t_packs = tuple(r_target / PACKS_DIRNAME / pathlib.PurePosixPath(pm).name for pm in manifest["packs"])
        t_vec = r_target / VECTORS_FILENAME if VECTORS_FILENAME in staged else None
        if verify_only:
            return ImportResult(r_bundle, r_target, manifest, t_weights, t_base, t_user, t_packs, t_vec, "verified_only", len(staged))

        packs_dir = r_target / PACKS_DIRNAME
        _bio._req(not packs_dir.is_symlink(), f"Refusing to follow symlink at target packs directory: {packs_dir}")
        _bio._req(not (packs_dir.exists() and not packs_dir.is_dir()), f"Target packs path exists and is not a directory: {packs_dir}")
        _bio._req(not t_user.is_symlink(), f"Refusing to follow symlink at target user_memory.db: {t_user}")

        user_exists = t_user.exists()
        _bio._req(not (user_exists and not t_user.is_file()), f"Target user_memory.db exists and is not a file: {t_user}")

        fresh_user: pathlib.Path | None = None
        if user_exists:
            if not keep_user_memory and not overwrite_user_memory:
                raise ValueError(
                    f"Target directory already contains {USER_DB_FILENAME}; pass --keep-user-memory "
                    f"to preserve it or --overwrite-user-memory to replace it."
                )
            if keep_user_memory:
                _bio._inspect_sqlite_db(
                    t_user,
                    expected_role="user_memory",
                    expected_dim=base_dim,
                    expected_dtype=base_dtype,
                    require_embed_spec=True,
                    require_delete_journal=False,
                    check_integrity=True,
                )
                action = "kept_existing"
            elif manifest["include_user_memory"]:
                action = "restored_from_bundle"
            else:
                fresh_user = _bio._init_empty_user_db(
                    staging / "_fresh_user.db",
                    preset=str(manifest["preset"]),
                    dim=base_dim,
                    dtype=base_dtype,
                    model_cfg=model_cfg,
                    paths_cfg=paths_cfg,
                    scratch=staging / "_init_u",
                )
                action = "initialized_empty"
        elif (not keep_user_memory) and manifest["include_user_memory"]:
            action = "restored_from_bundle"
        else:
            fresh_user = _bio._init_empty_user_db(
                staging / "_fresh_user.db",
                preset=str(manifest["preset"]),
                dim=base_dim,
                dtype=base_dtype,
                model_cfg=model_cfg,
                paths_cfg=paths_cfg,
                scratch=staging / "_init_u",
            )
            action = "initialized_empty"

        manifest_stage = staging / MANIFEST_FILENAME
        _bio._write_bytes_fsync(
            manifest_stage,
            (json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"),
        )

        install_map: list[tuple[pathlib.Path, pathlib.Path]] = [
            (staged[w_file], t_weights),
            (staged[BASE_DB_FILENAME], t_base),
            (manifest_stage, r_target / MANIFEST_FILENAME),
        ]
        alt_weights = r_target / ("weights.safetensors" if w_file == "weights.pt" else "weights.pt")
        remove_paths: list[pathlib.Path] = [alt_weights, *_db_with_sidecars(t_base)]

        if t_vec is not None:
            install_map.append((staged[VECTORS_FILENAME], t_vec))
        else:
            remove_paths.append(r_target / VECTORS_FILENAME)

        new_pack_names_low = {dst.name.lower() for dst in t_packs}
        for pm, dst in zip(manifest["packs"], t_packs, strict=True):
            install_map.append((staged[pm], dst))
            remove_paths.extend(_db_with_sidecars(dst))
        if packs_dir.is_dir():
            for existing in sorted(packs_dir.iterdir()):
                if existing.name.lower().endswith(".db") and existing.name.lower() not in new_pack_names_low:
                    remove_paths.extend(_db_with_sidecars(existing))

        if action == "restored_from_bundle":
            install_map.append((staged[USER_DB_FILENAME], t_user))
            remove_paths.extend(_db_with_sidecars(t_user))
        elif action == "initialized_empty":
            assert fresh_user is not None
            install_map.append((fresh_user, t_user))
            remove_paths.extend(_db_with_sidecars(t_user))

        created_target = not r_target.exists()
        r_target.mkdir(parents=True, exist_ok=True)
        commit_dir = pathlib.Path(tempfile.mkdtemp(prefix=f".binpkg_commit.{os.getpid()}.", dir=r_target))
        try:
            _bio._commit_staged_files(
                commit_dir=commit_dir,
                install_map=install_map,
                remove_paths=remove_paths,
                created_target_dir=created_target,
                target_dir=r_target,
            )
            if not manifest["packs"] and packs_dir.is_dir():
                with contextlib.suppress(OSError):
                    packs_dir.rmdir()
        except BaseException:
            _bio._cleanup(commit_dir)
            if created_target:
                with contextlib.suppress(OSError):
                    r_target.rmdir()
            raise
        finally:
            _bio._cleanup(commit_dir)

    return ImportResult(r_bundle, r_target, manifest, t_weights, t_base, t_user, t_packs, t_vec, action, len(staged))


def _fmt_bytes(n: int) -> str:
    val = float(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if val < 1024.0 or unit == "GiB":
            return f"{int(val)} B" if unit == "B" else f"{val:.2f} {unit}"
        val /= 1024.0
    return f"{n} B"


def _render(console: Console, title: str, manifest: Mapping[str, Any], rows: list[tuple[str, str]]) -> None:
    t = Table(show_header=False, box=None, pad_edge=False)
    t.add_column("Field", style="bold cyan", no_wrap=True)
    t.add_column("Value")
    for k, v in rows:
        t.add_row(_esc(k), _esc(v))
    mt = Table(title="Archive Members (SHA-256)")
    mt.add_column("Member", style="bold")
    mt.add_column("Size", justify="right")
    mt.add_column("SHA-256")
    for m, d in manifest["sha256"].items():
        mt.add_row(_esc(str(m)), _esc(_fmt_bytes(int(manifest["sizes"][m]))), _esc(f"{d[:16]}..."))
    console.print(Panel(t, title=_esc(title), border_style="green"), mt)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="export_bundle.py",
        description="Export, inspect, verify, and import portable ZIP_STORED .binpkg bundles (user_memory.db excluded by default).",
    )
    for flag, h in (
        ("--name", "Bundle/model name (default output: exports/<name>.binpkg)."),
        ("--db-dir", "Directory holding base_knowledge.db (and user_memory.db)."),
        ("--base-db", "Explicit path to base_knowledge.db."),
        ("--user-db", "Explicit path to user_memory.db (with --include-user-memory)."),
        ("--checkpoint", "Path to .pt/.safetensors checkpoint (unless --init-weights)."),
        ("--preset", "Model preset override (e.g. bin-nano, bin-base)."),
        ("--variant", "Model variant override (B0, B1, B2, M1)."),
        ("--profile", "Hardware profile override."),
        ("--version", "Bundle version string (default: pyproject.toml)."),
        ("--vectors", "Optional vectors.usearch ANN index path."),
        ("--target-dir", "Destination directory for --import."),
    ):
        p.add_argument(flag, help=h)
    for flag, h in (
        ("--verify-only", "Verify security, schema_version, weights & SHA-256 only."),
        ("--init-weights", "Export freshly initialized BinCoreModel weights."),
        ("--no-prefer-ema", "Export raw model weights instead of EMA."),
        ("--allow-unsafe-pickle", "Allow weights_only=False for trusted legacy .pt checkpoints on export."),
        ("--include-user-memory", "Include private user_memory.db (STRICTLY OFF by default)."),
        ("--include-user-facts", "Retain verified user/teach semantic facts in base_knowledge.db (OFF by default)."),
        ("--keep-user-memory", "Keep existing target user_memory.db untouched (verified compatible)."),
        ("--overwrite-user-memory", "Explicitly allow replacing an existing target user_memory.db."),
    ):
        p.add_argument(flag, action="store_true", help=h)
    p.add_argument("--import", dest="import_path", help="Path to .binpkg bundle to import.")
    p.add_argument("--inspect", dest="inspect_path", help="Path to .binpkg bundle to inspect.")
    p.add_argument("--output", "-o", help="Explicit output .binpkg path.")
    p.add_argument("--format", dest="weights_format", choices=("pt", "safetensors", "auto"), default="pt", help="Weights format (default: pt).")
    p.add_argument("--weights-dtype", choices=("keep", "bfloat16", "float16", "float32"), default="keep", help="Optional float dtype cast.")
    p.add_argument("--pack", action="append", default=[], help="Optional .db knowledge pack (repeatable).")
    return p


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``.binpkg`` export, inspect, verify, and import."""
    args = _build_parser().parse_args(argv)
    con, err = Console(), Console(stderr=True)
    if args.import_path and args.inspect_path:
        err.print("[bold red]Error:[/bold red] Pass either --import or --inspect, not both.")
        return 2
    if args.keep_user_memory and args.overwrite_user_memory:
        err.print("[bold red]Error:[/bold red] Pass either --keep-user-memory or --overwrite-user-memory, not both.")
        return 2
    try:
        if args.inspect_path:
            r = inspect_bundle(args.inspect_path, verify=True)
            m = r.manifest
            _render(con, "Bundle Inspect (VERIFIED)", m, [
                ("Bundle", f"{r.bundle_path} ({_fmt_bytes(r.total_bytes)})"),
                ("Model", f"{m['model_name']} v{m['version']} ({m['preset']}/{m['variant']})"),
                ("Schema / Weights", f"v{m['schema_version']} | {m['weights_file']} ({m['weights_source']})"),
                ("User Memory", "included" if m["include_user_memory"] else "excluded"),
                ("Packs / Zip", f"{len(m['packs'])} | {'ZIP_STORED' if r.all_stored else 'mixed'}"),
                ("Git Rev", str(m["git_rev"])),
            ])
        elif args.import_path:
            if not args.target_dir and not args.verify_only:
                err.print("[bold red]Error:[/bold red] --import requires --target-dir <dir> (or --verify-only).")
                return 2
            ri = import_bundle(
                args.import_path,
                args.target_dir or ".",
                keep_user_memory=bool(args.keep_user_memory),
                overwrite_user_memory=bool(args.overwrite_user_memory),
                verify_only=bool(args.verify_only),
            )
            m = ri.manifest
            _render(con, "Bundle Verify OK" if args.verify_only else "Bundle Import OK", m, [
                ("Bundle", str(ri.bundle_path)),
                ("Target", "<verify-only>" if args.verify_only else str(ri.target_dir)),
                ("Model", f"{m['model_name']} v{m['version']} ({m['preset']}/{m['variant']})"),
                ("Weights", f"{m['weights_file']} ({m['weights_source']})"),
                ("User Memory", ri.user_memory_action),
                ("Verified", f"{ri.verified_files} files ({len(ri.pack_paths)} packs)"),
            ])
        else:
            re_ = export_bundle(
                name=args.name,
                output=args.output,
                db_dir=args.db_dir,
                base_db=args.base_db,
                user_db=args.user_db,
                checkpoint=args.checkpoint,
                init_weights=bool(args.init_weights),
                prefer_ema=not bool(args.no_prefer_ema),
                allow_unsafe_pickle=bool(args.allow_unsafe_pickle),
                preset=args.preset,
                variant=args.variant,
                profile=args.profile,
                version=args.version,
                weights_format=args.weights_format,
                weights_dtype=args.weights_dtype,
                packs=args.pack,
                vectors=args.vectors,
                include_user_memory=bool(args.include_user_memory),
                include_user_facts=bool(args.include_user_facts),
            )
            m = re_.manifest
            _render(con, "Bundle Export OK", m, [
                ("Output", f"{re_.output_path} ({_fmt_bytes(re_.total_bytes)})"),
                ("Model", f"{m['model_name']} v{m['version']} ({m['preset']}/{m['variant']})"),
                ("Weights", f"{m['weights_file']} ({m['weights_source']}, dtype={m['weights_dtype']})"),
                ("User Memory", "INCLUDED (opt-in)" if m["include_user_memory"] else "excluded (default)"),
                ("Packs / Zip", f"{len(m['packs'])} | ZIP_STORED"),
                ("Git Rev", str(m["git_rev"])),
            ])
        return 0
    except Exception as exc:
        err.print(f"[bold red]Error:[/bold red] {_esc(str(exc))}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
