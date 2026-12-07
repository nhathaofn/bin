"""Shared pytest fixtures and path constants for the bin test suite."""

from __future__ import annotations

import pathlib

import pytest

from src.config import ModelConfig, load_model_config
from src.memory import MemoryStore

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SEED_DIR = REPO_ROOT / "data" / "seed"


def make_base_model_config() -> ModelConfig:
    """Load canonical repository ``configs/model.yaml`` without local overrides."""
    return load_model_config(REPO_ROOT, use_local_override=False)


def make_seeded_store(
    base_dir: pathlib.Path,
    name: str = "store",
    *,
    model_config: ModelConfig | None = None,
) -> MemoryStore:
    """Create an isolated dual-SQLite WAL ``MemoryStore`` under *base_dir* seeded from ``data/seed``."""
    sub = base_dir / name
    sub.mkdir(parents=True, exist_ok=True)
    store = MemoryStore(
        base_db_path=sub / "base_knowledge.db",
        user_db_path=sub / "user_memory.db",
        model_config=model_config or make_base_model_config(),
    )
    store.load_seed_dir(SEED_DIR)
    return store


@pytest.fixture(scope="session")
def repo_root() -> pathlib.Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def seed_dir() -> pathlib.Path:
    return SEED_DIR


@pytest.fixture(scope="session")
def base_model_config() -> ModelConfig:
    return make_base_model_config()
