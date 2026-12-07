"""Unified bilingual Nấc-1 ``SurfaceRealizer`` dispatching to EN & VI realizers.

Lives above :mod:`src.representation.en_surface` and :mod:`src.representation.vi_surface`
so the representation import graph is strictly acyclic with zero runtime circular imports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from src.representation.en_surface import EnglishRealizer
from src.representation.frames import SemanticFrame
from src.representation.graph import BinGraph, Lang
from src.representation.surface_common import (
    cached_get_construction,
    score_construction,
    select_construction_parsed,
    split_trailing_punct,
)
from src.representation.vi_surface import VietnameseRealizer

if TYPE_CHECKING:
    from src.memory.store import MemoryStore


class SurfaceRealizer:
    """Unified bilingual Nấc-1 realizer dispatching to ``EnglishRealizer`` / ``VietnameseRealizer``."""

    def __init__(self, store: MemoryStore) -> None:
        self.store = store
        self.en = EnglishRealizer(store)
        self.vi = VietnameseRealizer(store)

    def select_construction(self, frame: SemanticFrame, lang: Lang) -> dict[str, Any]:
        """Select the highest-scoring compatible SQLite construction for ``(frame, lang)``."""
        return dict(select_construction_parsed(self.store, frame, lang).row)

    def _realize_clause(self, frame: SemanticFrame, lang: Lang) -> str:
        """Realize an embedded sub-clause without outer punctuation, wrappers, or forced cap."""
        try:
            cx: Mapping[str, Any] = select_construction_parsed(self.store, frame, lang).row
        except LookupError:
            cx = {"pattern": [], "frame_template": {"punctuation": ""}}
        if lang == Lang.EN:
            text = self.en.realize(
                frame, cx, attach_wrappers=False, sub_realizer=self, capitalize=False
            )
        else:
            text = self.vi.realize(
                frame, cx, attach_wrappers=False, sub_realizer=self, capitalize=False
            )
        body, _ = split_trailing_punct(text)
        return body

    def realize(
        self,
        frame_or_graph: SemanticFrame | BinGraph,
        *,
        lang: Lang | None = None,
        construction_id: str | None = None,
        construction: Mapping[str, Any] | None = None,
        wrapper_ids: Sequence[str] | None = None,
        attach_wrappers: bool = True,
    ) -> str:
        """Realize a ``SemanticFrame`` or ``BinGraph`` into English or Vietnamese text."""
        frame = (
            SemanticFrame.from_bin_graph(frame_or_graph)
            if isinstance(frame_or_graph, BinGraph)
            else frame_or_graph
        )

        # Use explicit ``is not None`` so falsy ``Lang.UNKNOWN`` (== 0) is NOT silently ignored
        if lang is not None:
            target_lang: Lang | str = lang
        elif frame.target_lang is not None:
            target_lang = frame.target_lang
        elif frame.source_lang is not None:
            target_lang = frame.source_lang
        else:
            target_lang = Lang.EN
        if isinstance(target_lang, str):
            target_lang = Lang[target_lang.upper()]

        cx_map: Mapping[str, Any] | None = construction
        if cx_map is None and construction_id is not None:
            fetched = cached_get_construction(self.store, construction_id)
            if fetched is None:
                raise KeyError(f"Unknown construction_id: {construction_id!r}")
            cx_map = fetched
            if lang is None and fetched.get("lang"):
                target_lang = Lang[str(fetched["lang"]).upper()]

        if cx_map is not None and lang is None and cx_map.get("lang"):
            target_lang = Lang[str(cx_map["lang"]).upper()]

        if target_lang == Lang.EN:
            return self.en.realize(
                frame,
                cx_map,
                wrapper_ids=wrapper_ids,
                attach_wrappers=attach_wrappers,
                sub_realizer=self,
            )
        if target_lang == Lang.VI:
            return self.vi.realize(
                frame,
                cx_map,
                wrapper_ids=wrapper_ids,
                attach_wrappers=attach_wrappers,
                sub_realizer=self,
            )
        raise ValueError(f"Unsupported realization target language: {target_lang!r}")


__all__ = [
    "SurfaceRealizer",
    "score_construction",
]
