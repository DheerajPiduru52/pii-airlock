"""Span-level scoring shared by the dev-split check and the evaluation harness."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .types import EntityType, Span


@dataclass(frozen=True)
class PRF:
    tp: int
    fp: int
    fn: int

    @property
    def precision(self) -> float | None:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else None

    @property
    def recall(self) -> float | None:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else None

    @property
    def f1(self) -> float | None:
        p, r = self.precision, self.recall
        if p is None or r is None or (p + r) == 0:
            return None
        return 2 * p * r / (p + r)


def is_covered(gold: Span, predicted: Iterable[Span]) -> bool:
    """True if the whole gold value lies inside predicted spans, whatever their type.

    This is the leak question: a covered value gets masked even if it was mislabeled.
    """
    position = gold.start
    for p in sorted(predicted, key=lambda s: s.start):
        if p.start > position:
            break
        position = max(position, p.end)
        if position >= gold.end:
            return True
    return position >= gold.end


def score_spans(
    pairs: Iterable[tuple[list[Span], list[Span]]],
    types: Iterable[EntityType] | None = None,
) -> dict[EntityType, PRF]:
    """Strict span scoring per entity type over (gold, predicted) pairs.

    A prediction is a true positive only if start, end and type all match a gold span.
    """
    wanted = set(types) if types is not None else set(EntityType)
    tp: Counter[EntityType] = Counter()
    fp: Counter[EntityType] = Counter()
    fn: Counter[EntityType] = Counter()
    for gold, predicted in pairs:
        gold_keys = {(s.start, s.end, s.type) for s in gold if s.type in wanted}
        pred_keys = {(s.start, s.end, s.type) for s in predicted if s.type in wanted}
        for key in pred_keys & gold_keys:
            tp[key[2]] += 1
        for key in pred_keys - gold_keys:
            fp[key[2]] += 1
        for key in gold_keys - pred_keys:
            fn[key[2]] += 1
    return {t: PRF(tp[t], fp[t], fn[t]) for t in sorted(wanted)}
