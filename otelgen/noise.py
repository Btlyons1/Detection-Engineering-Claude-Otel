"""Operational noise applied once to the IR, so every profile sees the same losses.

Sessions cut off when a laptop sleeps mid-turn, so their trailing events are never
emitted. The cutoff rate is modeled, not measured.
"""

import random
from typing import Dict, List

from .behavior import SessionRecord
from .population import Install


def apply_noise(records: List[SessionRecord], installs: Dict[str, Install], rng: random.Random,
                cutoff_rate: float = 0.01) -> None:
    for rec in records:
        em = rec.emitter
        # The cut point is drawn over events other than api_response_body, so adding that
        # event to the generator left every other session and cut where it was.
        # Drawn in the order events were created, which later moves (api_request logged after the
        # tools it streamed) don't change.
        base = sorted((e for e in em.events if e.name != "api_response_body"), key=lambda e: e.created)
        if not rec.is_attack and len(base) > 10 and rng.random() < cutoff_rate:
            keep = rng.randint(len(base) // 2, len(base) - 1)
            cut = base[keep]
            cut_time = cut.t
            em.events = [e for e in em.events if e.created < cut.created]
            em.spans = [s for s in em.spans if s.end <= cut_time]
            rec.tags.append("sleep_cutoff")
