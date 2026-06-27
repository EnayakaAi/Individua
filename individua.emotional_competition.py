"""
individua.emotional_competition — Lateral Inhibition / Belief Competition Pool

When multiple emotional responses are possible at once, the nervous system runs
lateral inhibition: the strongest signal suppresses competing signals, producing
a cleaner, more decisive response. Suppressed signals don't disappear — they
persist at subthreshold level and resurface when the dominant signal weakens.
That residual is what gives an affective response *texture* (e.g. a warm moment
arriving while a "this will be difficult" prior is strong still lands as warm,
but the cold prior bleeds through and the warmth doesn't fully register).

This module maintains a two-tier pool of competing signals:

    TIER 1 — BELIEF PRIORS (registered at conversation start, slow asymmetric decay):
        prior_warm, prior_neutral, prior_cold — the agent's expectation of what
        this conversation will be. The dominant prior becomes the expected state
        for prediction-error computation. Cold priors decay faster than warm ones
        by design: threat expectations should yield to new positive evidence more
        readily than warmth yields to negative evidence.

    TIER 2 — EVENT EVIDENCE (registered per-exchange, faster decay):
        repair / warmth / teaching → reinforce prior_warm
        conflict / lie_detected / ignored → reinforce prior_cold
        Evidence reinforces the corresponding prior (a Bayesian belief update)
        rather than competing as an independent hypothesis.

Per exchange: register evidence → lateral inhibition picks a dominant prior →
resolve() returns an effective target valence (dominant carries most of the
weight; suppressed signals bleed through at SUBTHRESHOLD_BLEED) → advance_exchange()
decays everything.

Architecture notes:
    - Entirely in-memory, session-scoped. No DB, no LLM calls.
    - Reset at conversation start.
    - Interoception and rumination act as MODULATORS on signal strength, not as
      competitors in the pool.

CALIBRATION: all constants below are first-pass estimates.

Extracted and de-personalized from the Ayane substrate. Apache-2.0.
"""

import time

DEBUG = False

# ── Constants ────────────────────────────────────────────────────────────────

# Lateral inhibition: how much the winner suppresses competitors.
# suppressed_strength *= (1 - INHIBITION_FACTOR × dominance_ratio)
INHIBITION_FACTOR = 0.55

# Minimum strength a signal must have to remain active in the pool.
STRENGTH_FLOOR = 0.05

# Subthreshold bleed: suppressed signals contribute this fraction to the
# effective target, creating the "grief in happiness" effect.
SUBTHRESHOLD_BLEED = 0.12

# Decay rates per exchange (strength multiplied by this each exchange).
DECAY_RATES = {
    "repair":       0.88,
    "conflict":     0.92,
    "ignored":      0.82,
    "teaching":     0.75,
    "warmth":       0.78,
    "lie_detected": 0.70,
    "joke_landed":  0.65,
    "mood_detect":  0.80,
    # Prior belief signals — asymmetric by design: warm priors are earned and
    # persist; cold priors yield to new positive evidence without locking in.
    "prior_warm":    0.95,
    "prior_neutral": 0.93,
    "prior_cold":    0.88,
}

# Default valence targets per source (used when caller doesn't provide one).
DEFAULT_TARGETS = {
    "repair":       +0.55,
    "conflict":     -0.60,
    "ignored":      -0.35,
    "teaching":     +0.45,
    "warmth":       +0.35,
    "lie_detected": -0.40,
    "joke_landed":  +0.30,
    "mood_detect":   0.0,
    "prior_warm":   +0.35,
    "prior_neutral": 0.0,
    "prior_cold":   -0.30,
}

# Maximum pool size — weakest signals displaced when full.
MAX_POOL_SIZE = 8


class CompetingSignal:
    """A single signal in the competition pool."""
    __slots__ = ("source", "target_valence", "strength",
                 "decay_rate", "registered_at", "suppressed")

    def __init__(self, source: str, target_valence: float, strength: float):
        self.source         = source
        self.target_valence = target_valence
        self.strength       = strength
        self.decay_rate     = DECAY_RATES.get(source, 0.80)
        self.registered_at  = time.time()
        self.suppressed     = False  # True = subthreshold, not dominant

    def decay(self):
        self.strength *= self.decay_rate

    def is_alive(self) -> bool:
        return self.strength >= STRENGTH_FLOOR

    def __repr__(self):
        return (f"CompetingSignal({self.source!r}, "
                f"target={self.target_valence:+.2f}, "
                f"strength={self.strength:.3f}, "
                f"suppressed={self.suppressed})")


class EmotionalCompetitionPool:
    """
    Pool of competing affective/relational signals resolved by lateral inhibition.

    Usage:
        pool = EmotionalCompetitionPool()
        pool.reset()                          # at conversation start
        pool.register("conflict", strength=0.85)
        pool.register("repair",   strength=0.70)
        target, dominant, has_bleed = pool.resolve(current_valence=valence)
        pool.advance_exchange()               # decay after each exchange
    """

    def __init__(self):
        self._signals: list[CompetingSignal] = []
        self._last_dominant: str | None = None
        self._exchange_count: int = 0

    def reset(self):
        """Reset pool at conversation start."""
        self._signals = []
        self._last_dominant = None
        self._exchange_count = 0

    def register(self, source: str, strength: float,
                 target_valence: float | None = None):
        """
        Register a competing signal. Priors (prior_warm/neutral/cold) are
        expectations registered at conversation start; event evidence (repair,
        conflict, ...) is registered per-exchange. A signal from an existing
        source is reinforced rather than duplicated.
        """
        if target_valence is None:
            target_valence = DEFAULT_TARGETS.get(source, 0.0)
        strength = max(0.0, min(1.0, strength))

        for sig in self._signals:
            if sig.source == source:
                sig.strength = min(1.0, max(sig.strength, strength) + 0.08)
                sig.target_valence = target_valence
                sig.suppressed = False
                return

        if len(self._signals) >= MAX_POOL_SIZE:
            self._signals.sort(key=lambda s: s.strength)
            self._signals.pop(0)

        self._signals.append(CompetingSignal(source, target_valence, strength))

    def register_evidence(self, source: str, strength: float,
                          target_valence: float | None = None):
        """
        Register per-exchange evidence as a reinforcement of the corresponding
        prior (a Bayesian belief update), not as a new independent hypothesis.
        Evidence registers at reduced strength; the prior's slow decay handles
        persistence. Unknown sources register directly.
        """
        EVIDENCE_SCALE = 0.70
        POSITIVE_SOURCES = {"repair", "warmth", "teaching"}
        NEGATIVE_SOURCES = {"conflict", "lie_detected", "ignored"}

        if source in POSITIVE_SOURCES:
            self.register("prior_warm", strength=strength * EVIDENCE_SCALE)
        elif source in NEGATIVE_SOURCES:
            self.register("prior_cold", strength=strength * EVIDENCE_SCALE)
        elif source == "mood_detect":
            tv = target_valence if target_valence is not None else 0.0
            if tv > 0.10:
                self.register("prior_warm", strength=strength * EVIDENCE_SCALE)
            elif tv < -0.10:
                self.register("prior_cold", strength=strength * EVIDENCE_SCALE)
            else:
                self.register("prior_neutral", strength=strength * EVIDENCE_SCALE)
        else:
            self.register(source, strength, target_valence)

    def resolve(self, current_valence: float,
                intero_influence: float = 0.0,
                rumination_load: float = 0.0
                ) -> tuple[float | None, str | None, bool]:
        """
        Apply lateral inhibition and resolve to an effective target valence.

        Interoception and rumination modulate (amplify) negative signal strength
        rather than entering the pool as competitors.

        Returns (effective_target, dominant_source, has_subthreshold_bleed).
        effective_target is None when the pool is empty.
        """
        self._signals = [s for s in self._signals if s.is_alive()]
        if not self._signals:
            return None, None, False

        # Modulation: body discomfort and rumination prime negative reads.
        for sig in self._signals:
            if sig.target_valence < 0.0:
                if intero_influence > 0.30:
                    sig.strength = min(1.0, sig.strength * (1.0 + intero_influence * 0.20))
                if rumination_load > 0.40 and sig.source in ("conflict", "ignored"):
                    sig.strength = min(1.0, sig.strength * (1.0 + rumination_load * 0.15))

        # Lateral inhibition: the strongest signal suppresses the rest.
        dominant = max(self._signals, key=lambda s: s.strength)
        for sig in self._signals:
            if sig is dominant:
                sig.suppressed = False
                continue
            if dominant.strength > 0.0:
                dominance_ratio = min(1.0, (dominant.strength - sig.strength) / dominant.strength)
                sig.strength *= (1.0 - INHIBITION_FACTOR * dominance_ratio)
                sig.suppressed = sig.strength < STRENGTH_FLOOR * 3.0

        self._last_dominant = dominant.source

        # Subthreshold bleed: suppressed signals still contribute a little.
        suppressed = [s for s in self._signals if s is not dominant and s.is_alive()]
        has_bleed = bool(suppressed)
        bleed_target = sum(s.target_valence * s.strength for s in suppressed)
        bleed_weight = sum(s.strength for s in suppressed)

        if has_bleed and bleed_weight > 0.0:
            bleed_contribution = bleed_target / bleed_weight
            effective_target = (dominant.target_valence * (1.0 - SUBTHRESHOLD_BLEED)
                                + bleed_contribution * SUBTHRESHOLD_BLEED)
        else:
            effective_target = dominant.target_valence

        return effective_target, dominant.source, has_bleed

    def advance_exchange(self):
        """Decay all signals and prune dead ones. Call after resolve()."""
        self._exchange_count += 1
        for sig in self._signals:
            sig.decay()
        self._signals = [s for s in self._signals if s.is_alive()]

    def get_pool_summary(self) -> list[dict]:
        """Return current pool state for calibration/debugging."""
        return [
            {
                "source":         s.source,
                "target_valence": round(s.target_valence, 3),
                "strength":       round(s.strength, 3),
                "suppressed":     s.suppressed,
            }
            for s in sorted(self._signals, key=lambda s: -s.strength)
        ]

    def is_empty(self) -> bool:
        return len(self._signals) == 0

    def dominant_source(self) -> str | None:
        return self._last_dominant

    def dominant_strength(self) -> float:
        """Strength of the current dominant signal (0.0 if empty)."""
        if not self._last_dominant:
            return 0.0
        for sig in self._signals:
            if sig.source == self._last_dominant:
                return sig.strength
        return 0.0