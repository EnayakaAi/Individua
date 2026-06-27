# individua

**A psychology-grounded affective & cognitive substrate for AI agents.**

`individua` is a small, dependency-light Python library that gives an LLM-based
agent a *substrate* — a layer of slow-moving internal state that sits underneath
the language model and shapes how it reads and responds to the world. Not memory.
Not a bigger context window. The part biology gives you for free and current
agents don't have: neuromodulatory gain, affective valence, prediction error,
homeostatic drive, and the way those couple into perception.

> Most agent work treats the LLM as the whole mind. This treats the LLM as the
> *cortex* — the tool layer — and asks what the rest of the nervous system would
> have to look like for behavior to feel like a continuous individual rather than
> a stateless responder.

---

## Why this exists

The dominant levers for "more capable agents" are **training** (more parameters,
better data) and **memory** (retrieval, longer context). Both are real. Both are
also the *learned* layer — the equivalent of everything a person picks up in
school. Neither touches the layer underneath: the neuromodulatory and affective
machinery that decides, moment to moment, *how much a given input moves you*,
*how sharply you discriminate signal from noise*, *what gets consolidated*, and
*what resting state you drift back toward*.

In humans that substrate is not learned. It is biological, it is individual, and
it is what makes two people with identical knowledge respond to the same sentence
completely differently. `individua` is an attempt to make that substrate explicit
and reusable, so that anyone building an agent — a companion, an NPC, a long-lived
assistant, a research testbed for affective computing — can plug in genuine state
dynamics instead of faking them in a system prompt.

The conceptual model behind the library is documented in full in
[`docs/architecture_of_individuality.md`](docs/architecture_of_individuality.md):
an eight-layer account of what makes an individual an individual, drawn from
developmental psychology, behavioral genetics, affective neuroscience, and
phenomenology, with each claim mapped to a specific computational mechanism.

---

## The core idea: valence as common currency

Every subsystem reads and writes a shared signal — **valence**, a scalar internal
state. No single subsystem decides behavior. Behavior is the emergent product of
all of them at a given instant, held inside bounded feedback loops. This is what
lets the system produce variation ("chaos") without becoming random: the loops
are coupled, but each is range-limited.

```
                  ┌─────────────────────────────────────────┐
   input  ──────▶ │  perception (gain-modulated reading)     │
                  └───────────────┬─────────────────────────┘
                                  │ prediction error
        ┌─────────────────────────┼──────────────────────────┐
        ▼                         ▼                          ▼
  neuromodulators          emotional state              homeostatic
  (broadcast gain)   ◀───▶  (valence + inertia)  ◀───▶   drives
        │                         │                          │
        └─────────────┬───────────┴──────────────┬───────────┘
                      ▼                           ▼
                consolidation               behavior bias
              (what is encoded)          (what is expressed)
```

Neuromodulators don't carry point-to-point signals — they set the *gain* on the
whole system at once. That broadcast property is the design principle: a single
dopamine level changes how every positive surprise is weighted, everywhere, in
the same instant.

---

## What's in the box

| Module | Role | Status |
|---|---|---|
| `neuromodulators` | DA / NE / 5-HT / ACh as broadcast gain parameters over prediction error, discrimination, homeostasis, and consolidation | **included** |
| `emotional_competition` | Lateral inhibition across an emotion pool; dominant state suppresses competitors with subthreshold bleed | **included** |
| `predictive_state` | Running expectations + per-exchange prediction error as the primary state-update currency | extraction in progress |
| `homeostatic_drive` | Urgency scalar with probabilistic behavioral effects; drive competes, never dictates | extraction in progress |
| `interoception` | Body-state → perception bias pipeline (energy, fatigue, load lower the reading threshold) | extraction in progress |
| `emotion_regulation` | Reappraisal / suppression / raw strategy, each with a distinct valence-delta and rumination cost | extraction in progress |
| `attachment` | Bowlby internal-working-model as a continuous trait that biases perception and repair | extraction in progress |

This repository is being carved out of a larger working system (a fully local,
single-user companion). The substrate modules above were written to be
signal-driven and persona-independent — the personalization lived in a separate
layer — which is what makes the extraction tractable. Two modules ship today as
complete, runnable reference implementations (`neuromodulators` and
`emotional_competition`), each with a standalone example; the rest land module by
module, each de-personalized as it arrives. The roadmap is deliberately public so
the boundary between "shipped" and "in progress" is never blurry.

---

## Quick start

```bash
pip install -e .
python examples/basic_usage.py
```

```python
from individua.neuromodulators import NeuromodulatorState

nm = NeuromodulatorState()

# Recompute broadcast gain from current agent state.
# These inputs come from *your* agent — the substrate is agnostic to their source.
nm.update(
    need_growth=0.60,          # an unmet drive, chronically high
    recent_growth_signal=False,
    rumination_load=0.45,      # some unresolved load
    conflict_active=False,
    sleep_quality=0.50,        # poor rest
    processing_depth=0.70,     # engaged, deep exchange
)

# Read the gain wherever the relevant computation happens.
da_gain = nm.get_da_gain_for_error(prediction_error=+0.30)  # positive surprise
print(nm.get_summary())   # {'dopamine': ..., 'norepinephrine': ..., ...}
```

The point is the last two lines: the same neuromodulator level is read at many
callsites across many subsystems. That's what makes it a neuromodulator and not
just another per-exchange variable.

A second runnable demo shows the competition pool resolving a tense opening into
warmth as repair evidence arrives — with the cold prior still bleeding through:

```bash
python examples/emotional_competition_demo.py
```

---

## What this is *not*

- **Not a model.** It wraps no weights and ships no LLM. It is the state layer you
  run *around* a model.
- **Not a personality prompt.** Nothing here is a string injected into a system
  prompt. These are numeric dynamics that evolve whether or not a generation happens.
- **Not calibrated for you.** Every constant is a first-pass estimate, marked
  `CALIBRATION NEEDED` in source. The library gives you the mechanism and the
  instrumentation; the set points are yours to tune against your own data.

---

## Grounding

The mechanisms are mapped to specific findings rather than invented wholesale.
A non-exhaustive list of what each module leans on:

- Dopamine as learning rate on **positive** prediction error, asymmetric and
  threat-independent (Schultz, 1997)
- Predictive processing / prediction error as primary currency (Clark; Friston)
- Lateral inhibition and emotional competition (winner-take-most with bleed)
- Homeostatic / allostatic regulation and set-point dynamics
- Emotional granularity and regulation strategy cost structure (Barrett; Gross)
- Attachment internal working models (Bowlby)

Full citations and the eight-layer model live in
[`docs/architecture_of_individuality.md`](docs/architecture_of_individuality.md).

---

## Status & honesty

This is early, single-maintainer, and openly experimental. It is extracted from a
system that runs daily but has not been battle-tested as a standalone dependency
by anyone but its author. The calibration constants are unproven. The value today
is as a **reference architecture with a runnable reference implementation** — a
concrete, science-grounded answer to "what would an affective substrate for an
agent actually look like in code," that other people can read, fork, criticize,
and build on. If you are working on the same problem, issues and disagreement are
the most useful thing you can contribute.

## License

Apache-2.0. See [LICENSE](LICENSE).
