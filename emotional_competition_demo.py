"""
Demo: lateral inhibition with subthreshold bleed. A conflict opens the
conversation (cold prior dominant), then repair evidence arrives. Watch the
dominant flip to warm while the cold prior bleeds through — the warmth doesn't
fully register at first. Run: python examples/emotional_competition_demo.py
"""
from individua.emotional_competition import EmotionalCompetitionPool


def line(ex, target, dominant, bleed, pool):
    tgt = f"{target:+.3f}" if target is not None else "  none"
    print(f"ex {ex}: effective={tgt}  dominant={dominant or '-':<11} "
          f"bleed={'yes' if bleed else 'no ':<3}  pool={pool.get_pool_summary()}")


def main():
    pool = EmotionalCompetitionPool()
    pool.reset()

    # Conversation opens tense: a cold prior is seeded strong.
    pool.register("prior_cold", strength=0.85)
    print("Tense opening (cold prior strong), then repair arrives:\n")

    for ex in range(1, 8):
        if ex == 2:
            # Repair lands on exchange 2, and keeps coming.
            pool.register_evidence("repair", strength=0.80)
        if ex in (3, 4):
            pool.register_evidence("warmth", strength=0.70)
        target, dominant, bleed = pool.resolve(current_valence=-0.2)
        line(ex, target, dominant, bleed, pool)
        pool.advance_exchange()

    print("\nNote how the effective target climbs as warm evidence accumulates, "
          "but stays *below* the warm prior's +0.35 target while the cold prior "
          "is still alive and bleeding through. That lag is the texture.")


if __name__ == "__main__":
    main()