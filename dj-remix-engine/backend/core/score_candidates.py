def score_candidates(candidates: list) -> list:
    """
    Score each candidate with hard rules and return sorted descending.

    BPM compatibility   0.35   (penalised linearly up to ±10% stretch)
    Harmonic similarity 0.30   (chroma cosine similarity)
    Strategy bonus      0.12   (drum_bridge > bass_swap > echo_out)
    Transition length   0.10   (24–48s preferred)
    Vocal clash penalty –0.20
    Bass conflict       –0.10
    """
    for c in candidates:
        stretch_pct = float(c.get("stretch_pct", 0.0))
        if   stretch_pct <= 4.0:  bpm_score = 0.35
        elif stretch_pct <= 6.0:  bpm_score = 0.22
        elif stretch_pct <= 10.0: bpm_score = 0.08
        else:                     bpm_score = 0.00

        t_len = float(c.get("transition_length", 32.0))
        length_score = 0.10 if 24.0 <= t_len <= 48.0 else (0.05 if t_len >= 16.0 else 0.0)

        strategy_bonus = {"drum_bridge": 0.12, "bass_swap": 0.10, "echo_out": 0.08}

        score = (
            bpm_score
            + float(c.get("harmonic_score", 0.5)) * 0.30
            + strategy_bonus.get(c["strategy"], 0.05)
            + length_score
            - float(c.get("vocal_clash_score", 0.0)) * 0.20
            - float(c.get("bass_conflict_score", 0.0)) * 0.10
        )
        c["score"] = round(max(0.0, score), 4)

    return sorted(candidates, key=lambda x: x["score"], reverse=True)
