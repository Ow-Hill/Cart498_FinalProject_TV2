"""
Tribe V2 Demo Demo.

Everything about TRIBE v2 and the language model goes in THIS file. The website (app.py,
templates/index.html, static/style.css) never needs to change.

The real parts come from tribe_v3.py, the library cells of Tribe_Brain_to_text_prompt_routing_v3.ipynb:

    USE_TRIBE = True    each text is graded by v3's BrainGrader, on TRIBE v2 predictions (TribePredictor)
    USE_LLM = True      new texts are written by v3's Qwen variant generator (generate_variants)

With a switch False, that part runs on the DEMO code at the bottom of this file. Try each switch alone first.
"""

import math
import random
import time
from pathlib import Path

# Switches: set to True to use the real parts (they need the tribe-evo venv, see README).
USE_TRIBE = True
USE_LLM = True

N_CANDIDATES = 20    # texts per generation: the 3 best of the last one, plus new ones
MAX_GENERATIONS = 15  # with TRIBE on a CPU, a generation takes ~5 minutes (~40 s per new text)
PATIENCE = 3         # stop early if the best score has not improved for this many generations

# Which brain areas the grade looks at, by function. Choose from tribe_v3.BRAIN_FUNCTIONS: hearing, language,
# emotion, value, self & others, memory & places, vision, movement & touch, attention & control, semantic memory.
# The area -> function table is written to brain_areas.csv on the first TRIBE run; edit its `functions`
# column to regroup areas.
FOCUS_FUNCTIONS = ["emotion", "semantic memory", "language"]

HERE = Path(__file__).parent
RUNS = HERE / "runs"           # the goal response (goal.npy) and target.csv
CACHE_FOLDER = HERE / "cache"  # TRIBE v2 downloads, cached predictions (cache/tribe/<hash>.npy), WhisperX worker


def save_csv(name, values):
    """Save a list of numbers to runs/<name>.csv (one number per line)."""
    RUNS.mkdir(exist_ok=True)
    (RUNS / f"{name}.csv").write_text("\n".join(str(float(v)) for v in values))


# ===========================================================================
# tribe_v3 (imported only when a switch is on, so the demo needs no torch)
# Needs the notebook's venv: ~/.venvs/tribe-evo (Python 3.12, tribev2, torch 2.6, transformers),
# plus a Hugging Face login with access to Llama 3.2 (`hf auth login`).
# ===========================================================================

_v3 = None
_predictor = None
_parcellation = None


def v3():
    """Imports tribe_v3 the first time it is needed and points its config at this folder."""
    global _v3
    if _v3 is None:
        import torch
        import tribe_v3

        device = "cuda" if torch.cuda.is_available() else "cpu"
        cfg = tribe_v3.CFG  # change its fields, don't replace it: the v3 functions take it as a default argument
        cfg.tribe_cache_dir = str(CACHE_FOLDER / "tribe")
        cfg.brain_areas_csv = str(HERE / "brain_areas.csv")
        cfg.tribe_device = device
        cfg.qwen_device = device
        _v3 = tribe_v3
    return _v3


# ===========================================================================
# TRIBE v2: the goal response and the grader
# ===========================================================================

def load_tribe():
    """The TRIBE v2 predictor and the brain atlas, built once per process (the model itself loads on first use)."""
    global _predictor, _parcellation
    if _predictor is None:
        t3 = v3()
        _parcellation = t3.Parcellation(areas_csv=t3.CFG.brain_areas_csv)
        _predictor = t3.TribePredictor(t3.CFG)
    return _predictor, _parcellation


def predict_video(path):
    """TRIBE v2's predicted response to a video, shape (seconds, 20484). Not yet tried on a Mac CPU."""
    import numpy as np

    predictor, _ = load_tribe()
    events = predictor.model.get_events_dataframe(video_path=Path(path))
    preds, _segments = predictor.model.predict(events=events, verbose=False)
    if len(preds) == 0:
        raise ValueError("TRIBE returned no predictions for this video")
    return np.asarray(preds, dtype=np.float32)


def make_tribe_scorer(reference):
    """
    Predicts the reference's brain response (the goal) and builds v3's BrainGrader around it.
    The grader also predicts 8 neutral sentences once, to subtract the response any speech gives and to
    calibrate scores: 0 = as close to the goal as a neutral sentence, 1 = identical to the goal.
    Returns a function text -> {"score", "confidence", "raw"}.
    """
    import numpy as np

    t3 = v3()
    predictor, parcellation = load_tribe()
    if reference["kind"] == "video":
        goal, goal_text = predict_video(reference["path"]), None
    else:
        goal, goal_text = predictor(reference["text"]), reference["text"]
    grader = t3.BrainGrader(goal, predictor=predictor, goal_text=goal_text, parcellation=parcellation,
                            focus={"functions": FOCUS_FUNCTIONS})

    RUNS.mkdir(exist_ok=True)
    np.save(RUNS / "goal.npy", grader.goal_response)  # (seconds, 20484)
    save_csv("target", grader.goal.rois[:, grader.focus].mean(axis=0))  # time-averaged, one per focus region

    def score_text(text):
        result = grader.grade(text)  # cached by text, so a parent kept for the next generation costs nothing
        raw = result.raw if math.isfinite(result.raw) else None
        return {"score": result.score, "confidence": result.confidence, "raw": raw}

    return score_text


# ===========================================================================
# Language model: v3's Qwen variant generator
# ===========================================================================

def reset_llm(reference):
    """Forgets the texts generated in earlier runs, as v3's evo_loop does at the start of a run."""
    t3 = v3()
    t3.seen_prompts.clear()
    t3.seen_prompts.update(t3.normalize(t) for t in t3.base_prompt_seeds)
    if reference["kind"] == "text":  # never hand the goal text back as a candidate
        t3.seen_prompts.add(t3.normalize(reference["text"]))


def mutate_with_llm(parents, n):
    """
    parents: the best candidates of the last generation, as {"text", "score"} dicts (empty on the first call).
    First call: v3's seed prompts. After that: the parents again, plus Qwen variants of each one. A parent
    with a low score gets a hotter "shift the emotion" rewrite, a high one a cooler "keep the emotion" one.
    """
    t3 = v3()
    if not parents:
        return list(t3.base_prompt_seeds)[:n]

    texts = [p["text"] for p in parents]
    per_parent = math.ceil(max(n - len(texts), 0) / len(texts))
    children = []
    try:
        if per_parent:
            for parent in parents:
                children += t3.generate_variants([parent["text"], parent["score"]], per_parent)
    finally:
        # Qwen is idle while TRIBE grades the new texts: free its ~2 GB until the next generation needs it.
        t3.unload_qwen()
    return (texts + children)[:n]


# ===========================================================================
# DEMO versions (used while the switches are False)
# In the demo, a "brain pattern" is just how often each letter starts a word,
# and two patterns are compared by their Pearson correlation.
# ===========================================================================

WORDS = ("the quiet letter folded light slowly again water small kept somewhere home hands "
         "morning stone heavy sudden warm distance listening held break open grief window "
         "tender weight remember kitchen rain slow").split()


def demo_pattern(stimulus):
    time.sleep(0.1)  # pretend this is slow
    text = stimulus["text"] if stimulus["kind"] == "text" else "a quiet beach at dusk"
    words = text.lower().split()
    return [sum(w.startswith(c) for w in words) / max(1, len(words)) for c in "abcdefghijklmnopqrstuvwxyz"]


def score_match(target, candidate):
    """Pearson correlation. Higher = closer to the target. Always a plain Python number."""
    mean_t = sum(target) / len(target)
    mean_c = sum(candidate) / len(candidate)
    top = sum((a - mean_t) * (b - mean_c) for a, b in zip(target, candidate))
    bottom = (sum((a - mean_t) ** 2 for a in target) * sum((b - mean_c) ** 2 for b in candidate)) ** 0.5
    return float(top / bottom) if bottom else 0.0


def make_demo_scorer(reference):
    target = demo_pattern(reference)
    save_csv("target", target)
    return lambda text: {"score": score_match(target, demo_pattern({"kind": "text", "text": text}))}


def demo_mutate(parents, n):
    if not parents:
        return [" ".join(random.choices(WORDS, k=12)) for _ in range(n)]

    top_texts = [p["text"] for p in parents]
    new_texts = [top_texts[0]]  # keep the best one unchanged
    while len(new_texts) < n:
        words = random.choice(top_texts).split()
        for _ in range(random.randint(1, 3)):
            words[random.randrange(len(words))] = random.choice(WORDS)
        new_texts.append(" ".join(words))
    return new_texts


# ===========================================================================
# The loop
# ===========================================================================

def make_scorer(reference):
    return make_tribe_scorer(reference) if USE_TRIBE else make_demo_scorer(reference)


def mutate(parents, n):
    return mutate_with_llm(parents, n) if USE_LLM else demo_mutate(parents, n)


def rank_key(candidate):
    """Score first; at equal scores (e.g. several at 0 = no closer than a neutral sentence), raw similarity."""
    raw = candidate.get("raw")
    return candidate["score"], (raw if raw is not None else -math.inf)


def run_loop(reference):
    """
    reference is {"kind": "text", "text": "..."} or {"kind": "video", "path": "..."}.
    Yields one dict per generation, with its candidates sorted from best to worst:

        {"generation": 1, "candidates": [{"text": "...", "score": 0.42}, ...]}

    With USE_TRIBE, each candidate also has "confidence" (probability it beats a neutral sentence) and "raw".
    """
    if USE_LLM:
        reset_llm(reference)
    score_text = make_scorer(reference)
    candidates = mutate([], N_CANDIDATES)
    best_so_far = float("-inf")
    stalled = 0

    for generation in range(1, MAX_GENERATIONS + 1):
        scored = []
        for text in candidates:
            try:
                scored.append({"text": text, **score_text(text)})
            except Exception as error:  # one bad candidate (too short, odd characters) should not stop the run
                print(f"Skipped a candidate: {error}")
                continue
        if not scored:
            raise RuntimeError("None of the candidate texts could be scored")

        scored.sort(key=rank_key, reverse=True)
        yield {"generation": generation, "candidates": scored}

        if scored[0]["score"] > best_so_far + 0.005:
            best_so_far = scored[0]["score"]
            stalled = 0
        else:
            stalled += 1
            if stalled >= PATIENCE:
                return  # plateau

        if generation < MAX_GENERATIONS:  # no variants for a generation that won't run
            candidates = mutate(scored[:3], N_CANDIDATES)
