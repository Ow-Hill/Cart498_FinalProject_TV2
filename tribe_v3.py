"""
Tribe Brain -> text prompt routing, v3: the library parts of Tribe_Brain_to_text_prompt_routing_v3.ipynb.

Copied from the notebook's sections 1-6 so tribe_loop.py (and the Flask app) can import them:
- config:            EvoConfig, CFG, NEUTRAL_SENTENCES, base_prompt_seeds
- comparison model:  Parcellation, compare_responses, compare_prepared, bootstrap_closer, ...
- grader:            BrainGrader (grade, breakdown, compare_change, set_focus), GradeResult, ChangeReport
- TRIBE v2:          TribePredictor (text -> (seconds, 20484)), patch_whisperx_for_mac, WhisperXWorker
- variant generator: generate_variants (Qwen), load_qwen, seen_prompts, normalize

Differences from the notebook: importing this module runs nothing heavy (no self-test, no seeding, and Qwen
loads on the first generate_variants call), unload_qwen() frees Qwen between uses, and BRAIN_FUNCTIONS has a
"semantic memory" group.
The notebook's evo loop (section 7), plots (8), dry run (9) and entry point (10) are not here.
"""

import hashlib
import json
import math
import os
import random
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import torch


NEUTRAL_SENTENCES = [
    "The meeting has been moved to the second floor conference room.",
    "Please place the folders on the shelf next to the printer.",
    "The bus arrives at the station every fifteen minutes.",
    "There are three chairs and a small table in the room.",
    "The report lists the totals for each month of the year.",
    "The store opens at nine and closes at six on weekdays.",
    "The package was delivered to the front desk this morning.",
    "The form asks for a name, an address and a phone number.",
]


@dataclass
class EvoConfig:
    # Variant generator (Qwen)
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"  # 1.5B fits too; 3B is tight next to TRIBE's Llama-3.2-3B
    # CPU on purpose: with torch 2.6 (pinned by tribev2), generating on MPS corrupts memory and kills the
    # kernel on macOS 26, in fp16 and fp32 alike. CPU costs ~15 s per parent per generation.
    qwen_device: str = "cpu"
    num_variants: int = 3          # children kept per parent each generation
    oversample: int = 2            # extra samples per parent to cover rejected outputs
    max_new_tokens: int = 80
    temp_min: float = 0.6          # temperature for high-scoring parents (refine)
    temp_max: float = 1.2          # temperature for low-scoring parents (explore)
    explore_below: float = 0.5     # parents scoring under this get "change the emotion"

    # Evolution
    num_elites: int = 3            # top-scoring survivors carried forward
    num_random_survivors: int = 1  # random extra survivors, for diversity
    target_score: float = 0.90     # stop when the best score reaches this
    max_generations: int = 5       # hard cap; each generation is ~12 new TRIBE calls
    patience: int = 3              # stop after this many generations with no improvement
    min_improvement: float = 1e-4
    checkpoint_dir: str = "evo_runs"
    seed: int = 0

    # TRIBE v2 predictor (text -> brain response)
    tribe_device: str = "cpu"      # TRIBE has no MPS path (and MPS is unstable with torch 2.6, see above)
    tribe_num_workers: int = 0     # data-loader processes; 0 = load in this process (TRIBE's config says 20)
    tribe_cache_dir: str = "tribe_cache"
    whisper_model: str = "small"   # TRIBE's default is "large-v3" (much slower on CPU; TTS audio is clean)
    whisper_compute_type: str = "int8"  # TRIBE hard-codes float16, which CPUs reject
    whisper_persistent: bool = True     # keep one WhisperX process alive: ~7 s per text instead of ~55 s
    whisper_threads: int = 4

    # Comparison model / grader
    n_time_bins: int = 8           # responses are resampled to this many points on a 0..1 time axis
    # Which brain areas the grade looks at. There are no weights: the grade is the plain mean of the comparison
    # measures over the areas chosen here. Leave all three as they are for the whole cortex.
    # See brain_functions() and brain_areas() (section 2) for what can be chosen.
    focus_functions: list = field(default_factory=list)  # e.g. ["emotion"] or ["emotion", "value"]
    focus_areas: list = field(default_factory=list)      # e.g. ["insula", "Broca", "R G_temporal_middle"]
    focus_hemisphere: str = "both"                       # "both", "L" or "R"
    brain_areas_csv: str = "brain_areas.csv"             # area → function table; written once, then yours to edit
    n_bootstrap: int = 200         # resamples for the change confidence
    top_regions: int = 5           # regions listed in change reports
    baseline_texts: list = field(default_factory=lambda: list(NEUTRAL_SENTENCES))


CFG = EvoConfig()

base_prompt_seeds = [
    "A slightly rusted metal paperclip found near the copy machine",
    "Sunshine unicorns and rainbows surround me, im so freaking happy",
    "Even the trees hold themselves back to a pointed inhospitable scilence",
    "Like a pheonix from the ashes, I rise again with firey retrebution",
]

SAMPLE_CSV = Path("~/Downloads/tribe_predictions_text.csv").expanduser()  # a saved TRIBE output, for tests


N_HEMI = 10242
N_VERTICES = 2 * N_HEMI

# numpy's Apple Accelerate BLAS raises false divide/overflow flags on matmul (the results are exact),
# so the matmuls below run with those flags silenced.
_QUIET_BLAS = dict(divide="ignore", over="ignore", invalid="ignore")


def load_response(path):
    """Loads a TRIBE v2 response saved as .npy or .csv, as a float32 array of shape (seconds, vertices)."""
    path = Path(path).expanduser()
    if path.suffix == ".npy":
        X = np.load(path)
    else:
        df = pd.read_csv(path)
        vertex_cols = [c for c in df.columns if str(c).startswith("vertex_")]
        if not vertex_cols:  # e.g. pd.DataFrame(preds).to_csv(...) gives columns "0".."20483"
            vertex_cols = [c for c in df.columns if str(c).isdigit()]
        X = df[vertex_cols].to_numpy()
    X = as_response(X)
    if X.shape[1] != N_VERTICES:
        print(f"Warning: {path.name} has {X.shape[1]} columns, expected {N_VERTICES} (fsaverage5).")
    return X


def as_response(X):
    X = np.asarray(X, dtype=np.float32)
    return X[None, :] if X.ndim == 1 else X


# Plain-English names for the Destrieux atlas labels (G = gyrus, S = sulcus).
AREA_NAMES = {
    "G_and_S_frontomargin": "fronto-marginal gyrus",
    "G_and_S_occipital_inf": "inferior occipital gyrus",
    "G_and_S_paracentral": "paracentral lobule (legs and feet)",
    "G_and_S_subcentral": "subcentral gyrus (mouth and throat)",
    "G_and_S_transv_frontopol": "frontal pole",
    "G_and_S_cingul-Ant": "anterior cingulate",
    "G_and_S_cingul-Mid-Ant": "mid-anterior cingulate",
    "G_and_S_cingul-Mid-Post": "mid-posterior cingulate",
    "G_cingul-Post-dorsal": "posterior cingulate, upper",
    "G_cingul-Post-ventral": "posterior cingulate, lower",
    "G_cuneus": "cuneus",
    "G_front_inf-Opercular": "Broca's area, opercular part",
    "G_front_inf-Orbital": "inferior frontal gyrus, orbital part",
    "G_front_inf-Triangul": "Broca's area, triangular part",
    "G_front_middle": "middle frontal gyrus",
    "G_front_sup": "superior frontal gyrus",
    "G_Ins_lg_and_S_cent_ins": "insula, long gyri (back)",
    "G_insular_short": "insula, short gyri (front)",
    "G_occipital_middle": "middle occipital gyrus",
    "G_occipital_sup": "superior occipital gyrus",
    "G_oc-temp_lat-fusifor": "fusiform gyrus",
    "G_oc-temp_med-Lingual": "lingual gyrus",
    "G_oc-temp_med-Parahip": "parahippocampal gyrus",
    "G_orbital": "orbitofrontal cortex",
    "G_pariet_inf-Angular": "angular gyrus",
    "G_pariet_inf-Supramar": "supramarginal gyrus",
    "G_parietal_sup": "superior parietal lobule",
    "G_postcentral": "postcentral gyrus (touch)",
    "G_precentral": "precentral gyrus (movement)",
    "G_precuneus": "precuneus",
    "G_rectus": "gyrus rectus",
    "G_subcallosal": "subcallosal area",
    "G_temp_sup-G_T_transv": "Heschl's gyrus (primary auditory)",
    "G_temp_sup-Lateral": "superior temporal gyrus, outer",
    "G_temp_sup-Plan_polar": "planum polare",
    "G_temp_sup-Plan_tempo": "planum temporale",
    "G_temporal_inf": "inferior temporal gyrus",
    "G_temporal_middle": "middle temporal gyrus",
    "Lat_Fis-ant-Horizont": "lateral fissure, front horizontal branch",
    "Lat_Fis-ant-Vertical": "lateral fissure, front vertical branch",
    "Lat_Fis-post": "lateral fissure, back branch",
    "Pole_occipital": "occipital pole",
    "Pole_temporal": "temporal pole",
    "S_calcarine": "calcarine sulcus (primary visual)",
    "S_central": "central sulcus",
    "S_cingul-Marginalis": "cingulate sulcus, marginal branch",
    "S_circular_insula_ant": "insula, front edge",
    "S_circular_insula_inf": "insula, lower edge",
    "S_circular_insula_sup": "insula, upper edge",
    "S_collat_transv_ant": "collateral sulcus, front",
    "S_collat_transv_post": "collateral sulcus, back",
    "S_front_inf": "inferior frontal sulcus",
    "S_front_middle": "middle frontal sulcus",
    "S_front_sup": "superior frontal sulcus",
    "S_interm_prim-Jensen": "intermediate sulcus of Jensen",
    "S_intrapariet_and_P_trans": "intraparietal sulcus",
    "S_oc_middle_and_Lunatus": "middle occipital and lunate sulci",
    "S_oc_sup_and_transversal": "superior and transverse occipital sulci",
    "S_occipital_ant": "anterior occipital sulcus",
    "S_oc-temp_lat": "lateral occipito-temporal sulcus",
    "S_oc-temp_med_and_Lingual": "medial occipito-temporal and lingual sulci",
    "S_orbital_lateral": "orbital sulcus, outer",
    "S_orbital_med-olfact": "orbital sulcus, inner (olfactory)",
    "S_orbital-H_Shaped": "orbital sulci, H-shaped",
    "S_parieto_occipital": "parieto-occipital sulcus",
    "S_pericallosal": "pericallosal sulcus",
    "S_postcentral": "postcentral sulcus",
    "S_precentral-inf-part": "precentral sulcus, lower",
    "S_precentral-sup-part": "precentral sulcus, upper",
    "S_suborbital": "suborbital sulcus",
    "S_subparietal": "subparietal sulcus",
    "S_temporal_inf": "inferior temporal sulcus",
    "S_temporal_sup": "superior temporal sulcus",
    "S_temporal_transverse": "transverse temporal sulcus (auditory)",
}

# function -> (what it does, Destrieux labels). An area may serve several functions.
BRAIN_FUNCTIONS = {
    "hearing": (
        "Sound and speech sounds. TRIBE's text path plays the text aloud, so these respond to every text.",
        ["G_temp_sup-G_T_transv", "S_temporal_transverse", "G_temp_sup-Plan_tempo", "G_temp_sup-Plan_polar",
         "Lat_Fis-post"]),
    "language": (
        "Understanding words and sentences.",
        ["G_front_inf-Opercular", "G_front_inf-Triangul", "G_front_inf-Orbital", "Lat_Fis-ant-Horizont",
         "Lat_Fis-ant-Vertical", "G_temp_sup-Lateral", "S_temporal_sup", "G_temporal_middle", "S_temporal_inf",
         "G_pariet_inf-Angular", "G_pariet_inf-Supramar", "Pole_temporal"]),
    "emotion": (
        "Feelings, arousal and body state (insula and anterior cingulate).",
        ["G_insular_short", "G_Ins_lg_and_S_cent_ins", "S_circular_insula_ant", "S_circular_insula_inf",
         "S_circular_insula_sup", "G_and_S_cingul-Ant", "G_and_S_cingul-Mid-Ant", "G_subcallosal"]),
    "value": (
        "Reward, and judging whether something is good or bad (orbitofrontal cortex).",
        ["G_orbital", "G_rectus", "S_orbital_lateral", "S_orbital_med-olfact", "S_orbital-H_Shaped", "S_suborbital",
         "G_front_inf-Orbital", "G_subcallosal"]),
    "self & others": (
        "Thinking about oneself, other people and stories (the default-mode network).",
        ["G_precuneus", "G_cingul-Post-dorsal", "G_cingul-Post-ventral", "S_subparietal", "G_and_S_frontomargin",
         "G_and_S_transv_frontopol", "G_front_sup", "G_pariet_inf-Angular", "Pole_temporal"]),
    "memory & places": (
        "Remembering, and picturing scenes and places.",
        ["G_oc-temp_med-Parahip", "S_collat_transv_ant", "G_cingul-Post-ventral", "S_parieto_occipital"]),
    "vision": (
        "Seeing shapes, objects, faces and scenes. Imagery in a text can drive these too.",
        ["G_cuneus", "S_calcarine", "Pole_occipital", "G_oc-temp_med-Lingual", "G_occipital_middle",
         "G_occipital_sup", "G_and_S_occipital_inf", "S_oc_middle_and_Lunatus", "S_oc_sup_and_transversal",
         "S_occipital_ant", "G_oc-temp_lat-fusifor", "S_oc-temp_lat", "S_oc-temp_med_and_Lingual",
         "S_collat_transv_post", "G_temporal_inf"]),
    "movement & touch": (
        "Moving and feeling the body.",
        ["G_precentral", "S_central", "G_postcentral", "S_postcentral", "G_and_S_paracentral", "G_and_S_subcentral",
         "S_precentral-inf-part", "S_precentral-sup-part", "S_cingul-Marginalis", "G_and_S_cingul-Mid-Post"]),
    "attention & control": (
        "Focusing attention, holding things in mind and planning.",
        ["G_front_middle", "S_front_middle", "S_front_sup", "S_front_inf", "G_parietal_sup",
         "S_intrapariet_and_P_trans", "S_interm_prim-Jensen"]),
    "semantic memory": (
        "Knowledge of word meanings, concepts and facts (anterior temporal lobe and the semantic network).",
        ["Pole_temporal", "G_temporal_middle", "S_temporal_inf", "G_temporal_inf", "G_pariet_inf-Angular",
         "G_front_inf-Orbital", "G_oc-temp_lat-fusifor"]),
}


def load_area_functions(csv_path=None):
    """Destrieux label -> list of function names.

    If csv_path exists, its `functions` column is used (several separated by ";"), so editing that file regroups
    the areas. Otherwise the groups come from BRAIN_FUNCTIONS, and csv_path is written for you to edit.
    """
    default = {label: [] for label in AREA_NAMES}
    for function, (_, labels) in BRAIN_FUNCTIONS.items():
        for label in labels:
            default.setdefault(label, []).append(function)
    if csv_path is None:
        return default
    path = Path(csv_path)
    if path.exists():
        df = pd.read_csv(path, dtype=str).fillna("")
        return {row.label: [f.strip() for f in row.functions.split(";") if f.strip()] for row in df.itertuples()}
    pd.DataFrame([{"label": label, "name": AREA_NAMES.get(label, label), "functions": "; ".join(functions)}
                  for label, functions in default.items()]).to_csv(path, index=False)
    print(f"Wrote {path}: edit its `functions` column to change which areas count for each function.")
    return default


class Parcellation:
    """Averages fsaverage5 vertices into Destrieux atlas regions (falls back to vertex level offline).

    `table` lists the regions with plain-English names and functions; `select` picks regions by function or area.
    """

    def __init__(self, use_atlas=True, n_vertices=N_VERTICES, areas_csv=None):
        self.n_vertices = n_vertices
        self.vertex_region, self.names = None, None
        if use_atlas:
            try:
                self._load_destrieux()
            except Exception as e:  # no internet, old nilearn, ...
                print(f"Destrieux atlas unavailable ({e}). Comparing at vertex level, with no named areas.")
        self.vertex_level = self.vertex_region is None
        if self.vertex_level:
            self.vertex_region = np.arange(n_vertices)
            self.names = [f"vertex_{i}" for i in range(n_vertices)]
            self._W = None
        else:
            valid = self.vertex_region >= 0
            W = np.zeros((n_vertices, len(self.names)), dtype=np.float32)
            W[np.flatnonzero(valid), self.vertex_region[valid]] = 1.0
            self._W = W / W.sum(axis=0, keepdims=True)
        self.set_functions({} if self.vertex_level else load_area_functions(areas_csv))

    def set_functions(self, label_functions):
        """Rebuilds `table` from a {Destrieux label: [function, ...]} mapping."""
        sizes = np.bincount(self.vertex_region[self.vertex_region >= 0], minlength=len(self.names))
        rows = []
        for i, region in enumerate(self.names):
            hemi, label = region.split(" ", 1) if " " in region else ("", region)
            rows.append({"region": region, "hemisphere": hemi, "label": label,
                         "name": AREA_NAMES.get(label, label), "functions": list(label_functions.get(label, [])),
                         "n_vertices": int(sizes[i])})
        self.table = pd.DataFrame(rows)
        found = {f for fs in self.table["functions"] for f in fs}
        self.functions = [f for f in BRAIN_FUNCTIONS if f in found] + sorted(found - set(BRAIN_FUNCTIONS))

    def display(self, i):
        """Plain-English name of region i, e.g. 'L insula, short gyri (front)'."""
        row = self.table.iloc[i]
        return f"{row.hemisphere} {row['name']}".strip()

    def select(self, functions=(), areas=(), hemisphere="both"):
        """Region indices for the chosen functions and/or areas (their union). Nothing chosen = every region.

        functions:  names from `self.functions`, e.g. ["emotion", "language"].
        areas:      region names ("L G_insular_short"), atlas labels ("G_insular_short", both hemispheres), or
                    words found in the plain-English names or labels ("insula", "Broca", "cingul").
        hemisphere: "both", "L" or "R".
        """
        t = self.table
        functions = [functions] if isinstance(functions, str) else list(functions or [])
        areas = [areas] if isinstance(areas, str) else list(areas or [])
        unknown = [f for f in functions if f not in self.functions]
        if unknown:
            raise ValueError(f"Unknown brain function(s) {unknown}. Choose from: {self.functions}")
        if hemisphere not in ("both", "L", "R"):
            raise ValueError(f"hemisphere must be 'both', 'L' or 'R', not {hemisphere!r}")
        if functions or areas:
            mask = np.zeros(len(t), dtype=bool)
            for f in functions:
                mask |= t["functions"].apply(lambda fs: f in fs).to_numpy()
            for a in areas:
                key = a.strip().lower()
                hit = (t["region"].str.lower() == key) | (t["label"].str.lower() == key)
                if not hit.any():
                    hit = (t["name"].str.lower().str.contains(key, regex=False)
                           | t["label"].str.lower().str.contains(key, regex=False))
                if not hit.any():
                    raise ValueError(f"No brain area matches {a!r}. See brain_areas() for the names. (TRIBE v2 "
                                     "predicts the cortex only, so deep areas such as the amygdala aren't there.)")
                mask |= hit.to_numpy()
        else:
            mask = np.ones(len(t), dtype=bool)
        if hemisphere != "both":
            mask &= (t["hemisphere"] == hemisphere).to_numpy()
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            raise ValueError("That selection contains no regions.")
        return idx

    def _load_destrieux(self):
        import warnings
        from nilearn import datasets
        with warnings.catch_warnings():  # nilearn notes that 'Unknown' has no vertices; harmless
            warnings.simplefilter("ignore")
            atlas = datasets.fetch_atlas_surf_destrieux()
        labels = [l.decode() if isinstance(l, bytes) else str(l) for l in atlas["labels"]]
        vertex_region = np.full(self.n_vertices, -1)
        names = []
        for hemi, key, offset in (("L", "map_left", 0), ("R", "map_right", N_HEMI)):
            region_map = np.asarray(atlas[key]).astype(int)
            for idx, name in enumerate(labels):
                if name in ("Unknown", "Medial_wall"):
                    continue
                verts = np.flatnonzero(region_map == idx)
                if verts.size:
                    vertex_region[offset + verts] = len(names)
                    names.append(f"{hemi} {name}")
        self.vertex_region, self.names = vertex_region, names

    @property
    def n_regions(self):
        return len(self.names)

    def to_rois(self, X):
        """(seconds, vertices) -> (seconds, regions)."""
        X = as_response(X)
        if self.vertex_level:
            return X
        with np.errstate(**_QUIET_BLAS):
            return X @ self._W

    def expand(self, R):
        """(seconds, regions) -> (seconds, vertices), e.g. to plot region values on the brain."""
        R = np.atleast_2d(R)
        out = np.zeros((R.shape[0], self.n_vertices), dtype=np.float32)
        valid = self.vertex_region >= 0
        out[:, valid] = R[:, self.vertex_region[valid]]
        return out


def describe_focus(functions=(), areas=(), hemisphere="both"):
    """Readable label for a focus, e.g. 'emotion + insula, left hemisphere'."""
    functions = [functions] if isinstance(functions, str) else list(functions or [])
    areas = [areas] if isinstance(areas, str) else list(areas or [])
    parts = " + ".join(functions + areas) or "whole cortex"
    return parts + {"both": "", "L": ", left hemisphere", "R": ", right hemisphere"}[hemisphere]


def resample_time(X, n_bins):
    """Linearly resamples (seconds, D) onto n_bins points spanning the same 0..1 time axis."""
    X = np.atleast_2d(X)
    T = X.shape[0]
    if T == 1:
        return np.repeat(X, n_bins, axis=0)
    pos = np.linspace(0, T - 1, n_bins)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    w = (pos - lo)[:, None]
    return (1 - w) * X[lo] + w * X[hi]


def change_profile(X):
    """How much a response changes over time, from its 1-second differences Δ_t = X[t+1] − X[t].

    Returns `step_norm` (size of each 1-s change), `per_column` (total |change| of each region or vertex)
    and `energy` (mean change per second).
    """
    X = np.atleast_2d(X)
    if X.shape[0] < 2:
        return {"step_norm": np.zeros(0), "per_column": np.zeros(X.shape[1]), "energy": float("nan")}
    D = np.diff(X, axis=0)
    step = np.linalg.norm(D, axis=1)
    return {"step_norm": step, "per_column": np.abs(D).sum(axis=0), "energy": float(step.mean())}


@dataclass
class Prepared:
    """A response ready to compare: region time series plus its time-normalised, baseline-subtracted form."""
    rois: np.ndarray   # (seconds, regions), 1-s resolution
    traj: np.ndarray   # (n_bins, regions), resampled, baseline subtracted
    n_seconds: int


def prepare_rois(rois, baseline, n_bins):
    traj = resample_time(rois, n_bins)
    if baseline is not None:
        traj = traj - baseline
    return Prepared(rois=np.atleast_2d(rois), traj=traj, n_seconds=np.atleast_2d(rois).shape[0])


def prepare_response(X, parc, baseline=None, n_bins=CFG.n_time_bins):
    return prepare_rois(parc.to_rois(X), baseline, n_bins)


def _corr(a, b):
    a = np.ravel(a) - np.mean(a)
    b = np.ravel(b) - np.mean(b)
    with np.errstate(**_QUIET_BLAS):
        ab, aa, bb = float(a @ b), float(a @ a), float(b @ b)
    den = math.sqrt(aa * bb)
    return ab / den if den > 1e-12 else float("nan")


def _energy(rois, cols=None):
    R = rois if cols is None else rois[:, cols]
    if R.shape[0] < 2:
        return float("nan")
    return float(np.linalg.norm(np.diff(R, axis=0), axis=1).mean())


MEASURES = ("pattern", "trajectory", "dynamics", "magnitude")


def _mean_finite(values):
    values = [v for v in values if np.isfinite(v)]
    return float(np.mean(values)) if values else float("nan")


@dataclass
class Comparison:
    raw: float          # plain mean of the measures; 1 = identical
    components: dict    # pattern, trajectory, dynamics, magnitude
    roi_diff: np.ndarray  # mean (candidate − goal) per region used, over time


def compare_prepared(cand, goal, cols=None):
    """Compares two Prepared responses. `cols` restricts the comparison to those regions (indices may repeat)."""
    c = cand.traj if cols is None else cand.traj[:, cols]
    g = goal.traj if cols is None else goal.traj[:, cols]
    comps = {
        "pattern": _corr(c.mean(0), g.mean(0)),                           # needs 2+ regions
        "trajectory": _mean_finite([_corr(c[t], g[t]) for t in range(len(c))]),
        "dynamics": float("nan"),
        "magnitude": float("nan"),
    }
    if cand.n_seconds >= 2 and goal.n_seconds >= 2:
        comps["dynamics"] = _corr(np.diff(c, axis=0), np.diff(g, axis=0))
        ec, eg = _energy(cand.rois, cols), _energy(goal.rois, cols)
        if ec > 0 and eg > 0:
            comps["magnitude"] = min(ec, eg) / max(ec, eg)
    return Comparison(raw=_mean_finite(comps.values()), components=comps, roi_diff=(c - g).mean(0))


def compare_responses(candidate, goal, parc, baseline=None, cfg=CFG, cols=None):
    """Compares two raw TRIBE responses, (seconds, 20484) each. Lengths may differ."""
    a = prepare_response(candidate, parc, baseline, cfg.n_time_bins)
    b = prepare_response(goal, parc, baseline, cfg.n_time_bins)
    return compare_prepared(a, b, cols)


def region_distance(cand, goal):
    """Per-region RMS distance between two Prepared trajectories."""
    return np.sqrt(((cand.traj - goal.traj) ** 2).mean(axis=0))


def area_measures(cand, goal):
    """One value per region: how its time course follows the goal's (`time_r`), RMS distance, mean
    difference (candidate − goal) and change-size ratio (`magnitude`, as in compare_prepared)."""
    c, g = cand.traj, goal.traj
    time_r = np.array([_corr(c[:, i], g[:, i]) for i in range(c.shape[1])])
    if cand.n_seconds >= 2 and goal.n_seconds >= 2:
        ec = np.abs(np.diff(cand.rois, axis=0)).mean(axis=0)
        eg = np.abs(np.diff(goal.rois, axis=0)).mean(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            magnitude = np.where((ec > 0) & (eg > 0), np.minimum(ec, eg) / np.maximum(ec, eg), np.nan)
    else:
        magnitude = np.full(c.shape[1], np.nan)
    return {"time_r": time_r, "distance": region_distance(cand, goal), "diff": (c - g).mean(axis=0),
            "magnitude": magnitude}


def bootstrap_closer(child, parent, goal, n=200, seed=0, cols=None):
    """P(child is closer to the goal than the parent), by resampling regions (within `cols`) with replacement.

    Returns (probability, deltas): 1 = confidently closer, 0.5 = no evidence, 0 = confidently further.
    """
    rng = np.random.default_rng(seed)
    pool = np.arange(goal.traj.shape[1]) if cols is None else np.asarray(cols)
    deltas = np.empty(n)
    for i in range(n):
        sample = rng.choice(pool, pool.size)
        deltas[i] = (compare_prepared(child, goal, sample).raw
                     - compare_prepared(parent, goal, sample).raw)
    deltas = deltas[np.isfinite(deltas)]
    if deltas.size == 0:
        return 0.5, deltas
    return float(np.mean(deltas > 0) + 0.5 * np.mean(deltas == 0)), deltas


def normal_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


@dataclass
class GradeResult:
    text: str
    score: float        # 0 = as close as a neutral sentence, 1 = identical to the goal
    confidence: float   # probability the text beats a neutral sentence
    raw: float          # uncalibrated similarity: plain mean of the measures
    components: dict
    n_seconds: int
    focus: str = "whole cortex"


@dataclass
class ChangeReport:
    shift: float              # 1 − similarity(child, parent); 0 = same brain response
    delta_score: float        # child score − parent score
    change_confidence: float  # P(child closer to the goal than the parent)
    top_regions: list         # [{"region", "moved", "direction"}], largest moves first


class BrainGrader:
    """Scores texts by how closely their predicted brain response matches a goal response, over chosen areas."""

    def __init__(self, goal_response, predictor=None, cfg=CFG, goal_text=None,
                 parcellation=None, baseline_texts=None, focus=None):
        self.cfg = cfg
        self.predictor = predictor
        self.goal_text = goal_text
        self.parc = parcellation or Parcellation(areas_csv=cfg.brain_areas_csv)
        self._rois, self._prepared, self._grades, self._nulls = {}, {}, {}, {}

        if isinstance(goal_response, (str, Path)):
            goal_response = load_response(goal_response)
        self.goal_response = as_response(goal_response)
        goal_rois = self.parc.to_rois(self.goal_response)

        texts = list(cfg.baseline_texts if baseline_texts is None else baseline_texts)
        if texts and predictor is None:
            print("No predictor: skipping the neutral-sentence baseline and calibration.")
            texts = []
        self.baseline_texts = texts
        trajs = None
        if texts:
            print(f"Building the baseline from {len(texts)} neutral sentence(s)...")
            trajs = np.stack([resample_time(self._text_rois(t), cfg.n_time_bins) for t in texts])
        self.baseline = trajs.mean(axis=0) if trajs is not None else None
        self.goal = prepare_rois(goal_rois, self.baseline, cfg.n_time_bins)
        self._null_pairs = self._leave_one_out_pairs(trajs)
        if not self._null_pairs:
            print("No null set: scores are uncalibrated raw similarity.")

        focus = focus or {"functions": cfg.focus_functions, "areas": cfg.focus_areas,
                          "hemisphere": cfg.focus_hemisphere}
        self.set_focus(**focus)

    @classmethod
    def from_goal_text(cls, goal_text, predictor, cfg=CFG, **kwargs):
        print(f"Predicting the goal response for: {goal_text!r}")
        return cls(predictor(goal_text), predictor=predictor, cfg=cfg, goal_text=goal_text, **kwargs)

    # ---- focus: which brain areas the grade looks at ------------------------------------------------
    def set_focus(self, functions=(), areas=(), hemisphere="both"):
        """Chooses the brain areas the grade looks at; nothing chosen = whole cortex.

        functions: e.g. ["emotion", "value"] (see brain_functions()); areas: e.g. ["insula", "Broca"] (see
        brain_areas()); hemisphere: "both", "L" or "R". Cached grades are cleared and the null is recomputed
        for these areas from the neutral sentences already predicted, so no new TRIBE calls are made.
        """
        functions = [functions] if isinstance(functions, str) else list(functions or [])
        areas = [areas] if isinstance(areas, str) else list(areas or [])
        self.focus = self.parc.select(functions, areas, hemisphere)
        self.focus_spec = {"functions": functions, "areas": areas, "hemisphere": hemisphere}
        self.focus_label = describe_focus(functions, areas, hemisphere)
        self._grades = {}
        self.null_mean, self.null_std, self.null_raws = self.null(self.focus)
        print(f"Focus: {self.focus_label} ({len(self.focus)} of {self.parc.n_regions} regions). "
              f"Null (neutral sentences vs goal): raw mean {self.null_mean:.3f}, sd {self.null_std:.3f}")
        return self

    # ---- calibration -------------------------------------------------------------------------
    def _leave_one_out_pairs(self, trajs):
        """For each neutral sentence: (it, goal), both with a baseline that leaves that sentence out."""
        if trajs is None or len(trajs) < 2:
            return []
        nb, total, pairs = self.cfg.n_time_bins, trajs.sum(axis=0), []
        for i, text in enumerate(self.baseline_texts):
            loo = (total - trajs[i]) / (len(trajs) - 1)
            pairs.append((prepare_rois(self._text_rois(text), loo, nb), prepare_rois(self.goal.rois, loo, nb)))
        return pairs

    def null(self, cols):
        """(mean, sd, raws) of neutral-sentence similarity to the goal over regions `cols` (cached)."""
        key = tuple(int(c) for c in cols)
        if key not in self._nulls:
            if not self._null_pairs:
                self._nulls[key] = (0.0, 0.25, [])
            else:
                raws = [compare_prepared(cand, goal, cols).raw for cand, goal in self._null_pairs]
                finite = np.array([r for r in raws if np.isfinite(r)])
                mean = float(finite.mean()) if finite.size else 0.0
                sd = max(float(finite.std(ddof=1)) if finite.size > 1 else 0.0, 0.05)
                self._nulls[key] = (mean, sd, raws)
        return self._nulls[key]

    def score_from_raw(self, raw, null=None):
        mean = self.null_mean if null is None else null[0]
        if not np.isfinite(raw):
            return 0.0
        return float(np.clip((raw - mean) / max(1.0 - mean, 1e-6), 0.0, 1.0))

    def confidence_from_raw(self, raw, null=None):
        mean, sd = (self.null_mean, self.null_std) if null is None else null[:2]
        return normal_cdf((raw - mean) / sd) if np.isfinite(raw) else 0.0

    # ---- responses ---------------------------------------------------------------------------
    def _text_rois(self, text):
        if text not in self._rois:
            if self.predictor is None:
                raise ValueError("This grader has no predictor, so it can only grade arrays (grade_response).")
            self._rois[text] = self.parc.to_rois(as_response(self.predictor(text)))
        return self._rois[text]

    def prepared(self, text):
        if text not in self._prepared:
            self._prepared[text] = prepare_rois(self._text_rois(text), self.baseline, self.cfg.n_time_bins)
        return self._prepared[text]

    # ---- grading -----------------------------------------------------------------------------
    def _result(self, text, prep):
        comp = compare_prepared(prep, self.goal, self.focus)
        return GradeResult(text=text, score=self.score_from_raw(comp.raw),
                           confidence=self.confidence_from_raw(comp.raw), raw=comp.raw,
                           components=comp.components, n_seconds=prep.n_seconds, focus=self.focus_label)

    def grade(self, text):
        """Full grade for one text over the focus areas (cached)."""
        if text not in self._grades:
            self._grades[text] = self._result(text, self.prepared(text))
        return self._grades[text]

    def grade_response(self, response, text="<array>"):
        """Grades a raw (seconds, 20484) response directly, without the predictor."""
        prep = prepare_rois(self.parc.to_rois(response), self.baseline, self.cfg.n_time_bins)
        return self._result(text, prep)

    def __call__(self, texts):
        """Scores in [0, 1] for each text. Drop-in replacement for grade_prompts."""
        texts = [texts] if isinstance(texts, str) else list(texts)
        new = [t for t in texts if t not in self._grades]
        print(f"Grading {len(texts)} prompt(s) ({len(new)} new)...")
        return [self.grade(t).score for t in texts]

    # ---- reading the comparison by brain function and area -----------------------------------
    def _row(self, prep, cols):
        comp, null = compare_prepared(prep, self.goal, cols), self.null(cols)
        return {"regions": len(cols), **comp.components, "raw": comp.raw,
                "score": self.score_from_raw(comp.raw, null), "confidence": self.confidence_from_raw(comp.raw, null)}

    def breakdown(self, text, by="function"):
        """How a text's brain response compares with the goal, per brain function or per brain area.

        by="function": one row per function, plus the current focus and the whole cortex. Columns: number of
                       regions, the four measures, `raw` (their plain mean), and `score` / `confidence`
                       calibrated for those regions.
        by="area":     one row per region. Columns: plain name, functions, `in_focus`, `time_r` (its time course
                       vs the goal's), `distance`, `diff` (text − goal) and `magnitude` (change-size ratio).
        `text` may also be a raw (seconds, 20484) array.
        """
        if isinstance(text, str):
            prep = self.prepared(text)
        else:
            prep = prepare_rois(self.parc.to_rois(text), self.baseline, self.cfg.n_time_bins)
        if by == "area":
            t = self.parc.table[["region", "name", "functions"]].copy()
            t["in_focus"] = np.isin(np.arange(len(t)), self.focus)
            for key, values in area_measures(prep, self.goal).items():
                t[key] = values
            return t
        if by != "function":
            raise ValueError("by must be 'function' or 'area'")
        rows = {}
        if self.focus_label != "whole cortex":
            rows[f"focus: {self.focus_label}"] = self._row(prep, self.focus)
        rows["whole cortex"] = self._row(prep, np.arange(self.parc.n_regions))
        for function in self.parc.functions:
            rows[function] = self._row(prep, self.parc.select(functions=[function]))
        return pd.DataFrame.from_dict(rows, orient="index")

    def scores_by_function(self, text):
        """{function: calibrated score} for a text."""
        table = self.breakdown(text)
        return {f: float(table.loc[f, "score"]) for f in self.parc.functions}

    # ---- change ------------------------------------------------------------------------------
    def compare_change(self, child_text, parent_text):
        """How far the child's brain response moved from its parent's, and whether toward the goal
        (over the focus areas)."""
        c, p, cols = self.prepared(child_text), self.prepared(parent_text), self.focus
        shift = 1.0 - compare_prepared(c, p, cols).raw
        conf, _ = bootstrap_closer(c, p, self.goal, self.cfg.n_bootstrap, seed=self.cfg.seed, cols=cols)
        moved = np.sqrt(((c.traj - p.traj) ** 2).mean(axis=0))
        closer = region_distance(c, self.goal) < region_distance(p, self.goal)
        top = [{"region": self.parc.names[i], "name": self.parc.display(i), "moved": round(float(moved[i]), 5),
                "direction": "toward" if closer[i] else "away"}
               for i in cols[np.argsort(moved[cols])[::-1][: self.cfg.top_regions]]]
        return ChangeReport(shift=float(shift),
                            delta_score=self.grade(child_text).score - self.grade(parent_text).score,
                            change_confidence=conf, top_regions=top)

    def region_distance(self, text):
        """Per-region distance to the goal, all regions (used for the change-over-time history)."""
        return region_distance(self.prepared(text), self.goal)

    def region_report(self, text, k=8):
        """The focus regions where the text's response differs most from the goal: [(name, text − goal)]."""
        diff = (self.prepared(text).traj - self.goal.traj).mean(axis=0)
        idx = self.focus[np.argsort(np.abs(diff[self.focus]))[::-1][:k]]
        return [(self.parc.display(i), float(diff[i])) for i in idx]


def region_noise(parc, n_seconds, scale, rng):
    """Spatially coherent noise: one random value per region, spread to its vertices."""
    return parc.expand(rng.normal(0, scale, (n_seconds, parc.n_regions)))


def self_test(path=SAMPLE_CSV, parc=None, cfg=CFG):
    X = load_response(path)
    parc = parc or Parcellation(areas_csv=cfg.brain_areas_csv)
    rng = np.random.default_rng(0)
    roi_sd = float(parc.to_rois(X).std())
    print(f"Loaded {path.name}: {X.shape[0]} s × {X.shape[1]} vertices, {parc.n_regions} regions\n")

    def cmp(a, b, cols=None):
        return compare_responses(a, b, parc, None, cfg, cols)

    same, rev = cmp(X, X), cmp(X[::-1], X)
    resampled = cmp(resample_time(X, 5), X)  # same response, slower: magnitude (change per second) drops
    shape_min = min(resampled.components[k] for k in ("pattern", "trajectory", "dynamics"))
    noise = cmp(region_noise(parc, X.shape[0], roi_sd, rng), X)

    goal = prepare_response(X, parc)
    near = prepare_response(X + region_noise(parc, X.shape[0], 0.3 * roi_sd, rng), parc)
    far = prepare_response(X + region_noise(parc, X.shape[0], 1.0 * roi_sd, rng), parc)
    p_closer, _ = bootstrap_closer(near, far, goal, cfg.n_bootstrap)
    p_reverse, _ = bootstrap_closer(far, near, goal, cfg.n_bootstrap)

    # Noise everywhere except the hearing areas: a hearing focus should still see a perfect match.
    hearing = parc.select(functions=["hearing"]) if "hearing" in parc.functions else np.arange(2)
    R = rng.normal(0, roi_sd, (X.shape[0], parc.n_regions))
    R[:, hearing] = 0.0
    elsewhere = X + parc.expand(R)
    focused, unfocused = cmp(elsewhere, X, hearing), cmp(elsewhere, X)

    checks = [
        ("identical → raw ≈ 1", same.raw, abs(same.raw - 1) < 1e-4),
        ("time-reversed → pattern ≈ 1", rev.components["pattern"], rev.components["pattern"] > 0.999),
        ("time-reversed → dynamics < 0", rev.components["dynamics"], rev.components["dynamics"] < 0),
        ("resampled to 5 s → shape measures > 0.9", shape_min, shape_min > 0.9),
        ("region noise → |raw| < 0.35", noise.raw, abs(noise.raw) < 0.35),
        ("closer child → change confidence > 0.95", p_closer, p_closer > 0.95),
        ("further child → change confidence < 0.05", p_reverse, p_reverse < 0.05),
        ("noise outside focus → focus raw ≈ 1", focused.raw, focused.raw > 0.999),
        ("noise outside focus → whole raw < 0.9", unfocused.raw, unfocused.raw < 0.9),
    ]
    for name, value, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name:<42} {value:+.4f}")
    prof = change_profile(parc.to_rois(X))
    print(f"\nChange per second (region level): {np.round(prof['step_norm'], 4)}")
    top = np.argsort(prof["per_column"])[::-1][:5]
    print("Regions that change most over time:", ", ".join(parc.display(i) for i in top))
    assert all(ok for _, _, ok in checks), "comparison self-test failed"
    return parc


def brain_functions(parc=None):
    """The brain functions you can focus on: what each does and which areas it covers."""
    parc = parc or Parcellation(areas_csv=CFG.brain_areas_csv)
    rows = []
    for function in parc.functions:
        about = BRAIN_FUNCTIONS.get(function, ("(your own group from the areas table)", []))[0]
        idx = parc.select(functions=[function])
        names = sorted({parc.table.iloc[i]["name"] for i in idx})
        rows.append({"function": function, "about": about, "regions": len(idx), "areas": "; ".join(names)})
    return pd.DataFrame(rows).set_index("function")


def brain_areas(function=None, parc=None):
    """Every region (or those of one function): atlas name, plain-English name, functions and size."""
    parc = parc or Parcellation(areas_csv=CFG.brain_areas_csv)
    t = parc.table
    if function is not None:
        t = t.iloc[parc.select(functions=[function])]
    return t.assign(functions=t["functions"].apply(", ".join))


WHISPERX_SPEC = "whisperx==3.8.6"  # same version tribev2's `uvx whisperx` call resolves; runs with torch 2.8

# The worker runs inside WhisperX's own uvx environment (it needs torch 2.8; TRIBE pins torch < 2.7),
# loads the Whisper and alignment models once, and serves one JSON request per line.
WHISPERX_WORKER_SRC = r'''"""Persistent WhisperX worker: loads the Whisper and alignment models once, then serves requests.

Protocol: one JSON object per line on stdin, {"path": ..., "language": "en", "align_model": ...};
one JSON object per line on stdout, {"ok": true, "segments": [...]} or {"ok": false, "error": ...}.
Options mirror the `whisperx` command line that tribev2 runs, so the output matches it.
"""
import json
import sys

proto = sys.stdout
sys.stdout = sys.stderr  # library logs go to stderr; stdout carries only protocol lines

import numpy as np
import torch
import whisperx

model_name, device, compute_type, batch_size, threads = sys.argv[1:6]
batch_size, threads = int(batch_size), int(threads)
torch.set_num_threads(threads)

ASR_OPTIONS = {  # whisperx CLI defaults
    "beam_size": 5, "patience": 1.0, "length_penalty": 1.0,
    "temperatures": tuple(np.arange(0.0, 1.0 + 1e-6, 0.2)),
    "compression_ratio_threshold": 2.4, "log_prob_threshold": -1.0, "no_speech_threshold": 0.6,
    "condition_on_previous_text": False, "initial_prompt": None, "hotwords": None,
    "suppress_tokens": [-1], "suppress_numerals": False,
}
VAD_OPTIONS = {"chunk_size": 30, "vad_onset": 0.500, "vad_offset": 0.363}
_models = {}
_align = {}


def asr(language):
    if language not in _models:
        _models[language] = whisperx.load_model(
            model_name, device=device, compute_type=compute_type, language=language,
            asr_options=ASR_OPTIONS, vad_method="pyannote", vad_options=VAD_OPTIONS, threads=threads)
    return _models[language]


def aligner(language, align_model):
    key = (language, align_model)
    if key not in _align:
        _align[key] = whisperx.load_align_model(language, device, model_name=align_model)
    return _align[key]


def to_json(o):
    return o.item() if hasattr(o, "item") else str(o)


def handle(req):
    language, align_model = req.get("language", "en"), req.get("align_model")
    audio = whisperx.load_audio(req["path"])
    result = asr(language).transcribe(audio, batch_size=batch_size, chunk_size=VAD_OPTIONS["chunk_size"],
                                      print_progress=False, verbose=False)
    if not result["segments"]:
        return []
    model, meta = aligner(result.get("language", language), align_model)
    aligned = whisperx.align(result["segments"], model, meta, audio, device, interpolate_method="nearest",
                             return_char_alignments=False, print_progress=False)
    return aligned["segments"]


preload = sys.argv[6] if len(sys.argv) > 6 else ""
if preload:  # load both models before reporting ready, so the first request is fast too
    lang, _, align_model = preload.partition(":")
    asr(lang)
    aligner(lang, align_model or None)

proto.write(json.dumps({"ready": True}) + "\n")
proto.flush()
for line in sys.stdin:
    if not line.strip():
        continue
    try:
        out = {"ok": True, "segments": handle(json.loads(line))}
    except Exception as e:  # report and keep serving
        out = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    proto.write(json.dumps(out, default=to_json) + "\n")
    proto.flush()
'''


class WhisperXWorker:
    """Keeps one WhisperX process alive across calls, so its models load once (~45 s) instead of every call."""

    def __init__(self, model="small", compute_type="int8", batch_size=8, threads=4, folder="tribe_cache",
                 language="en", align_model="WAV2VEC2_ASR_LARGE_LV60K_960H", spec=WHISPERX_SPEC):
        self.model, self.compute_type, self.batch_size, self.threads = model, compute_type, batch_size, threads
        self.folder, self.language, self.align_model, self.spec = Path(folder), language, align_model, spec
        self.proc, self._log = None, None
        self.log_path = self.folder / "whisperx_worker.log"

    def start(self):
        import atexit
        import subprocess
        self.folder.mkdir(parents=True, exist_ok=True)
        script = self.folder / "whisperx_worker.py"
        script.write_text(WHISPERX_WORKER_SRC)
        env = {k: v for k, v in os.environ.items() if k not in ("MPLBACKEND", "VIRTUAL_ENV")}
        cmd = ["uvx", "--from", self.spec, "python", str(script), self.model, "cpu", self.compute_type,
               str(self.batch_size), str(self.threads), f"{self.language}:{self.align_model or ''}"]
        print("Starting the WhisperX worker (loads its models once, ~45 s)...")
        self._log = open(self.log_path, "w")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
                                     text=True, bufsize=1, env=env)
        if not self.proc.stdout.readline().startswith('{"ready"'):
            self.close()
            raise RuntimeError(f"WhisperX worker did not start; see {self.log_path}")
        atexit.register(self.close)

    def transcribe(self, wav_path, language="en", align_model=None):
        """Returns WhisperX's aligned segments (each with word timings) for one audio file."""
        if self.proc is None or self.proc.poll() is not None:
            self.start()
        self.proc.stdin.write(json.dumps({"path": str(wav_path), "language": language,
                                          "align_model": align_model}) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            self.close()
            raise RuntimeError(f"WhisperX worker exited; see {self.log_path}")
        out = json.loads(line)
        if not out["ok"]:
            raise RuntimeError(out["error"])
        return out["segments"]

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()
        self.proc = None
        if self._log is not None:
            self._log.close()
            self._log = None


def patch_whisperx_for_mac(model="small", compute_type="int8", batch_size=8, persistent=True, threads=4,
                           folder="tribe_cache"):
    """Makes TRIBE's WhisperX step run on a Mac CPU, and fast.

    tribev2's ExtractWordsFromAudio starts `uvx whisperx ... --model large-v3 --compute_type float16` for every
    text. CPUs reject float16, and reloading the models costs ~55 s per call. This swaps in:
    - `persistent=True`: one long-lived WhisperXWorker (~7 s per text after a one-time ~45 s start).
    - otherwise, or if the worker fails: the original one-process-per-call command with a CPU compute type.
    Both mirror the WhisperX command line, so the word table TRIBE gets is unchanged.
    """
    import subprocess
    import tempfile
    from tribev2 import eventstransforms

    language_codes = dict(english="en", french="fr", spanish="es", dutch="nl", chinese="zh")
    state = {"worker": None, "disabled": not persistent}

    def _cli_segments(wav_filename, code, device, ctype, align_model):
        with tempfile.TemporaryDirectory() as output_dir:
            cmd = ["uvx", "whisperx", str(wav_filename), "--model", model, "--language", code,
                   "--device", device, "--compute_type", ctype, "--batch_size", str(batch_size),
                   "--output_dir", output_dir, "--output_format", "json"]
            if align_model:
                cmd += ["--align_model", align_model]
            env = {k: v for k, v in os.environ.items() if k != "MPLBACKEND"}
            result = subprocess.run(cmd, capture_output=True, text=True, env=env)
            if result.returncode != 0:
                raise RuntimeError(f"whisperx failed:\n{result.stderr[-4000:]}")
            return json.loads((Path(output_dir) / f"{Path(wav_filename).stem}.json").read_text())["segments"]

    def _get_transcript_from_audio(wav_filename, language):
        if language not in language_codes:
            raise ValueError(f"Language {language} not supported")
        code = language_codes[language]
        align_model = "WAV2VEC2_ASR_LARGE_LV60K_960H" if language == "english" else None
        device = "cuda" if torch.cuda.is_available() else "cpu"
        segments = None
        if device == "cpu" and not state["disabled"]:
            try:
                if state["worker"] is None:
                    state["worker"] = WhisperXWorker(model, compute_type, batch_size, threads, folder,
                                                     code, align_model)
                segments = state["worker"].transcribe(wav_filename, code, align_model)
            except Exception as e:
                print(f"WhisperX worker failed ({e}); using one WhisperX process per call instead.")
                if state["worker"] is None or state["worker"].proc is None:
                    state["disabled"] = True  # it could not start: don't retry the slow start every call
        if segments is None:
            ctype = "float16" if device == "cuda" else compute_type
            segments = _cli_segments(wav_filename, code, device, ctype, align_model)

        words = []
        for i, segment in enumerate(segments):
            sentence = segment["text"].replace('"', "")
            for word in segment["words"]:
                if "start" not in word:
                    continue
                words.append({"text": word["word"].replace('"', ""), "start": word["start"],
                              "duration": word["end"] - word["start"], "sequence_id": i,
                              "sentence": sentence})
        return pd.DataFrame(words)

    eventstransforms.ExtractWordsFromAudio._get_transcript_from_audio = staticmethod(_get_transcript_from_audio)
    mode = "one persistent worker" if persistent else "one process per call"
    print(f"WhisperX patched for CPU: model={model}, compute_type={compute_type}, {mode}")
    return state

TRIBE_EXTRACTORS = ["text_feature", "audio_feature", "image_feature.image", "video_feature.image"]


class TribePredictor:
    """Text -> TRIBE v2 predicted brain response (seconds, 20484), cached on disk by text hash."""

    def __init__(self, cfg=CFG):
        self.cfg = cfg
        self.cache = Path(cfg.tribe_cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self._model = None

    @property
    def model(self):
        if self._model is None:
            self.whisperx = patch_whisperx_for_mac(
                self.cfg.whisper_model, self.cfg.whisper_compute_type, persistent=self.cfg.whisper_persistent,
                threads=self.cfg.whisper_threads, folder=self.cache)
            from tribev2.demo_utils import TribeModel
            print("Loading TRIBE v2 (first run downloads ~1 GB, plus Llama-3.2-3B)...")
            # The released config was made for a CUDA training box:
            # - it pins every feature extractor (Llama-3.2-3B, Wav2Vec-BERT, ...) to "cuda", which fails on a Mac;
            # - it loads data with 20 worker processes, which on macOS each re-import torch on every prediction.
            overrides = {f"data.{name}.device": self.cfg.tribe_device for name in TRIBE_EXTRACTORS}
            overrides["data.num_workers"] = self.cfg.tribe_num_workers
            self._model = TribeModel.from_pretrained(
                "facebook/tribev2", cache_folder=self.cache / "model", device=self.cfg.tribe_device,
                config_update=overrides)
        return self._model

    @staticmethod
    def key(text):
        return hashlib.sha1(text.strip().encode("utf-8")).hexdigest()[:16]

    def path(self, text):
        return self.cache / f"{self.key(text)}.npy"

    def __call__(self, text):
        out = self.path(text)
        if out.exists():
            return np.load(out)
        work = self.cache / self.key(text)
        work.mkdir(exist_ok=True)
        text_path = work / "text.txt"
        text_path.write_text(text.strip() + "\n")
        t0 = time.time()
        events = self.model.get_events_dataframe(text_path=text_path)
        preds, _segments = self.model.predict(events=events, verbose=False)
        preds = np.asarray(preds, dtype=np.float32)
        np.save(out, preds)
        (self.cache / f"{self.key(text)}.json").write_text(json.dumps(
            {"text": text, "shape": list(preds.shape), "seconds_to_predict": round(time.time() - t0, 1)}))
        print(f"  TRIBE: {preds.shape[0]} s response in {time.time() - t0:.0f} s")
        return preds


_qwen = {}


def load_qwen():
    """Loads CFG.model_name on CFG.qwen_device the first time it is needed. Returns (tokenizer, model)."""
    if "model" not in _qwen:
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        hf_token = os.getenv("HF_TOKEN")  # None uses the login from `hf auth login`
        # Newer transformers renamed torch_dtype -> dtype.
        _major, _minor = (int(x) for x in transformers.__version__.split(".")[:2])
        dtype_kwarg = "dtype" if (_major, _minor) >= (4, 56) else "torch_dtype"
        model_dtype = torch.float16 if CFG.qwen_device == "cuda" else torch.float32

        print(f"Loading model: {CFG.model_name} on {CFG.qwen_device}...")
        tokenizer = AutoTokenizer.from_pretrained(CFG.model_name, token=hf_token)
        model = AutoModelForCausalLM.from_pretrained(CFG.model_name, token=hf_token, **{dtype_kwarg: model_dtype})
        model.to(CFG.qwen_device).eval()
        print("Model successfully loaded and ready for inference!")
        _qwen.update(tokenizer=tokenizer, model=model)
    return _qwen["tokenizer"], _qwen["model"]


def unload_qwen():
    """Frees Qwen (~2 GB in fp32 on CPU). The next generate_variants call loads it again (~1.5 s when cached)."""
    if _qwen:
        import gc

        _qwen.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


SYSTEM_PROMPT = (
    "You rewrite short, emotionally charged prompts. "
    "Reply with exactly two sentences and nothing else: no quotes, no numbering, no explanations."
)

# One worked example helps a 0.5B model a lot.
FEW_SHOT = [
    {"role": "user", "content": "Keep the same emotion but change the wording and imagery.\nOriginal: The kettle clicks off and the kitchen goes quiet."},
    {"role": "assistant", "content": "The kettle sighs to a stop and the whole kitchen holds its breath. Steam curls upward like a question nobody wants to answer."},
]

_PREFIX = re.compile(r"^\s*(?:\d+[.)]|[-*•]|variation\s*\d*\s*:|rewrite\s*:|output\s*:)\s*", re.I)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")

seen_prompts = set()  # normalized texts already generated, so no prompt is graded twice


def normalize(text):
    """Key used for de-duplication: lowercase, letters/digits/spaces only."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", text.lower())).strip()


def mutation_settings(confidence):
    """Maps the seed prompt's grade to a temperature and an instruction:
    low grade -> hotter and "shift the emotion" (explore), high grade -> cooler and "keep it" (refine)."""
    confidence = min(max(confidence, 0.0), 1.0)
    temperature = CFG.temp_max - (CFG.temp_max - CFG.temp_min) * confidence
    if confidence < CFG.explore_below:
        instruction = "Shift it to a clearly different emotion, with new wording and imagery."
    else:
        instruction = "Keep the same emotion but change the wording and imagery."
    return temperature, instruction


def clean_variant(response):
    """Strips list markers and quotes, keeps the first two sentences. Returns None if unusable."""
    lines = [l for l in response.strip().splitlines() if l.strip()]
    if not lines:
        return None
    text = _PREFIX.sub("", " ".join(lines)).strip().strip('"\'“”‘’ ')
    text = " ".join(_SENTENCE_SPLIT.split(text)[:2]).strip()
    text = re.sub(r"\s+", " ", text)
    if not (15 <= len(text) <= 300) or not re.search(r"[A-Za-z]", text):
        return None
    return text


@torch.inference_mode()
def generate_variants(prompt_in, num_response):
    """Generates up to `num_response` new two-sentence variations of prompt_in = [seed prompt, grade].

    One `generate` call samples several independent outputs, and each output is one variation (no JSON).
    Returns a list of new strings, with anything seen before dropped.
    """
    print("Generating Variants...")
    tokenizer, model = load_qwen()
    seed_prompt = prompt_in[0]
    confidence = prompt_in[1]
    temperature, instruction = mutation_settings(confidence)

    # Format using chat template
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *FEW_SHOT,
        {"role": "user", "content": f"{instruction}\nOriginal: {seed_prompt}"},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    # Tokenize inputs and move to the model's device
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    # Generate text
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=CFG.max_new_tokens,
        temperature=temperature,
        top_p=0.95,
        do_sample=True,
        num_return_sequences=num_response + CFG.oversample,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )

    # Extract and decode only the newly generated tokens
    generated_ids = generated_ids[:, model_inputs.input_ids.shape[1]:]
    responses = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)

    new_prompts = []
    for response in responses:
        variant = clean_variant(response)
        if variant is None or normalize(variant) in seen_prompts:  # drops copies of the seed and repeats
            continue
        seen_prompts.add(normalize(variant))
        new_prompts.append(variant)
        if len(new_prompts) == num_response:
            break

    print(f"  T={temperature:.2f} | kept {len(new_prompts)}/{len(responses)} samples")
    print("Done Generating Variants...")
    return new_prompts
