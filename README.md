# Tribe V2 Demo Demo

CART 498 final project. A text is rewritten in a loop until a brain-encoding
model (TRIBE v2) predicts a response close to the one the original text creates.
The website is a single local page served by Flask.

## Folder map

    app.py                Flask server: serves the page, starts the loop, reports progress
    tribe_loop.py         THE FILE TO EDIT: switches, brain areas, and the loop
    tribe_v3.py           Grader, TRIBE v2 predictor and Qwen generator, copied from
                          Tribe_Brain_to_text_prompt_routing_v3.ipynb (sections 1-6)
    templates/index.html  The page
    static/style.css      The styling
    requirements.txt      Python packages for the demo (Flask only)
    requirements-tribe.txt  Pinned packages for TRIBE v2, Qwen and the notebook
    setup_mac.sh          Builds the environment for the real parts on a Mac

## Run it (Windows PowerShell)

    python -m venv venv
    venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python app.py

Then open http://127.0.0.1:5000 in a browser. With only Flask installed,
set `USE_TRIBE = False` and `USE_LLM = False` at the top of `tribe_loop.py`
to run on demo data; with them on, a run stops with "No module named
'torch'". The venv folder is created on each computer and is not part of
the repository.

## Turning on TRIBE v2 and the language model

The real parts live in `tribe_v3.py`, copied from the routing v3 notebook:
- `BrainGrader` grades each text against the reference's brain response.
- `TribePredictor` runs TRIBE v2 and caches every prediction on disk.
- `generate_variants` writes new texts with Qwen2.5-0.5B-Instruct.

`tribe_loop.py` calls them when its switches are on.

1. Build the environment (Mac, needs Homebrew and git):

       bash setup_mac.sh

   It installs uv and ffmpeg, creates a Python 3.12 venv at
   `~/.venvs/tribe-evo`, installs `requirements-tribe.txt` into it, and adds
   the "Python (tribe-evo)" kernel for the notebook. The notebook uses the
   same venv. On Windows, the same packages are in `requirements-tribe.txt`,
   but that setup hasn't been tried.
2. TRIBE v2 uses Llama 3.2, which needs a Hugging Face account. Request access
   to `meta-llama/Llama-3.2-3B` on huggingface.co, then log in:

       ~/.venvs/tribe-evo/bin/hf auth login

   The first run downloads about 22 GB of models. Every run needs internet,
   because each text is turned into speech with Google Text-to-Speech and then
   transcribed. On a Mac it runs on the CPU, at about 10 to 40 s per new text
   depending on free memory. A CUDA GPU is used automatically when there is
   one.
3. Set `USE_TRIBE = True` and `USE_LLM = True` at the top of `tribe_loop.py`.
   Try each switch alone first.
4. Start the app and open http://127.0.0.1:5001, then press "Start analyzing":

       MallocLargeCache=0 ~/.venvs/tribe-evo/bin/flask --app app run --port 5001

   - Port 5001 is used because macOS's AirPlay Receiver holds port 5000.
   - Qwen is unloaded after each generation's rewrites. `MallocLargeCache=0`
     (macOS only, undocumented) makes macOS give those ~2 GB back; without
     it, about 1.3 GB stays reserved in the process. Measured on an M4, it
     doesn't slow TRIBE or Qwen.
   The first run is slow:
   - the WhisperX worker starts (about 45 s);
   - TRIBE loads;
   - the reference, 8 neutral sentences and 4 seed texts are predicted, about
     10 minutes in all.

   After that, each generation takes about 5 minutes.

How a run works:
- The reference's predicted response is the goal.
- The first generation is the 4 seed texts in `tribe_v3.base_prompt_seeds`.
- Each later generation keeps the 3 best texts and adds Qwen rewrites of each.
  A low-scoring parent is rewritten toward a different emotion; a high-scoring
  one keeps its emotion with new wording.
- The score is the BrainGrader's calibrated grade over the focus areas.
  0 means as close to the goal as a neutral sentence; 1 means identical to it.
  The grade is the plain mean of four measures:
  - pattern;
  - second-by-second trajectory;
  - how the response changes over time;
  - change size.

Choices to confirm as a team:
- `FOCUS_FUNCTIONS` sets which brain areas the grade looks at, by function.
  It is now emotion, semantic memory and language. The area-to-function table
  is written to `brain_areas.csv` on the first TRIBE run; edit its `functions`
  column to regroup areas. Delete the file to rebuild it from
  `tribe_v3.BRAIN_FUNCTIONS`.
- `N_CANDIDATES` and `MAX_GENERATIONS`: every new text is a full TRIBE run.
- Files a run writes:
  - `runs/goal.npy`: the goal response (seconds × 20,484 vertices);
  - `runs/target.csv`: its time-averaged value in each focus region;
  - `cache/tribe/`: every TRIBE prediction, so no text is predicted twice.
- Video references go through the same model but haven't been tried on a Mac
  CPU yet.
