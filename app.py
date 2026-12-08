import threading
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

import tribe_loop

app = Flask(__name__)

UPLOADS = Path(app.root_path) / "uploads"
UPLOADS.mkdir(exist_ok=True)

# The state of the current run. The page reads it through /status.
job = {
    "state": "idle",  # idle, running, done, stopped, error
    "generation": 0,
    "max_generations": tribe_loop.MAX_GENERATIONS,
    "history": [],
    "final_text": "",
    "error": "",
}
stop_requested = threading.Event()


def run_job(reference):
    try:
        for update in tribe_loop.run_loop(reference):
            job["history"].append(update)
            job["generation"] = update["generation"]
            if stop_requested.is_set():
                job["state"] = "stopped"
                break
        else:
            job["state"] = "done"

        everything = [c for gen in job["history"] for c in gen["candidates"]]
        if everything:
            job["final_text"] = max(everything, key=lambda c: c["score"])["text"]
    except Exception as error:
        app.logger.exception("The loop failed")
        job["state"] = "error"
        job["error"] = str(error)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/start", methods=["POST"])
def start():
    if job["state"] == "running":
        return jsonify(error="A run is already in progress."), 409

    video = request.files.get("video")
    if video and video.filename:
        path = UPLOADS / secure_filename(video.filename)
        video.save(path)
        reference = {"kind": "video", "path": str(path)}
    else:
        text = request.form.get("text", "").strip()
        if not text:
            return jsonify(error="Write a reference text first."), 400
        reference = {"kind": "text", "text": text}

    stop_requested.clear()
    job.update(state="running", generation=0, history=[], final_text="", error="")
    threading.Thread(target=run_job, args=(reference,), daemon=True).start()
    # IMG_CALL add function call for img
    return jsonify(ok=True)


@app.route("/status")
def status():
    return jsonify(job)


@app.route("/stop", methods=["POST"])
def stop():
    stop_requested.set()
    return jsonify(ok=True)


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
