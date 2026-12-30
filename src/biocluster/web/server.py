"""
web/server.py
-------------
Bio Cluster in the browser: the desktop app's features as a local web app.

    biocluster-web                          # opens http://127.0.0.1:8765
    python -m biocluster.web --port 9000 --no-browser

The pipeline, annotation, accuracy and run-history logic all come from
biocluster.app.core, the code the desktop app runs, so the same folder and
settings give the same result in either app. This module only adds the HTTP
layer: a background job runner with progress, thumbnails and a folder browser.
The page itself is static/index.html + app.js + app.css, with no build step.

Security
--------
The server reads your disk, so it is built for one user on one machine:
  * it listens on 127.0.0.1 only, never on the network;
  * requests whose Host header is not localhost are refused, which blocks
    DNS-rebinding attacks from other web pages;
  * every /api call must carry an X-BioCluster header, which a page from
    another site cannot add without a CORS preflight this server never grants;
  * /img serves only images that belong to the current result.
"""
import argparse
import csv
import gc
import io
import json
import logging
import os
import string
import threading
import time
import traceback
import webbrowser
from collections import Counter, OrderedDict

import numpy as np
import torch
from flask import Flask, Response, abort, jsonify, request, send_file, send_from_directory

from biocluster.app import core

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
REPORT_DIR = os.path.join(core._HISTORY_DIR, "reports")
GBIF_CACHE = os.path.join(core._HISTORY_DIR, "gbif_cache")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")

app = Flask(__name__, static_folder=STATIC, static_url_path="/static")

# ---------------------------------------------------------------------------
# Hyperparameter controls, mirroring the desktop sidebar (main.py
# _update_reduction_params / _update_cluster_params): same keys, defaults,
# ranges and hints, in the same order. `type` drives server-side coercion, so
# a value typed in the browser reaches the pipeline as the same Python type the
# desktop's spin box would give -- JSON cannot tell 1.0 from 1, and the run
# history compares parameters by their JSON text.
# ---------------------------------------------------------------------------
def _int(key, default, lo, hi, hint):
    return {"key": key, "type": "int", "default": default, "min": lo, "max": hi, "hint": hint}


def _float(key, default, lo, hi, step, hint):
    return {"key": key, "type": "float", "default": default, "min": lo, "max": hi,
            "step": step, "hint": hint}


def _choice(key, options, hint, default=None):
    return {"key": key, "type": "choice", "default": default or options[0], "options": options,
            "hint": hint}


_H_UMAP_NC = ("Number of dimensions UMAP projects to. Use 2 for the clearest "
              "visualization; higher can help clustering accuracy but adds "
              "noise and cannot be plotted directly.")
_H_UMAP_NN = ("How many neighbours UMAP balances. Higher preserves global "
              "structure and gives broader clusters; lower emphasises local "
              "detail and can fragment groups into many small clusters.")
_H_MIN_DIST = ("Minimum spacing between points in the projection. Higher "
               "spreads points out evenly; lower packs them into tight, dense "
               "clumps, which usually makes clusters easier to separate.")
_H_METRIC = ("Distance measure for similarity. 'cosine' suits normalized "
             "embeddings (recommended for BioCLIP/DINO); 'euclidean' and "
             "'manhattan' also factor in vector magnitude.")
_H_NCLUST = ("The number of clusters to create. Set it to how many groups "
             "(e.g. species) you expect. Too few merges distinct groups "
             "together; too many splits a single group apart.")


def _umap_params(n_components, min_dist):
    return [_int("n_components", n_components, 2, 768, _H_UMAP_NC),
            _int("n_neighbors", 15, 2, 200, _H_UMAP_NN),
            _float("min_dist", min_dist, 0.0, 1.0, 0.05, _H_MIN_DIST),
            _choice("metric", ["cosine", "euclidean", "manhattan"], _H_METRIC)]


REDUCTION_PARAMS = {
    "pca": [_int("n_components", 50, 2, 768,
                 "Final number of dimensions after PCA. Higher retains more "
                 "variance and detail; lower compresses harder and may drop "
                 "fine structure the clustering needs.")],
    "umap": _umap_params(20, 0.15),
    "pca+umap": [_int("pca_components", 100, 2, 768,
                      "PCA dimensions kept before UMAP. Higher preserves more "
                      "information but is slower and keeps more noise; lower "
                      "denoises and speeds up the following UMAP step.")] + _umap_params(50, 0.1),
    "none": [],
}

CLUSTERING_PARAMS = {
    "kmeans": [_int("n_clusters", 20, 2, 1000, _H_NCLUST),
               _int("n_init", 50, 1, 200,
                    "Number of random restarts. Higher gives more stable, "
                    "repeatable results but is slower; lower is faster but may "
                    "settle on a poorer clustering."),
               _int("max_iter", 300, 10, 2000,
                    "Maximum refinement steps per restart. Higher lets the "
                    "clustering fully converge; too low can stop before the "
                    "cluster centres settle.")],
    "dbscan": [_float("eps", 0.5, 0.01, 10.0, 0.1,
                      "Neighbourhood radius. Larger merges points into fewer, bigger "
                      "clusters; smaller creates more clusters and labels more "
                      "points as noise (outliers)."),
               _int("min_samples", 5, 1, 100,
                    "Points required to form a dense core. Higher is stricter and "
                    "marks more points as noise; lower is looser and rejects "
                    "fewer points.")],
    "hdbscan": [_int("min_cluster_size", 4, 2, 100,
                     "Smallest allowed cluster size. Higher merges small groups "
                     "into fewer, larger clusters; lower keeps small clusters but "
                     "labels more points as noise."),
                _int("min_samples", 3, 1, 100,
                     "How conservative the clustering is. Higher marks more points "
                     "as noise and produces tighter cores; lower keeps more points "
                     "and looser clusters."),
                _choice("cluster_selection_method", ["eom", "leaf"],
                        "How clusters are pulled from the hierarchy. 'eom' (excess of "
                        "mass) gives fewer, larger clusters; 'leaf' gives finer, more "
                        "numerous clusters (default).",
                        default="leaf")],
    "spectral": [_int("n_clusters", 20, 2, 1000, _H_NCLUST),
                 _int("n_neighbors", 15, 2, 200,
                      "Neighbours used to build the similarity graph. Higher "
                      "connects more points for smoother clusters; lower risks a "
                      "disconnected graph that fragments the data.")],
    "agglomerative": [_int("n_clusters", 20, 2, 1000, _H_NCLUST),
                      _choice("linkage", ["ward", "complete", "average", "single"],
                              "How the distance between clusters is measured when merging. "
                              "'ward' gives compact, balanced clusters (recommended); "
                              "'single' can chain points into long, stringy clusters.")],
    "gmm": [_int("n_clusters", 20, 2, 1000, _H_NCLUST),
            _choice("covariance_type", ["full", "tied", "diag", "spherical"],
                    "The shape each cluster is allowed to take. 'full' fits "
                    "arbitrary ellipses (most flexible, slower); 'diag'/'spherical' "
                    "use simpler shapes that are faster but less flexible."),
            _int("max_iter", 200, 10, 2000,
                 "Maximum EM fitting iterations. Higher gives the model more "
                 "room to converge; too low can stop before the fit stabilises.")],
}


def _coerce(schema, values):
    """Typed, clamped parameters in schema order, as the desktop collects them.
    Floats are rounded to 2 places because QDoubleSpinBox keeps 2 decimals."""
    out = {}
    for p in schema:
        v = values.get(p["key"], p["default"])
        if p["type"] == "int":
            v = min(max(int(round(float(v))), p["min"]), p["max"])
        elif p["type"] == "float":
            v = round(min(max(float(v), p["min"]), p["max"]), 2)
        elif v not in p["options"]:
            v = p["default"]
        out[p["key"]] = v
    return out


# ---------------------------------------------------------------------------
# State: one user, one result at a time, one background job at a time
# ---------------------------------------------------------------------------
class _Job:
    def __init__(self, kind):
        self.kind = kind
        self.status = "running"          # running | done | error | cancelled
        self.progress = 0
        self.message = "Starting..."
        self.error = None
        self.trace = None
        self.cancel = threading.Event()
        self.started = time.time()
        self.finished = None

    def update(self, pct, msg):
        self.progress = int(pct)
        self.message = str(msg)

    def finish(self, status, message=None):
        self.status = status
        if message:
            self.message = message
        self.finished = time.time()

    def fail(self, exc):
        self.error = str(exc) or exc.__class__.__name__
        self.trace = traceback.format_exc()
        print(self.trace)
        self.finish("error", "Error")

    def as_dict(self):
        return {"kind": self.kind, "status": self.status, "progress": self.progress,
                "message": self.message, "error": self.error, "trace": self.trace,
                "elapsed": round((self.finished or time.time()) - self.started, 1)}


class _State:
    def __init__(self):
        self.lock = threading.Lock()
        self.job = None
        self.result = None           # core.run_pipeline() output
        self.settings = None         # the settings that produced `result`
        self.token = 0               # bumps per result, so image URLs never go stale
        self.extractor = None        # one loaded model, reused while unchanged
        self.extractor_key = None    # (model, device)
        self.annotation = None       # core.annotate() DataFrame
        self.summary = None          # core.annotation_summary()
        self.ann_settings = None
        self.report_path = None
        self.name_check = None       # core.check_species_names() output


S = _State()
_PLOTLY_JS = None


def _release_model():
    """Drop the cached model and hand its memory back before another loads."""
    S.extractor = None
    S.extractor_key = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _start_job(kind, target, *args):
    with S.lock:
        if S.job is not None and S.job.status == "running":
            return None
        job = S.job = _Job(kind)
    threading.Thread(target=target, args=(job, *args), daemon=True).start()
    return job


def _num(v):
    """JSON-safe number: numpy scalars to Python, NaN to None."""
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        v = float(v)
        return None if v != v else v
    return v


# ---------------------------------------------------------------------------
# Request guard and headers
# ---------------------------------------------------------------------------
@app.before_request
def _guard():
    host = (request.host or "").rsplit(":", 1)[0]
    if host not in ("127.0.0.1", "localhost"):
        abort(403)
    if request.path.startswith("/api/") and request.headers.get("X-BioCluster") != "1":
        abort(403)


@app.after_request
def _headers(resp):
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    if request.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


@app.errorhandler(Exception)
def _api_error(e):
    from werkzeug.exceptions import HTTPException
    if isinstance(e, HTTPException):
        return e
    traceback.print_exc()
    return jsonify(error=str(e), trace=traceback.format_exc()), 500


def _bad(msg, code=400):
    return jsonify(error=msg), code


# ---------------------------------------------------------------------------
# Page and assets
# ---------------------------------------------------------------------------
@app.get("/")
def index():
    return send_from_directory(STATIC, "index.html")


@app.get("/vendor/plotly.min.js")
def plotly_js():
    # Served from the installed plotly package, so charts work fully offline.
    global _PLOTLY_JS
    if _PLOTLY_JS is None:
        from plotly.offline import get_plotlyjs
        _PLOTLY_JS = get_plotlyjs()
    return Response(_PLOTLY_JS, mimetype="application/javascript",
                    headers={"Cache-Control": "max-age=86400"})


# ---------------------------------------------------------------------------
# System info and folder browser
# ---------------------------------------------------------------------------
@app.get("/api/system")
def system():
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    devices = ([{"value": "cuda", "label": f"GPU ({gpu})"}, {"value": "cpu", "label": "CPU"}]
               if gpu else [{"value": "cpu", "label": "CPU (No GPU Detected)"}])
    return jsonify(
        gpu=gpu, devices=devices, default_batch=64 if gpu else 16,
        models=[{"key": k, "label": label, "has_text": core.model_has_text(k),
                 "timm": core.model_is_timm(k)} for k, label in core.MODEL_LABELS],
        reduction=REDUCTION_PARAMS, clustering=CLUSTERING_PARAMS,
        history_dir=core._HISTORY_DIR,
        job=S.job.as_dict() if S.job else None,
        has_result=S.result is not None)


def _recent_folders(limit=6):
    rows = _read_history()
    seen, out = set(), []
    for r in reversed(rows):
        f = r.get("folder") or ""
        if f and f not in seen and os.path.isdir(f):
            seen.add(f)
            out.append({"name": os.path.basename(f.rstrip("\\/")) or f, "path": f})
        if len(out) >= limit:
            break
    return out


@app.get("/api/browse")
def browse():
    path = request.args.get("path") or ""
    file_ext = {"csv": (".csv", ".tsv", ".txt", ".xlsx"), "npz": ".npz"}.get(request.args.get("files"))
    if not path:
        if os.name == "nt":
            roots = [f"{d}:\\" for d in string.ascii_uppercase if os.path.exists(f"{d}:\\")]
        else:
            roots = ["/"]
        return jsonify(path="", parent=None, dirs=[{"name": r, "path": r} for r in roots],
                       files=[], n_images=0, recent=_recent_folders())
    path = os.path.abspath(path)
    if not os.path.isdir(path):
        return _bad("That folder does not exist.", 404)
    dirs, files, n_images = [], [], 0
    try:
        with os.scandir(path) as it:
            for e in it:
                if e.name.startswith((".", "$")):
                    continue
                try:
                    if e.is_dir():
                        dirs.append({"name": e.name, "path": e.path})
                    elif e.name.lower().endswith(IMAGE_EXTS):
                        n_images += 1
                    elif file_ext and e.name.lower().endswith(file_ext):
                        files.append({"name": e.name, "path": e.path})
                except OSError:
                    continue
    except PermissionError:
        return _bad("Windows denied access to that folder.", 403)
    dirs.sort(key=lambda d: d["name"].lower())
    files.sort(key=lambda d: d["name"].lower())
    parent = os.path.dirname(path.rstrip("\\/"))
    if not parent or os.path.abspath(parent) == path:
        parent = ""                    # a drive root goes back to the drive list
    elif os.name == "nt" and len(parent) == 2 and parent[1] == ":":
        parent += "\\"
    return jsonify(path=path, parent=parent, dirs=dirs, files=files,
                   n_images=n_images, recent=[])


def _desktop_folder(folder):
    """Spell a folder as the desktop folder picker does (D:/a/b); the cache key
    and the autosave file are built from this string."""
    folder = os.path.abspath(folder)
    return folder.replace("\\", "/") if os.name == "nt" else folder


@app.post("/api/import-embeddings")
def import_embeddings():
    p = request.get_json(force=True) or {}
    folder = (p.get("folder") or "").strip()
    npz = (p.get("npz") or "").strip()
    model = p.get("model")
    if not folder or not os.path.isdir(folder):
        return _bad("Choose an image folder first.")
    if not npz.lower().endswith(".npz") or not os.path.isfile(npz):
        return _bad("Choose an .npz embedding file.")
    if model not in {k for k, _ in core.MODEL_LABELS}:
        return _bad("Unknown model.")
    pool = (p.get("pool") or None) if core.model_is_timm(model) else None
    if _start_job("import", _import_job, npz, _desktop_folder(folder), model, pool) is None:
        return _bad("Another job is still running.", 409)
    return jsonify(ok=True)


def _import_job(job, npz, folder, model, pool):
    job.update(0, "Importing embeddings: checking every image in the folder...")
    try:
        info = core.import_embeddings(npz, folder, model, global_pool=pool)
    except ValueError as e:
        job.error = str(e)
        job.finish("error", "Import failed")
        return
    except Exception as e:
        job.fail(e)
        return
    note = " They were normalised to unit length." if info["normalized"] else ""
    job.finish("done", f"{info['n_images']:,} embeddings imported. Run pipeline now uses them "
                       f"for this folder and skips extraction.{note}")


# ---------------------------------------------------------------------------
# Jobs: pipeline, annotation, web report
# ---------------------------------------------------------------------------
@app.get("/api/job")
def job_status():
    return jsonify(job=S.job.as_dict() if S.job else None, token=S.token)


@app.post("/api/cancel")
def cancel():
    if S.job is not None and S.job.status == "running":
        S.job.cancel.set()
        S.job.message = "Cancelling..."
    return jsonify(ok=True)


@app.post("/api/run")
def run():
    p = request.get_json(force=True) or {}
    folder = (p.get("folder") or "").strip()
    if not folder or not os.path.isdir(folder):
        return _bad("Choose an image folder first.")
    folder = _desktop_folder(folder)
    models = {k for k, _ in core.MODEL_LABELS}
    if p.get("model") not in models:
        return _bad("Unknown model.")
    if p.get("reduction") not in REDUCTION_PARAMS or p.get("clustering") not in CLUSTERING_PARAMS:
        return _bad("Unknown reduction or clustering method.")
    seed = int(p.get("seed", 42))
    settings = {
        "folder": folder,
        "has_labels": bool(p.get("has_labels")),
        "model": p["model"],
        "pool": (p.get("pool") or "") if core.model_is_timm(p["model"]) else "",
        "reduction": p["reduction"],
        "reduction_params": _coerce(REDUCTION_PARAMS[p["reduction"]], p.get("reduction_params") or {}),
        "clustering": p["clustering"],
        "clustering_params": _coerce(CLUSTERING_PARAMS[p["clustering"]], p.get("clustering_params") or {}),
        "device": p.get("device") if p.get("device") in ("cuda", "cpu") else "cpu",
        "batch_size": min(max(int(p.get("batch_size", 64)), 1), 1024),
        "num_workers": min(max(int(p.get("num_workers", 0)), 0), 64),
        "seed": min(max(seed, 0), 999999),
    }
    settings["reduction_params"]["random_state"] = settings["seed"]
    settings["clustering_params"]["random_state"] = settings["seed"]
    if _start_job("pipeline", _pipeline_job, settings) is None:
        return _bad("Another job is still running.", 409)
    return jsonify(ok=True)


def _pipeline_job(job, s):
    try:
        key = (s["model"], s["device"])
        # Keep one model resident: reuse it when unchanged, free it first
        # when switching so the new one loads into clean memory.
        if S.extractor is not None and S.extractor_key != key:
            _release_model()
        shared = S.extractor if S.extractor_key == key else None

        def keep(extractor):
            S.extractor, S.extractor_key = extractor, key

        result = core.run_pipeline(
            s["folder"], s["has_labels"], s["model"],
            s["reduction"], dict(s["reduction_params"]),
            s["clustering"], dict(s["clustering_params"]),
            s["device"], s["batch_size"], s["num_workers"],
            global_pool=s["pool"] or None, shared_extractor=shared,
            progress=job.update, cancelled=job.cancel.is_set, on_extractor=keep)
        if result is None:
            job.finish("cancelled", "Cancelled.")
            return
        result.pop("extractor", None)    # the server's one reference is S.extractor
        with S.lock:
            S.result, S.settings = result, s
            S.token += 1
            S.annotation = S.summary = S.ann_settings = S.report_path = None
        try:
            core.write_run_history(core.history_row(
                result, s["folder"], s["model"], s["device"], s["has_labels"],
                s["batch_size"], s["num_workers"], s["reduction"], s["reduction_params"],
                s["clustering"], s["clustering_params"]))
        except Exception as e:
            print(f"[history] could not log run: {e}")
        job.finish("done", "Pipeline complete!")
    except Exception as e:
        job.fail(e)


@app.get("/api/result")
def result():
    r = S.result
    if r is None:
        return jsonify(result=None)
    ids = np.asarray(r["cluster_ids"]).astype(int)
    viz = np.asarray(r["viz_features"], dtype=float)
    paths = [str(p) for p in r["image_paths"]]
    tl, cn = r.get("true_labels"), r.get("class_names")
    sizes = Counter(ids.tolist())
    model = r["extractor_model"]
    return jsonify(result={
        "token": S.token,
        "settings": S.settings,
        "dataset": os.path.basename(S.settings["folder"].rstrip("\\/")),
        "model": model,
        "has_text": core.model_has_text(model),
        "from_cache": bool(r.get("from_cache")),
        "n_images": len(paths),
        "n_clusters": len([c for c in sizes if c != -1]),
        "n_noise": int(sizes.get(-1, 0)),
        "metrics": {k: _num(v) for k, v in r["metrics"].items()},
        "x": np.round(viz[:, 0], 5).tolist(),
        "y": np.round(viz[:, 1], 5).tolist(),
        "cluster": ids.tolist(),
        "paths": paths,
        "true": ([str(cn[int(t)]) for t in tl] if tl is not None and cn is not None else None),
        "class_names": [str(c) for c in cn] if cn is not None else None,
    })


def _candidates(p, r):
    """(source, species list, problem) of a request; problem is None when fine."""
    if p.get("source") == "csv":
        path = (p.get("taxonomy_csv") or "").strip()
        if not os.path.isfile(path):
            return "csv", None, ("Choose a species list (names, or with order, family, "
                                 "genus, species, common_name).")
        return "csv", path, None
    if r.get("class_names") is None:
        return "folder", None, ("Folder-label candidates need 'Folder has ground-truth labels' "
                                "to be on when the pipeline runs. Otherwise choose a taxonomy CSV.")
    return "folder", None, None


@app.get("/api/species-list")
def species_list():
    """What was understood of a list, shown as soon as the user picks it."""
    path = (request.args.get("path") or "").strip()
    if not os.path.isfile(path):
        return _bad("The file was not found.")
    try:
        return jsonify(text=core.open_species_list(path)[1])
    except ValueError as e:
        return _bad(str(e))


@app.route("/api/check-names", methods=["GET", "POST"])
def check_names():
    if request.method == "GET":
        return jsonify(check=S.name_check)
    if S.result is None:
        return _bad("Run the pipeline first.")
    source, path, problem = _candidates(request.get_json(force=True) or {}, S.result)
    if problem:
        return _bad(problem)
    if _start_job("names", _check_names_job, source, path) is None:
        return _bad("Another job is still running.", 409)
    return jsonify(ok=True)


def _check_names_job(job, source, path):
    try:
        r = S.result
        S.name_check = None
        S.name_check = core.check_species_names(
            source, r["extractor_model"], path,
            list(r["class_names"]) if source == "folder" else None, job.update)
        job.finish("done", "Names checked")
    except Exception as e:
        job.fail(e)


@app.post("/api/annotate")
def annotate():
    r = S.result
    if r is None:
        return _bad("Run the pipeline first.")
    if not core.model_has_text(r["extractor_model"]):
        return _bad("Annotation needs a model with a text encoder. DINOv2 and DINOv3 "
                    "are vision-only, so re-run with a BioCLIP or CLIP model.")
    p = request.get_json(force=True) or {}
    source, csv_path, problem = _candidates(p, r)
    if problem:
        return _bad(problem)
    w = p.get("weights") or {}
    weights = {k: round(min(max(float(w.get(k, d)), 0.0), 1.0), 2) for k, d in (
        ("text_margin", 0.35), ("membership_probability", 0.25),
        ("cluster_agreement", 0.25), ("taxonomic_consistency", 0.15))}
    if sum(weights.values()) <= 0:
        return _bad("At least one uncertainty weight must be greater than 0.")
    changes = p.get("name_changes")
    if not isinstance(changes, dict) or not all(isinstance(v, dict) for v in changes.values()):
        changes = {}
    a = {"source": source, "taxonomy_csv": csv_path, "name_changes": changes,
         "weights": weights,
         "review_threshold": round(min(max(float(p.get("review_threshold", 0.55)), 0), 1), 2),
         "human_threshold": round(min(max(float(p.get("human_threshold", 0.70)), 0), 1), 2)}
    if _start_job("annotate", _annotate_job, a) is None:
        return _bad("Another job is still running.", 409)
    return jsonify(ok=True)


def _annotate_job(job, a):
    try:
        r, s = S.result, S.settings
        # Text must come from the model that produced these image features:
        # another model's text lives in a different embedding space.
        model, device = r["extractor_model"], s["device"]
        key = (model, device)
        if S.extractor is not None and S.extractor_key != key:
            _release_model()
        reuse = S.extractor if S.extractor_key == key else None

        def keep(extractor):
            S.extractor, S.extractor_key = extractor, key

        df = core.annotate(
            r["features"], r["cluster_ids"], r["image_paths"], a["source"],
            model, device, s["batch_size"], a["weights"],
            a["review_threshold"], a["human_threshold"],
            taxonomy_csv=a["taxonomy_csv"],
            folder_class_names=list(r["class_names"]) if a["source"] == "folder" else None,
            probabilities=r.get("probabilities"), extractor=reuse,
            name_changes=a["name_changes"],
            progress=job.update, on_extractor=keep)
        summary = core.annotation_summary(df, r)
        with S.lock:
            S.annotation, S.summary, S.ann_settings = df, summary, a
            S.report_path = None
        job.finish("done", "Annotation complete")
    except Exception as e:
        job.fail(e)


@app.get("/api/annotation")
def annotation():
    df, r, sm = S.annotation, S.result, S.summary
    if df is None or r is None:
        return jsonify(annotation=None)
    pos = {str(p): i for i, p in enumerate(r["image_paths"])}

    def col(name, cast=float):
        if name not in df.columns:
            return None
        return [None if (isinstance(v, float) and v != v) else cast(v) for v in df[name].tolist()]

    def label(v):
        v = "" if v is None else str(v)
        return "" if v.lower() == "nan" else v

    correct = [sm["img_correct"].get(str(p)) for p in df["file_path"]]
    refs = {sp: [pos[str(p)] for p in paths[:3] if str(p) in pos]
            for sp, paths in sm["ref_map"].items()}
    tiers = Counter(str(t) for t in df["confidence_tier"])
    return jsonify(annotation={
        "token": S.token,
        "settings": S.ann_settings,
        "ai": [label(v) for v in df["ai_annotation"].tolist()],
        "ai2": [label(v) for v in df["ai_second_choice"].tolist()],
        "margin": col("margin"),
        "combined": col("combined_uncertainty"),
        "tier": [str(t) for t in df["confidence_tier"].tolist()],
        "S": col("semantic_uncertainty"),
        "P": col("spatial_uncertainty"),
        "A": col("cluster_agreement"),
        "T": col("taxonomic_consistency"),
        "correct": correct,
        "candidates": sm["candidates"],
        "cluster_tier": sm["cluster_tier"],
        "refs": refs,
        "counts": {k: int(tiers.get(k, 0)) for k in ("auto_accept", "review", "human_required")},
        "overall_acc": sm["overall_acc"], "overall_acc_n": list(sm["overall_acc_n"]),
        "cluster_acc": sm["cluster_acc"], "cluster_acc_n": list(sm["cluster_acc_n"]),
        "autosave_exists": os.path.exists(core.autosave_path(S.settings["folder"])),
    })


@app.route("/api/autosave", methods=["GET", "POST"])
def autosave():
    """Corrections autosave to the same per-dataset file the desktop uses, so
    work started in one app can be restored in the other."""
    if S.settings is None:
        return _bad("No dataset loaded.")
    path = core.autosave_path(S.settings["folder"])
    if request.method == "GET":
        if not os.path.exists(path):
            return jsonify(decisions=None)
        with open(path, encoding="utf-8") as f:
            return jsonify(decisions=json.load(f))
    dec = (request.get_json(force=True) or {}).get("decisions")
    if not isinstance(dec, dict):
        return _bad("Expected a decisions object.")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(dec, f)
    os.replace(tmp, path)
    return jsonify(ok=True)


@app.post("/api/report")
def report():
    if S.annotation is None:
        return _bad("Run annotation before generating the web report.")
    gbif = bool((request.get_json(force=True) or {}).get("gbif"))
    if _start_job("report", _report_job, gbif) is None:
        return _bad("Another job is still running.", 409)
    return jsonify(ok=True)


def _report_job(job, gbif):
    try:
        from biocluster.annotation.interactive_report import (displayed_species,
                                                              generate_interactive_report)
        df = S.annotation
        mode = "csv" if (S.ann_settings or {}).get("source") == "csv" else "local"
        ref_map = S.summary["ref_map"] or {}
        if gbif:
            from biocluster.annotation.gbif_media import collect_reference_urls
            names = displayed_species(df)
            if not names:
                raise ValueError("Annotation produced no species names, so there is "
                                 "nothing to fetch reference photographs for.")
            job.update(2, f"Fetching GBIF reference photographs for {len(names)} species...")

            def on_progress(done, total, name):
                job.update(int(80 * done / max(total, 1)), f"GBIF {done}/{total}   {name}")
                return not job.cancel.is_set()
            ref_map = collect_reference_urls(names, images_per_species=3,
                                             cache_dir=GBIF_CACHE, progress=on_progress)
            if job.cancel.is_set():
                job.finish("cancelled", "Cancelled.")
                return
            mode = "gbif"
        job.update(85, "Writing the review report...")
        os.makedirs(REPORT_DIR, exist_ok=True)
        dataset = os.path.basename(S.settings["folder"].rstrip("\\/"))
        path = os.path.join(REPORT_DIR,
                            f"review_{dataset}_{time.strftime('%Y%m%d_%H%M%S')}.html")
        generate_interactive_report(df, ref_map, path, config=None, candidate_mode=mode)
        S.report_path = path
        size = os.path.getsize(path) / 1e6
        job.finish("done", f"Report saved ({size:.1f} MB): {path}")
    except Exception as e:
        job.fail(e)


@app.get("/report")
def report_view():
    # Opened in a new tab, which cannot send the API header; it only ever
    # serves the one report this session generated.
    if not S.report_path or not os.path.exists(S.report_path):
        abort(404)
    return send_file(S.report_path, mimetype="text/html")


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------
_THUMBS = OrderedDict()
_THUMB_LOCK = threading.Lock()
_THUMB_MAX = 3000


@app.get("/img/<int:token>/<int:i>")
def image(token, i):
    r = S.result
    if r is None or token != S.token or not 0 <= i < len(r["image_paths"]):
        abort(404)
    path = str(r["image_paths"][i])
    size = min(max(int(request.args.get("s", 220)), 32), 2400)
    key = (token, i, size)
    with _THUMB_LOCK:
        data = _THUMBS.get(key)
        if data is not None:
            _THUMBS.move_to_end(key)
    if data is None:
        from PIL import Image, ImageOps
        try:
            with Image.open(path) as im:
                im = ImageOps.exif_transpose(im)
                im.thumbnail((size, size), Image.LANCZOS)    # downscale only
                if im.mode not in ("RGB", "L"):
                    im = im.convert("RGB")
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=85)
                data = buf.getvalue()
        except Exception:
            abort(404)
        if size <= 480:                       # cache thumbnails, not zooms
            with _THUMB_LOCK:
                _THUMBS[key] = data
                while len(_THUMBS) > _THUMB_MAX:
                    _THUMBS.popitem(last=False)
    return Response(data, mimetype="image/jpeg",
                    headers={"Cache-Control": "private, max-age=86400"})


# ---------------------------------------------------------------------------
# Run history (the CSV both apps share)
# ---------------------------------------------------------------------------
def _read_history():
    if not os.path.exists(core._HISTORY_CSV):
        return []
    try:
        with open(core._HISTORY_CSV, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except Exception as e:
        print(f"[history] read failed: {e}")
        return []


@app.get("/api/history")
def history():
    rows = _read_history()
    for i, r in enumerate(rows):
        r["_uid"] = i
        r["_config"] = "|".join(core._run_identity(r)[:-1])
    return jsonify(rows=rows, path=core._HISTORY_CSV)


@app.post("/api/history/delete")
def history_delete():
    uids = set((request.get_json(force=True) or {}).get("uids") or [])
    if not uids:
        return _bad("Select a run first.")
    rows = _read_history()
    remaining = [r for i, r in enumerate(rows) if i not in uids]
    with open(core._HISTORY_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=core._HISTORY_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in remaining:
            w.writerow({c: r.get(c, "") for c in core._HISTORY_COLUMNS})
    return jsonify(ok=True, deleted=len(rows) - len(remaining))


@app.post("/api/history/open")
def history_open():
    os.makedirs(core._HISTORY_DIR, exist_ok=True)
    if hasattr(os, "startfile"):
        os.startfile(core._HISTORY_DIR)
        return jsonify(ok=True)
    return jsonify(ok=False, path=core._HISTORY_DIR)


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(prog="biocluster-web",
                                 description="Bio Cluster in your browser (this computer only).")
    ap.add_argument("--port", type=int, default=8765, help="port to serve on (default 8765)")
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    args = ap.parse_args(argv)

    logging.getLogger("werkzeug").setLevel(logging.WARNING)   # no per-request lines
    url = f"http://127.0.0.1:{args.port}/"
    print(f"\n  Bio Cluster web app running at {url}\n  Press Ctrl+C to stop.\n")
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=args.port, threaded=True, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
