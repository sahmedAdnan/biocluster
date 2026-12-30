"""
app/core.py
-----------
The app's pipeline logic, free of any user interface.

The desktop window (app/main.py) and the local web app (web/server.py) both
call these functions, so the same folder and settings produce the same result
in either one. Nothing here may import Qt or Flask: progress and cancellation
arrive as plain callables.

    run_pipeline()        scan -> extract (or load cache) -> reduce -> cluster
                          -> metrics -> 2-D projection
    annotate()            zero-shot species naming + uncertainty tiers
    annotation_summary()  per-cluster tiers, reference images and accuracy
                          against ground truth, derived from annotate()'s table
    write_run_history()   the persistent run log both apps read
"""

import glob
import os
from functools import lru_cache

import numpy as np
import torch
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, normalized_mutual_info_score,
                             silhouette_score)

from biocluster.annotation.annotator import run_annotation
from biocluster.annotation.name_check import TreeOfLife, apply_changes, check_names
from biocluster.annotation.species_list import describe, read_species_list
from biocluster.annotation.taxonomy import parse_taxonomy_from_names
from biocluster.app import feature_cache
from biocluster.clustering.methods import run_clustering
from biocluster.data.dataset import load_imagefolder
from biocluster.evaluation.metrics import hungarian_accuracy
from biocluster.models.extractors import build_extractor
from biocluster.reduction.reduction import reduce_features
from biocluster.utils.io import set_seed

# ---------------------------------------------------------------------------
# Persistent run history: every completed run is appended here so settings and
# results are never lost when the app closes. Lives in the user's home so it
# survives app rebuilds/reinstalls.
# ---------------------------------------------------------------------------
_HISTORY_DIR = os.path.join(os.path.expanduser("~"), "BioCluster")
_HISTORY_CSV = os.path.join(_HISTORY_DIR, "run_history.csv")
_HISTORY_COLUMNS = [
    "timestamp", "dataset", "n_images", "n_clusters", "noise_pct",
    "model", "device", "labeled", "batch_size", "num_workers",
    "reduction", "reduction_params", "clustering", "clustering_params", "seed",
    "ARI", "NMI", "Hungarian", "Silhouette", "Calinski_Harabasz", "Davies_Bouldin",
    "folder",
]


# ---------------------------------------------------------------------------
# Model registry: one entry per item in the Model dropdown.
#   pretrained : identifier handed to build_extractor
#   arch       : open_clip architecture name. Required when `pretrained` is a
#                bare weight tag ('openai') rather than an 'hf-hub:' URI. The
#                BioCLIP checkpoints carry their architecture in the URI, plain
#                CLIP does not and fails to load without this.
#   has_text   : model has a text encoder, so the annotation step can run.
#                DINOv2 and DINOv3 are vision-only.
#   dim        : embedding size, checked when embeddings are imported.
# ---------------------------------------------------------------------------
_MODEL_SPECS = {
    "bioclip2.5": {"pretrained": "hf-hub:imageomics/bioclip-2.5-vith14",  "has_text": True,  "dim": 1024},
    "bioclip2":   {"pretrained": "hf-hub:imageomics/bioclip-2",           "has_text": True,  "dim": 768},
    "bioclip":    {"pretrained": "hf-hub:imageomics/bioclip",             "has_text": True,  "dim": 512},
    "clip":       {"pretrained": "openai", "arch": "ViT-L-14",            "has_text": True,  "dim": 768},
    "dinov2":     {"pretrained": "vit_large_patch14_dinov2.lvd142m",      "has_text": False, "dim": 1024},
    "dinov3":     {"pretrained": "vit_huge_plus_patch16_dinov3.lvd1689m", "has_text": False, "dim": 1280},
}

# Display names, in dropdown order. Shared so both apps list the same models.
MODEL_LABELS = [
    ("bioclip2.5", "BioCLIP 2.5 Huge (ViT-H/14)"),
    ("bioclip2",   "BioCLIP2"),
    ("bioclip",    "BioCLIP (Original)"),
    ("clip",       "CLIP (ViT-L/14)"),
    ("dinov2",     "DINOv2 (ViT-L/14)"),
    ("dinov3",     "DINOv3 (ViT-H+/16)"),
]


def model_has_text(key: str) -> bool:
    """True when the model can encode text, i.e. annotation is available."""
    return bool(_MODEL_SPECS.get(key, {}).get("has_text", False))


def build_model_config(key: str, batch_size: int, num_workers: int,
                       device: str, global_pool: str = None,
                       img_size: int = None) -> dict:
    """Assemble the config['model'] block for a dropdown key.

    Single source of truth: the pipeline and annotation paths both call this,
    so a model added here cannot work in one and fail in the other."""
    spec = _MODEL_SPECS.get(key) or _MODEL_SPECS["bioclip"]
    block = {
        "name": key,
        "pretrained": spec["pretrained"],
        "batch_size": batch_size,
        "num_workers": num_workers,
        "device": device,
        "normalize_embeddings": True,
    }
    if spec.get("arch"):
        block["arch"] = spec["arch"]
    # timm-only knobs; absent means "use the checkpoint's own default".
    # Guarded on the model family: the BioCLIP/CLIP path goes through open_clip,
    # which accepts neither, so passing them there would be silently misleading.
    if model_is_timm(key):
        if global_pool:
            block["global_pool"] = global_pool
        if img_size:
            block["img_size"] = int(img_size)
    return {"model": block}


def model_is_timm(key: str) -> bool:
    """True for the DINO family, loaded through timm and therefore able to
    accept the global_pool / img_size overrides."""
    return key in ("dinov2", "dinov3")


def extraction_opts(key: str, global_pool: str = None, img_size: int = None) -> dict:
    """Model settings that change the EMBEDDINGS, not just the speed. Fed into
    the cache fingerprint so a pooling change can never be served a stale
    entry."""
    if not model_is_timm(key):
        return {}
    return {"global_pool": global_pool or "", "img_size": img_size or ""}


def scan_folder(folder: str, has_labels: bool):
    """Return (image_paths, labels, class_names) in the order used by the cache key."""
    if has_labels:
        try:
            extensions = ["jpg", "jpeg", "png", "webp"]
            image_paths, true_labels, class_names = load_imagefolder(folder, extensions)
            return image_paths, np.array(true_labels), class_names
        except Exception as e:
            raise ValueError(f"Could not load labels. Ensure your folder has subfolders representing classes. Error: {str(e)}")
    extensions = ('*.jpg', '*.jpeg', '*.png', '*.webp')
    image_paths = []
    for ext in extensions:
        image_paths.extend(glob.glob(os.path.join(folder, '**', ext), recursive=True))
    return sorted(image_paths), None, None


def import_embeddings(npz_path: str, folder: str, model: str, global_pool: str = None) -> dict:
    """Add an external embedding file to the cache for `folder`."""
    scans = []
    for labelled in (True, False):
        try:
            scans.append(scan_folder(folder, labelled))
        except ValueError:
            pass
    return feature_cache.import_npz(
        npz_path, model, scans, opts=extraction_opts(model, global_pool),
        expected_dim=_MODEL_SPECS.get(model, {}).get("dim"), known_models=tuple(_MODEL_SPECS),
        meta={"folder": folder, "global_pool": global_pool or "default", "img_size": "native"})


def _run_identity(row: dict):
    """Identity of a run for dedup: full config + seed. Params are normalised
    (sorted keys) so ordering never causes a false mismatch. Two runs with the
    same identity are deterministic replicas → keep only the latest."""
    import json

    def norm(s):
        try:
            return json.dumps(json.loads(s or "{}"), sort_keys=True)
        except Exception:
            return str(s or "")

    fields = ("dataset", "model", "device", "labeled",
              "reduction", "reduction_params", "clustering", "clustering_params")
    return tuple(
        norm(row.get(f, "")) if f.endswith("_params") else str(row.get(f, ""))
        for f in fields
    ) + (str(row.get("seed", "")),)


def write_run_history(row: dict, path: str = _HISTORY_CSV) -> str:
    """Record one run's config+metrics. If a run with the same identity
    (config + seed) already exists it is UPDATED in place (dedup); otherwise a
    new row is appended. Writes atomically (temp file + replace) so a failure
    can never corrupt the log, and falls back to a plain append if the existing
    file can't be read (never truncates data it couldn't load). Module-level so
    it is unit-testable without a running GUI."""
    import csv
    import tempfile
    os.makedirs(os.path.dirname(path), exist_ok=True)
    newrow = {c: row.get(c, "") for c in _HISTORY_COLUMNS}

    # Try to read the existing log so we can dedup. A read failure must NOT
    # cause data loss, so in that case we fall back to a safe append.
    existing = []
    read_ok = True
    if os.path.exists(path) and os.path.getsize(path) > 0:
        try:
            with open(path, newline="", encoding="utf-8") as f:
                existing = list(csv.DictReader(f))
        except Exception:
            read_ok = False

    if not read_ok:
        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=_HISTORY_COLUMNS, extrasaction="ignore")
            writer.writerow(newrow)
        return path

    ident = _run_identity(newrow)
    replaced = False
    for i, r in enumerate(existing):
        if _run_identity(r) == ident:
            existing[i] = newrow           # deterministic replica -> update
            replaced = True
            break
    if not replaced:
        existing.append(newrow)

    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=_HISTORY_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            for r in existing:
                writer.writerow({c: r.get(c, "") for c in _HISTORY_COLUMNS})
        os.replace(tmp, path)              # atomic swap
    except Exception:
        try:
            os.remove(tmp)
        except Exception:
            pass
        raise
    return path


def history_row(result, folder, model, device, has_labels, batch_size,
                num_workers, reduction, reduction_params, clustering,
                clustering_params) -> dict:
    """The run-history row for a finished pipeline result."""
    import datetime
    import json
    metrics = result.get("metrics", {}) or {}
    cluster_ids = np.asarray(result["cluster_ids"])
    n_clusters = len(set(result["cluster_ids"])) - (1 if -1 in result["cluster_ids"] else 0)
    noise_pct = round(float((cluster_ids == -1).mean()) * 100, 2)
    rp = dict(reduction_params or {})
    cp = dict(clustering_params or {})
    seed = rp.get("random_state", cp.get("random_state", ""))
    return {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "dataset": os.path.basename(folder or ""),
        "folder": folder or "",
        "n_images": len(result["image_paths"]),
        "n_clusters": n_clusters,
        "noise_pct": noise_pct,
        "model": model,
        "device": device,
        "labeled": has_labels,
        # Recorded because they perturb the embeddings at float level
        # even though they do not change the computation.
        "batch_size": batch_size,
        "num_workers": num_workers,
        "reduction": reduction,
        "reduction_params": json.dumps({k: v for k, v in rp.items() if k != "random_state"}),
        "clustering": clustering,
        "clustering_params": json.dumps({k: v for k, v in cp.items() if k != "random_state"}),
        "seed": seed,
        "ARI": metrics.get("ARI", ""),
        "NMI": metrics.get("NMI", ""),
        "Hungarian": metrics.get("Hungarian Accuracy", ""),
        "Silhouette": metrics.get("Silhouette Score", ""),
        "Calinski_Harabasz": metrics.get("Calinski-Harabasz", ""),
        "Davies_Bouldin": metrics.get("Davies-Bouldin", ""),
    }


def _noop_progress(pct, msg):
    pass


def _never_cancelled():
    return False


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def run_pipeline(folder, has_labels, model, reduction_method, reduction_params,
                 clustering_method, clustering_params, device, batch_size,
                 num_workers, global_pool=None, img_size=None,
                 shared_extractor=None, progress=None, cancelled=None,
                 on_extractor=None):
    """Run one clustering pipeline over an image folder.

    Args:
        progress:         callable(percent, message), called at each stage.
        cancelled:        callable() -> bool, polled between stages and batches.
        shared_extractor: an already-loaded model for `model` + `device` to
                          reuse instead of loading a new one.
        on_extractor:     callable(extractor), called as soon as a model is
                          built or reused, so the caller can keep it for the
                          next run even if this one is then cancelled.

    Returns:
        The result dict, or None if cancelled. Raises on error.
    """
    progress = progress or _noop_progress
    cancelled = cancelled or _never_cancelled
    extractor = None   # kept alive and reused by the annotation step

    # Reproducibility: seed Python/NumPy/PyTorch(+CUDA) and force
    # deterministic kernels BEFORE any extraction, so the same settings
    # + seed reproduce the same score (feature extraction included).
    seed = reduction_params.get("random_state",
                                clustering_params.get("random_state", 42))
    set_seed(seed)
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass

    # ALWAYS rescan the folder. There used to be an in-memory cache
    # keyed on (folder, model, has_labels) that skipped this entirely,
    # so adding or deleting images in an already-run folder was
    # invisible until the app restarted -- it silently reported results
    # for the previous file list. Scanning is a directory listing and
    # costs milliseconds; the on-disk cache below fingerprints the file
    # list (path + size + mtime), so a genuinely unchanged folder still
    # skips extraction while any change correctly invalidates it.
    progress(10, "Scanning folder...")

    image_paths, true_labels, class_names = scan_folder(folder, has_labels)

    if not image_paths:
        raise ValueError("No images found in the selected folder.")

    if cancelled():
        return None

    # Disk cache: extraction depends only on (model, file list), so
    # a folder already extracted with this model never needs the GPU
    # again -- across restarts, and regardless of batch size.
    cache_fp = feature_cache.fingerprint(
        model, image_paths,
        opts=extraction_opts(model, global_pool, img_size))
    from_disk_cache = False
    hit = feature_cache.load(cache_fp)
    if hit is not None:
        features, cached_labels, _, cached_classes = hit
        if has_labels and true_labels is None and cached_labels:
            true_labels = np.array(cached_labels)
        if class_names is None and cached_classes:
            class_names = list(cached_classes)
        progress(48, f"Loaded cached features ({features.shape[0]} images) "
                     f"— skipping extraction")
        from_disk_cache = True

    else:
        # Cache miss -- load the model and extract for real.
        # Reuse an already-loaded model when the caller passes one
        # in (same model + device); otherwise build it once here.
        if shared_extractor is not None:
            progress(20, f"Reusing loaded {model} model...")
            extractor = shared_extractor
            # The extractor reads its run settings from itself, and they
            # were fixed when it was built. Without this a reused model
            # silently kept the first run's batch size, while the cache
            # index and run history recorded the new one.
            extractor.batch_size = batch_size
            extractor.num_workers = num_workers
        else:
            progress(20, f"Loading {model} model...")
            config = build_model_config(
                model, batch_size, num_workers, device,
                global_pool=global_pool, img_size=img_size)
            extractor = build_extractor(config)
        # Expose the (built or reused) model so the caller can cache it.
        if on_extractor:
            on_extractor(extractor)

        progress(22, f"Extracting features using {model}...")

        def _extract_progress(done, total):
            pct = 22 + int(26 * done / total)
            progress(pct, f"Extracting features... batch {done}/{total}")

        features = extractor.extract(image_paths,
                                     progress_fn=_extract_progress,
                                     cancelled_fn=cancelled)
        if features is None:
            return None

        feature_cache.save(
            cache_fp, features, true_labels, image_paths, class_names,
            meta={"model": model,
                  "folder": folder,
                  "global_pool": global_pool or "default",
                  "img_size": img_size or "native",
                  # Not part of the cache key, but recorded so an entry
                  # can be traced back to how it was produced.
                  "batch_size": batch_size,
                  "num_workers": num_workers,
                  "device": device,
                  "cublas_workspace_config":
                      os.environ.get("CUBLAS_WORKSPACE_CONFIG", ""),
                  "n_images": int(features.shape[0])})

        # Release transient GPU memory (activations/buffers) after
        # extraction. The model weights stay resident for reuse; this
        # just prevents the allocator from holding fragmented blocks
        # that would otherwise spill to slow shared memory next run.
        try:
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    if cancelled():
        return None

    progress(50, f"Reducing features using {reduction_method}...")

    red_config = {
        "reduction": {
            "method": reduction_method,
            **reduction_params
        }
    }
    seed = reduction_params.get("random_state", 42)
    reduced_features, _ = reduce_features(features, red_config, random_state=seed)

    if cancelled():
        return None

    progress(70, f"Clustering using {clustering_method}...")

    # Capture HDBSCAN membership probabilities so the annotation step can
    # use them as the spatial uncertainty signal (parity with the full
    # pipeline). Other methods have no membership probability -> None,
    # and annotation falls back to silhouette.
    probabilities = None
    if clustering_method == "hdbscan":
        cluster_ids, probabilities = run_clustering(
            clustering_method, reduced_features,
            clustering_params, return_probabilities=True)
    else:
        cluster_ids = run_clustering(
            clustering_method, reduced_features, clustering_params)

    progress(85, "Calculating Evaluation Metrics...")

    metrics = {}
    valid_mask = cluster_ids != -1

    if has_labels:
        metrics['type'] = 'external'
        if valid_mask.sum() > 0:
            t = true_labels[valid_mask]
            c = cluster_ids[valid_mask]
            metrics['ARI'] = adjusted_rand_score(t, c)
            metrics['NMI'] = normalized_mutual_info_score(t, c)
            acc, _ = hungarian_accuracy(t, c)
            metrics['Hungarian Accuracy'] = acc
        else:
            metrics['ARI'] = "N/A"
            metrics['NMI'] = "N/A"
            metrics['Hungarian Accuracy'] = "N/A"
    else:
        metrics['type'] = 'internal'
        if valid_mask.sum() > 1 and len(np.unique(cluster_ids[valid_mask])) > 1:
            metrics['Silhouette Score'] = silhouette_score(reduced_features[valid_mask], cluster_ids[valid_mask])
            metrics['Calinski-Harabasz'] = calinski_harabasz_score(reduced_features[valid_mask], cluster_ids[valid_mask])
            metrics['Davies-Bouldin'] = davies_bouldin_score(reduced_features[valid_mask], cluster_ids[valid_mask])
        else:
            metrics['Silhouette Score'] = "N/A (Needs >1 cluster)"
            metrics['Calinski-Harabasz'] = "N/A (Needs >1 cluster)"
            metrics['Davies-Bouldin'] = "N/A (Needs >1 cluster)"

    progress(90, "Generating 2D Projection for Visualization...")

    # Always generate a strict 2D projection for the visualization
    if reduced_features.shape[1] > 2:
        viz_config = {
            "reduction": {
                "method": "umap",
                "n_components": 2,
                "n_neighbors": 15,
                "min_dist": 0.1,
                "metric": "cosine"
            }
        }
        viz_features, _ = reduce_features(reduced_features, viz_config, random_state=seed)
    elif reduced_features.shape[1] == 1:
        viz_features = np.column_stack((reduced_features[:, 0], np.zeros(len(reduced_features))))
    else:
        viz_features = reduced_features

    progress(100, "Pipeline complete!")

    return {
        "image_paths": image_paths,
        "features":    features,
        "viz_features": viz_features,
        "cluster_ids": cluster_ids,
        "probabilities": probabilities,
        "metrics": metrics,
        "extractor": extractor,               # None if features were cached
        "extractor_model": model,
        "class_names": class_names if has_labels else None,
        "true_labels": true_labels if has_labels else None,
        "from_cache": from_disk_cache,
    }


# ---------------------------------------------------------------------------
# Annotation
# ---------------------------------------------------------------------------
@lru_cache(maxsize=2)
def _species_list(path, changed, size):
    return read_species_list(path)      # a big Excel list takes some seconds


def open_species_list(path):
    """(taxonomy table, text for the user) of a species list. Raises ValueError
    with a clear text when the file holds no species names."""
    st = os.stat(path)
    table, info = _species_list(str(path), st.st_mtime, st.st_size)
    return table, describe(table, info)


def species_table(candidate_source, taxonomy_csv=None, folder_class_names=None):
    """The candidate species, from the user's list or from the folder names."""
    if candidate_source == "csv":
        return open_species_list(taxonomy_csv)[0]
    return parse_taxonomy_from_names(list(folder_class_names or []))


def check_species_names(candidate_source, model, taxonomy_csv=None,
                        folder_class_names=None, progress=None):
    """Compare the candidate names with the Tree of Life and GBIF. Nothing is
    changed here: what the user agrees to goes to annotate(name_changes=...)."""
    progress = progress or (lambda *a: None)
    table = species_table(candidate_source, taxonomy_csv, folder_class_names)
    progress(5, "Loading the Tree of Life names (about 90 MB the first time)...")
    return check_names(table, TreeOfLife.load(model), progress=progress)


def annotate(features, cluster_ids, image_paths, candidate_source, model,
             device, batch_size, weights, review_threshold, human_threshold,
             taxonomy_csv=None, folder_class_names=None, probabilities=None,
             extractor=None, progress=None, on_extractor=None, name_changes=None):
    """Zero-shot annotation of an already-clustered result.

    Encodes the candidate species as text, matches cluster centroids, computes
    the four uncertainty signals and confidence tiers. Returns the annotations
    DataFrame (one row per image). Raises on error.

    name_changes: label -> parts the user agreed to in the name check. Only the
    text for the model changes, the labels in the result stay the user's own.
    """
    progress = progress or _noop_progress

    # 1. Candidate species list + taxonomy table
    progress(10, "Building candidate list...")
    taxonomy_table = species_table(candidate_source, taxonomy_csv, folder_class_names)
    taxonomy_table = apply_changes(taxonomy_table, name_changes)
    species = list(taxonomy_table)
    if not species:
        raise ValueError("No candidate species found for annotation.")

    # 2. Text encoder (BioCLIP). Reuse the model already loaded by the
    #    pipeline run if available; otherwise load it (HF-cached on disk).
    if extractor is not None:
        progress(45, "Reusing loaded model...")
    else:
        progress(30, "Loading text encoder...")
        config = build_model_config(model, batch_size, 0, device)
        extractor = build_extractor(config)
        if on_extractor:
            on_extractor(extractor)

    # 3. One sentence per species, order down to the common name. A part that
    #    is not known for a species is left out (see taxonomy.species_prompt).
    progress(55, f"Encoding {len(species)} species...")
    text_embs = extractor.encode_text(
        species, prompt_templates=None,
        taxonomy_table=taxonomy_table)

    # 4. Annotate clusters + 4 uncertainty signals + tiers.
    #    IMPORTANT: original (un-reduced) features: text matching only
    #    works in the full CLIP embedding space.
    progress(80, "Matching clusters + uncertainty signals...")
    ann_config = {"annotation": {"uncertainty": {
        "review_threshold": review_threshold,
        "human_threshold": human_threshold,
        "weights": weights,
    }}}
    df = run_annotation(
        features, cluster_ids, text_embs, species,
        taxonomy_table, ann_config,
        probabilities=probabilities, image_paths=image_paths)

    progress(100, "Annotation complete")
    return df


TIER_ORDER = {"human_required": 0, "review": 1, "auto_accept": 2}


def annotation_summary(df, result):
    """Everything the review screens derive from an annotation table.

    Returns a dict with:
        candidates      sorted species names offered for relabelling
        cluster_tier    cluster id (str) -> worst per-image tier
        ref_map         species -> dataset image paths (labelled folders only)
        img_correct     file path -> AI label matches the true class
        overall_acc     per-image annotation accuracy, or None
        overall_acc_n   (correct, total) images
        cluster_acc     cluster-naming accuracy, or None
        cluster_acc_n   (correct, total) clusters
    """
    # Candidate species for the relabel dropdowns.
    cands = set()
    for c in ("ai_annotation", "ai_second_choice"):
        if c in df.columns:
            cands.update(str(x) for x in df[c].dropna().unique()
                         if str(x) and str(x).lower() != "nan")

    # Worst per-image tier for each cluster (drives the filter + ordering).
    cluster_tier = {}
    for cid, grp in df.groupby("cluster_id"):
        if int(cid) == -1:
            continue
        worst = min((str(t) for t in grp["confidence_tier"]),
                    key=lambda t: TIER_ORDER.get(t, 3))
        cluster_tier[str(int(cid))] = worst

    # Reference images per species (dataset folders), keyed by the same
    # class name the annotator uses as ai_annotation.
    ref_map = {}
    tl = result.get("true_labels")
    cn = result.get("class_names")
    if tl is not None and cn is not None:
        ip = result["image_paths"]
        for i, l in enumerate(tl):
            ref_map.setdefault(str(cn[int(l)]), []).append(ip[i])

    # Annotation accuracy vs ground truth (only when folders are labeled).
    # Correct = the AI-annotated species matches the image's true class.
    img_correct = {}
    overall_acc = cluster_acc = None
    overall_acc_n = cluster_acc_n = (0, 0)
    if tl is not None and cn is not None:
        from collections import Counter as _Ctr

        def _nrm(s):
            return str(s).lower().replace("_", " ").strip()
        ip = result["image_paths"]
        true_of = {str(ip[i]): _nrm(cn[int(tl[i])]) for i in range(len(tl))}
        # Per-image accuracy: AI species == that image's true class.
        correct = total = 0
        for _, r in df.iterrows():
            p = str(r["file_path"])
            ai = str(r["ai_annotation"])
            if not ai or int(r["cluster_id"]) == -1 or p not in true_of:
                continue
            ok = (_nrm(ai) == true_of[p])
            img_correct[p] = ok
            correct += int(ok)
            total += 1
        overall_acc = (correct / total) if total else None
        overall_acc_n = (correct, total)
        # Cluster-naming accuracy: a cluster is correct if its AI label
        # matches the majority TRUE class of its images.
        c_ok = c_tot = 0
        for cid, grp in df[df["cluster_id"] != -1].groupby("cluster_id"):
            truths = [true_of[str(p)] for p in grp["file_path"] if str(p) in true_of]
            if not truths:
                continue
            ai = _nrm(str(grp["ai_annotation"].iloc[0]))
            maj = _Ctr(truths).most_common(1)[0][0]
            c_ok += int(ai == maj)
            c_tot += 1
        cluster_acc = (c_ok / c_tot) if c_tot else None
        cluster_acc_n = (c_ok, c_tot)

    return {
        "candidates": sorted(cands),
        "cluster_tier": cluster_tier,
        "ref_map": ref_map,
        "img_correct": img_correct,
        "overall_acc": overall_acc,
        "overall_acc_n": overall_acc_n,
        "cluster_acc": cluster_acc,
        "cluster_acc_n": cluster_acc_n,
    }


def autosave_path(folder) -> str:
    """Per-dataset file that review corrections are autosaved to."""
    import hashlib
    key = str(folder or "dataset")
    h = hashlib.md5(key.encode("utf-8")).hexdigest()[:12]
    return os.path.join(os.path.expanduser("~"), "BioCluster", f"autosave_{h}.json")
