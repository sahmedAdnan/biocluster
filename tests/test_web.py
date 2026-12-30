"""The local web app: its request guard, parameter typing, and an end-to-end
run through the shared pipeline.

Offline like the rest of the suite: the end-to-end test builds a tiny labelled
image folder and stubs the extractor, and every file the run writes (feature
cache, run history) is redirected into tmp_path.
"""
import time

import numpy as np
import pytest

pytest.importorskip("flask", reason="the web app ships with the web extra")

from biocluster.app import core, feature_cache  # noqa: E402
from biocluster.web import server  # noqa: E402

API = {"X-BioCluster": "1"}


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(server, "S", server._State())
    server.app.config["TESTING"] = True
    return server.app.test_client()


def test_api_needs_the_custom_header(client):
    assert client.get("/api/job").status_code == 403
    assert client.get("/api/job", headers=API).status_code == 200


def test_a_foreign_host_is_refused(client):
    # DNS rebinding: another site resolving its own name to 127.0.0.1.
    r = client.get("/api/job", headers={**API, "Host": "evil.example:8765"})
    assert r.status_code == 403


def test_parameters_reach_the_pipeline_as_the_desktop_types():
    # JSON cannot tell 1.0 from 1, and the run history compares parameters by
    # their JSON text, so a float knob must arrive as a float.
    out = server._coerce(server.CLUSTERING_PARAMS["dbscan"], {"eps": 1, "min_samples": "7.0"})
    assert out == {"eps": 1.0, "min_samples": 7}
    assert isinstance(out["eps"], float) and isinstance(out["min_samples"], int)
    out = server._coerce(server.CLUSTERING_PARAMS["hdbscan"],
                         {"min_cluster_size": 10_000, "cluster_selection_method": "bogus"})
    assert out["min_cluster_size"] == 100            # clamped to the desktop's range
    assert out["cluster_selection_method"] == "leaf"  # unknown choice -> default


def test_history_row_matches_the_log_schema():
    result = {"cluster_ids": np.array([0, 0, 1, -1]), "image_paths": list("abcd"),
              "metrics": {"ARI": 0.5}}
    row = core.history_row(result, "D:/data/collection", "bioclip2", "cpu", True, 32, 0,
                           "pca", {"n_components": 50, "random_state": 7},
                           "kmeans", {"n_clusters": 2, "random_state": 7})
    assert set(row) <= set(core._HISTORY_COLUMNS)
    assert (row["dataset"], row["n_images"], row["n_clusters"], row["noise_pct"]) == ("collection", 4, 2, 25.0)
    assert row["seed"] == 7 and "random_state" not in row["reduction_params"]


def test_embeddings_import(client, monkeypatch, tmp_path):
    from biocluster.utils.io import save_features
    root = tmp_path / "images"
    for species, names in {"Genus alpha": ["a1.jpg", "a2.jpg"], "Genus beta": ["b1.jpg"]}.items():
        (root / species).mkdir(parents=True)
        for n in names:
            (root / species / n).write_bytes(n.encode())
    monkeypatch.setattr(feature_cache, "CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(feature_cache, "INDEX", str(tmp_path / "cache" / "index.json"))
    npz = tmp_path / "collection__bioclip2.5.npz"
    save_features(str(npz), np.eye(3, 1024, dtype=np.float32), [0, 0, 1],
                  ["/remote/Genus alpha/a1.jpg", "/remote/Genus alpha/a2.jpg", "/remote/Genus beta/b1.jpg"],
                  ["Genus alpha", "Genus beta"])

    listing = client.get(f"/api/browse?path={tmp_path}&files=npz", headers=API).get_json()
    assert [f["name"] for f in listing["files"]] == [npz.name]

    body = {"folder": str(root), "npz": str(npz), "model": "bioclip2.5"}
    assert client.post("/api/import-embeddings", headers=API, json=body).status_code == 200
    job = _wait_for_job(client)
    assert job["kind"] == "import" and job["status"] == "done", job
    assert job["message"].startswith("3 embeddings imported")
    paths, _, _ = core.scan_folder(server._desktop_folder(str(root)), True)
    assert feature_cache.load(feature_cache.fingerprint("bioclip2.5", paths)) is not None

    assert client.post("/api/import-embeddings", headers=API, json={**body, "model": "bioclip2"}).status_code == 200
    job = _wait_for_job(client)
    assert job["status"] == "error" and "bioclip2.5" in job["error"] and job["trace"] is None


def _wait_for_job(client, timeout=120):
    deadline = time.time() + timeout
    while True:
        job = client.get("/api/job", headers=API).get_json()["job"]
        if job["status"] != "running" or time.time() > deadline:
            return job
        time.sleep(0.1)


class _FakeExtractor:
    def __init__(self, feats):
        self.feats, self.batch_size, self.num_workers = feats, 8, 0

    def extract(self, image_paths, progress_fn=None, cancelled_fn=None):
        return self.feats[:len(image_paths)]


def test_a_run_end_to_end(client, monkeypatch, tmp_path, synthetic):
    from PIL import Image
    X, labels, n_classes = synthetic
    root = tmp_path / "images"
    for i, c in enumerate(labels):            # class folders, files in label order
        d = root / f"class_{c:02d}"
        d.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (24, 24), (i % 255, 80, 160)).save(d / f"img_{i:03d}.png")

    monkeypatch.setattr(feature_cache, "CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(feature_cache, "INDEX", str(tmp_path / "cache" / "index.json"))
    monkeypatch.setattr(core, "build_extractor", lambda config: _FakeExtractor(X))
    logged = []
    monkeypatch.setattr(core, "write_run_history", logged.append)

    r = client.post("/api/run", headers=API, json={
        "folder": str(root), "has_labels": True, "model": "bioclip",
        "reduction": "pca", "reduction_params": {"n_components": 2},
        "clustering": "kmeans", "clustering_params": {"n_clusters": n_classes},
        "device": "cpu", "batch_size": 8, "num_workers": 0, "seed": 0})
    assert r.status_code == 200, r.get_json()

    deadline = time.time() + 120
    while True:
        job = client.get("/api/job", headers=API).get_json()["job"]
        if job["status"] != "running" or time.time() > deadline:
            break
        time.sleep(0.2)
    assert job["status"] == "done", job.get("trace")

    res = client.get("/api/result", headers=API).get_json()["result"]
    assert res["n_images"] == len(labels)
    assert res["n_clusters"] == n_classes
    assert res["metrics"]["type"] == "external" and isinstance(res["metrics"]["ARI"], float)
    assert "/" in res["settings"]["folder"] and "\\" not in res["settings"]["folder"]
    assert len(logged) == 1 and logged[0]["n_clusters"] == n_classes

    img = client.get(f"/img/{res['token']}/0?s=64")
    assert img.status_code == 200 and img.mimetype == "image/jpeg"
    assert client.get(f"/img/{res['token']}/{len(labels)}").status_code == 404


def test_name_check_over_the_api(client, monkeypatch, tmp_path):
    from biocluster.annotation import name_check as nc
    tree = nc.TreeOfLife([[["Animalia", "Arthropoda", "Insecta", "Lepidoptera", "Geometridae",
                            "Biston", "betularia"], "Peppered Moth"]])
    monkeypatch.setattr(core.TreeOfLife, "load", classmethod(lambda cls, model: tree))
    assert client.post("/api/check-names", headers=API, json={}).status_code == 400   # no run yet
    server.S.result = {"extractor_model": "bioclip2.5", "class_names": ["biston_betularia"]}
    assert client.post("/api/check-names", headers=API, json={"source": "csv"}).status_code == 400
    assert client.post("/api/check-names", headers=API, json={"source": "folder"}).status_code == 200
    while server.S.job.status == "running":
        time.sleep(0.02)
    out = client.get("/api/check-names", headers=API).get_json()["check"]
    assert out["suggestions"][0]["label"] == "biston_betularia"
    assert out["suggestions"][0]["new"]["family"] == "Geometridae"


def test_a_species_list_is_read_when_it_is_picked(client, tmp_path):
    good, bad = tmp_path / "birds.csv", tmp_path / "hours.csv"
    good.write_text("category,English name,scientific name\nspecies,Common Ostrich,Struthio camelus\n"
                    "subspecies,,Struthio camelus camelus\n", encoding="utf-8")
    bad.write_text("Project,Hours\nThesis,3.7\n", encoding="utf-8")
    r = client.get("/api/species-list", headers=API, query_string={"path": str(good)})
    assert r.status_code == 200 and r.get_json()["text"].startswith("1 species read")
    r = client.get("/api/species-list", headers=API, query_string={"path": str(bad)})
    assert r.status_code == 400 and "No species names were found in hours.csv" in r.get_json()["error"]
    assert client.get("/api/species-list?path=nothing.csv", headers=API).status_code == 400
