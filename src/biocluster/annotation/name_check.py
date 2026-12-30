"""
Check a species list before the clusters are named.

A name that is misspelled or out of date gives the model the wrong text, and
then whole clusters get the wrong name. This module compares every name with

  1. the Tree of Life list the BioCLIP model was trained on, and
  2. GBIF, which knows the present name of an older one,

and returns suggestions. It never changes a name by itself: the user sees
"your name / Tree of Life / GBIF" and decides. The user's own label always
stays as it is; only the text given to the model changes.
"""

import difflib
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, Optional

import requests

from biocluster.annotation.taxonomy import (
    GBIF_MATCH_URL, TaxonomyTable, known_parts, readable_name)

# The name lists are published with the training data. Only the names are
# downloaded (about 90 MB, once), not the text embeddings (3 GB).
GBIF_SEARCH_URL = "https://api.gbif.org/v1/species/search"
GBIF_BACKBONE = "d7dddbf4-2cf0-4f39-9b2a-bb099caae36c"
NAMES_REPO = "imageomics/TreeOfLife-200M"
NAMES_FILE = {
    "bioclip2":   "embeddings/txt_emb_bioclip-2.json",
    "bioclip2.5": "embeddings/txt_emb_bioclip-2.5-vith14.json",
}
CLOSE_ENOUGH = 0.85      # 1.0 = the same spelling
MOST_LETTERS = 2         # a spelling mistake changes one or two letters
OTHER_NAME = "GBIF uses another name"
NOTE = ("GBIF is asked only about names that are not in the Tree of Life. Your own "
        "labels stay in the results; only the text given to the model changes.")
PARTS = ("order", "family", "genus", "species", "common_name")


def _key(name: str) -> str:
    """Capitals, hyphens and "'s" do not matter when names are compared:
    "Brewer_Blackbird" is "Brewer's blackbird"."""
    name = re.sub(r"['\u2019`](s\b)?", "", readable_name(name).lower())
    return " ".join(re.sub(r"[^\w]+", " ", name).split())


class TreeOfLife:
    """The names the model knows: find one by Latin name or by common name."""

    def __init__(self, rows: List[list]):
        self.latin, self.common = defaultdict(list), defaultdict(list)
        for ranks, common in rows:
            if ranks[5] and ranks[6]:
                self.latin[_key(f"{ranks[5]} {ranks[6]}")].append((ranks, common or ""))
                if common:
                    self.common[_key(common)].append((ranks, common))

    @classmethod
    def load(cls, model: str = "bioclip2.5", path: Optional[str] = None):
        if path is None:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(
                NAMES_REPO, NAMES_FILE.get(model, NAMES_FILE["bioclip2.5"]),
                repo_type="dataset")
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))


def _letters_apart(a: str, b: str) -> int:
    """How many letters differ between two spellings."""
    steps = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
    return sum(max(i2 - i1, j2 - j1) for kind, i1, i2, j1, j2 in steps if kind != "equal")


def _parts(hit) -> Dict[str, str]:
    ranks, common = hit
    return dict(zip(PARTS, (ranks[3], ranks[4], ranks[5], ranks[6], common)))


def _written(parts: Dict[str, str]) -> str:
    latin = f"{parts['genus']} {parts['species']}".strip()
    return f"{latin} ({parts['common_name']})" if parts["common_name"] else latin


def _main_group(hits) -> Callable:
    """Most names of a list belong to one order (moths) or one class (birds).
    Look there first, so "Cardinal" in a bird list is not a beetle."""
    for rank in (3, 2):
        name, n = Counter(h[0][rank] for h in hits).most_common(1)[0] if hits else ("", 0)
        if n >= 0.8 * len(hits) and n >= 3:
            return lambda hit: hit[0][rank] == name
    return lambda hit: True


def _get(url: str, params: dict) -> Optional[dict]:
    """One answer from GBIF, or None without internet."""
    try:
        r = requests.get(url, params=params, timeout=15)
        r.raise_for_status()
        return r.json()
    except (requests.exceptions.RequestException, ValueError):
        return None


def _ask_gbif_common(name: str) -> dict:
    """The species that GBIF lists under exactly this common name."""
    d = _get(GBIF_SEARCH_URL, {"q": name, "qField": "VERNACULAR", "rank": "SPECIES",
                               "datasetKey": GBIF_BACKBONE, "limit": 50})
    if d is None:
        return {"error": True}
    species = {r.get("species", "") for r in d.get("results", [])
               if any(_key(part) == _key(name) for v in r.get("vernacularNames", [])
                      for part in v.get("vernacularName", "").split("/"))}
    return {"species": sorted(species - {""})}


def _ask_gbif(name: str) -> dict:
    """The present name of one species, from its Latin name."""
    d = _get(GBIF_MATCH_URL, {"name": name})
    if d is None:
        return {"error": True}
    if d.get("matchType") not in ("EXACT", "FUZZY") or d.get("rank") != "SPECIES":
        return {}
    return {"name": d.get("species", ""), "older": d.get("status") == "SYNONYM",
            "spelling": d.get("matchType") == "FUZZY"}


def check_names(table: TaxonomyTable, tree: TreeOfLife, use_gbif: bool = True,
                progress: Optional[Callable] = None) -> dict:
    """
    Compare a species list with the Tree of Life and GBIF.

    Returns a dict:
        summary, note: the sentences shown above and below the table
        suggestions: one dict per name that could be written better, with
            label, yours, tree_of_life, gbif, why, sure (bool) and new
            (the parts to use when the user agrees)
        not_found:   names without any suggestion, with the reason
        n_ok:        names that are already as the model knows them
        gbif_failed: True when GBIF could not be reached
    """
    progress = progress or (lambda *a: None)
    suggestions, not_found, todo, n_ok = [], [], [], 0

    given = {label: dict(zip(PARTS, known_parts(label, entry)))
             for label, entry in table.items()}
    latin = {k: _key(f"{p['genus']} {p['species']}") for k, p in given.items()}
    common = {k: _key(p["common_name"]) for k, p in given.items()}
    hits = [h for k in table for h in
            (tree.latin.get(latin[k]) or tree.common.get(common[k] or latin[k], []))[:1]]
    fits = _main_group(hits)

    def suggest(label, new, why, sure, gbif=""):
        p = given[label]
        yours = f"{p['genus']} {p['species']}".strip()
        if p["common_name"]:
            yours = f"{yours} ({p['common_name']})" if yours else p["common_name"]
        suggestions.append({"label": label, "yours": yours or readable_name(label),
                            "tree_of_life": _written(new), "gbif": gbif,
                            "why": why, "sure": sure, "new": new})

    # 1. Names the model knows, by Latin name or by common name
    for label, p in given.items():
        found = [h for h in tree.latin.get(latin[label], []) if fits(h)]
        if found:
            new = _parts(found[0])
            # The user's own common name stays when there is one
            new["common_name"] = p["common_name"] or new["common_name"]
            if any(new[k] and not p[k] for k in PARTS):
                suggest(label, new, "missing parts filled in", True)
            else:
                n_ok += 1
            continue
        found = [h for h in tree.common.get(common[label] or latin[label], []) if fits(h)]
        kinds = sorted({f"{h[0][5]} {h[0][6]}" for h in found})
        if len(kinds) == 1:
            suggest(label, _parts(found[0]), "found by its common name", True)
        elif kinds:
            not_found.append({"label": label, "why":
                              "several species have this name: " + ", ".join(kinds[:4])})
        elif " - " in readable_name(label) or re.search(r"\b(spec|sp|spp)\b\.?", latin[label]):
            not_found.append({"label": label, "why": "not one single species"})
        elif latin[label] or common[label]:
            todo.append(label)
        else:
            not_found.append({"label": label, "why": "no species name"})

    # 2. Ask GBIF about the others
    progress(40, f"Asking GBIF about {len(todo)} names...")
    answers, failed = {}, False
    if use_gbif and todo:
        def ask(label):
            p = given[label]
            name = f"{p['genus']} {p['species']}".strip()
            a = _ask_gbif(name) if len(name.split()) >= 2 else {}
            return a or _ask_gbif_common(p["common_name"] or name)

        with ThreadPoolExecutor(6) as pool:
            answers = dict(zip(todo, pool.map(ask, todo)))
        failed = any(a.get("error") for a in answers.values())

    # 3. The closest spelling for what is left
    pools = {}

    def closest(q, names, which):
        if which not in pools:
            pools[which] = [k for k, v in names.items() if any(map(fits, v))]
        near = [k for k in pools[which] if abs(len(k) - len(q)) <= MOST_LETTERS]
        best = [k for k in difflib.get_close_matches(q, near, 3, CLOSE_ENOUGH)
                if _letters_apart(q, k) <= MOST_LETTERS]
        return [h for h in names[best[0]] if fits(h)][0] if best else None

    for i, label in enumerate(todo):
        progress(60 + 40 * i // max(len(todo), 1), "Looking for the closest spelling...")
        a = answers.get(label) or {}
        now = a.get("name", "")
        found = [h for h in tree.latin.get(_key(now), []) if fits(h)] if now else []
        if found:
            why = OTHER_NAME if a["older"] else "spelling"
            new = _parts(found[0])
            new["common_name"] = given[label]["common_name"] or new["common_name"]
            suggest(label, new, why, a["older"] and not a["spelling"], now)
            continue
        if now and not a["spelling"]:               # a real name, so no spelling mistake
            not_found.append({"label": label, "why": f"GBIF knows it as {now}, "
                              "but it is not in the Tree of Life list"})
            continue
        # A common name that only GBIF knows
        named = [n for n in a.get("species", [])
                 if any(map(fits, tree.latin.get(_key(n), [])))]
        if len(named) == 1:
            hit = [h for h in tree.latin[_key(named[0])] if fits(h)][0]
            suggest(label, _parts(hit), "common name known to GBIF", False, named[0])
            continue
        if named:
            not_found.append({"label": label, "why":
                              "several species have this name: " + ", ".join(named[:4])})
            continue
        q = latin[label] or common[label]
        hit = closest(q, tree.latin, "latin") or closest(q, tree.common, "common")
        if hit:
            suggest(label, _parts(hit), "spelling", False, now)
        else:
            not_found.append({"label": label, "why": "not found"})

    # Two of the user's species must not get the same text without a look: a
    # new list can split a species that the Tree of Life still has as one.
    species = lambda p: _key(f"{p['genus']} {p['species']}")
    used = Counter(latin[k] for k in table if latin[k] in tree.latin)
    used.update(species(s["new"]) for s in suggestions if latin[s["label"]] not in tree.latin)
    for s in suggestions:
        if s["sure"] and used[species(s["new"])] > 1 and latin[s["label"]] != species(s["new"]):
            s["sure"], s["why"] = False, "already in your list under this name"

    progress(100, "Names checked")
    # Both apps show the guesses first, then the changed names, then the rest
    suggestions.sort(key=lambda s: 0 if not s["sure"] else 1 if s["why"] == OTHER_NAME else 2)
    n_ask = sum(not s["sure"] for s in suggestions)
    summary = (f"{n_ok} of {len(table)} names are already complete. "
               f"{len(suggestions)} can be written the way the model learned them.")
    n_found = n_ok + len(suggestions)
    if n_found < len(table) / 2:
        summary = (f"Only {n_found} of {len(table)} names were found. "
                   "Please check that this is the right species list. ") + summary
    if n_ask:
        summary += (f" Not ticked: {n_ask} that {'is only a guess' if n_ask == 1 else 'are only guesses'}"
                    ", so please look first.")
    return {"summary": summary, "note": NOTE, "suggestions": suggestions, "not_found": not_found, "n_ok": n_ok,
            "n_names": len(table), "gbif_failed": failed}


def apply_changes(table: TaxonomyTable, changes: Dict[str, dict]) -> TaxonomyTable:
    """The table with the parts the user agreed to. Labels stay as they are."""
    out = dict(table)
    for label, new in (changes or {}).items():
        if label in out:
            out[label] = {**out[label], **{k: str(new.get(k) or "") for k in PARTS},
                          "match_type": "CHECKED"}
    return out
