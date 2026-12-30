"""
Read a species list from the user, in almost any format.

People's lists look very different: other column names, other languages, web
links and numbers in between, subspecies and families as extra rows. The columns
are found in two steps:

  1. by their name ("Scientific name", "Family", "English name", ...), and
  2. by what is inside. A column called "Species" that holds web links, or
     "TAXON_ORDER" that holds numbers, is not used.

Without a useful header the scientific names, families and orders are found by
their form alone. A file without species names is refused with a clear message.
"""

import csv
import io
import os
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

from biocluster.annotation.taxonomy import (
    MISSING, TaxonomyTable, _clean, parse_taxonomy_from_names, readable_name,
    species_prompt)

# Column names that are understood, the best one first. Capitals, spaces,
# numbers and _ do not matter ("ORDER1" is "order").
COLUMNS = {
    "class_name":  ["classname", "label", "foldername", "folder", "class",
                    "speciesname", "taxonname", "taxon", "name"],
    "scientific":  ["scientificname", "sciname", "latinname", "binomial",
                    "binomialname", "canonicalname", "acceptedname", "latin",
                    "videnskabeligtnavn", "latinsknavn", "wissenschaftlichername",
                    "nombrecientífico", "nombrecientifico", "nomscientifique"],
    "order":       ["order", "orden", "ordre", "ordnung"],
    "family":      ["family", "familie", "famille", "familia"],
    "genus":       ["genus", "slægt", "gattung", "genre", "género", "genero"],
    "species":     ["species", "epithet", "specificepithet", "speciesepithet",
                    "art", "especie", "espèce"],
    "common_name": ["englishname", "commonname", "commonnames", "english", "common",
                    "vernacularname", "vernacularnames", "vernacular",
                    "primarycomname", "comname"],
    "rank":        ["taxonrank", "rank", "category", "taxoncategory"],
    "match_type":  ["matchtype"],
    "gbif_confidence": ["gbifconfidence"],
}
ALIAS = {name: key for key, names in COLUMNS.items() for name in names}
# These columns are the user's own labels, so every row counts
OWN_LABEL = {"classname", "label", "foldername", "folder", "class"}

KINGDOMS = {"animalia", "plantae", "fungi", "chromista", "protozoa",
            "bacteria", "archaea", "viruses"}
FAMILY = re.compile(r"[^\W\d_]+(idae|aceae)\b", re.I)
ORDER = re.compile(r"[^\W\d_]+(ptera|formes|ales)$", re.I)
ONE_WORD = re.compile(r"[^\W\d_]+$")
# "Katha depressa", "Noctua (Noctua) pronuba"; the ending keeps "House sparrow" out
LATIN = re.compile(r"[A-Z]([a-zë]+|\.) (\([A-Z][a-z]+\) )?[a-zë\-]*(us|a|um|is|i|ae|ns|x)\b")
NOT_A_NAME = re.compile(r"https?:|www\.|@|\.(jpe?g|png|tiff?|gif|webp|bmp|csv|txt)$", re.I)
# Small words that belong to an author: "Euxoa tritici de Geer"
AUTHOR = {"de", "den", "der", "des", "du", "la", "le", "van", "von", "et", "ex",
          "in", "and", "nec", "sensu", "auct"}


# -------------------------------------------------------
# Reading the file
# -------------------------------------------------------

def _tidy(rows) -> List[List[str]]:
    rows = [[" ".join(str(c).split()) for c in row] for row in rows]
    return [r for r in rows if any(r)]


def _read_tables(path: str) -> List[List[List[str]]]:
    """The tables of a file as rows of text: one, or one per Excel sheet."""
    name = os.path.basename(path)
    if path.lower().endswith((".xlsx", ".xls")):
        import pandas as pd
        try:
            sheets = pd.read_excel(path, header=None, dtype=str, sheet_name=None)
        except ImportError as e:
            raise ValueError("Excel files need the package openpyxl. Install it "
                             "or save the sheet as CSV.") from e
        except Exception as e:
            raise ValueError(f"{name} could not be opened as an Excel file. "
                             "Open it in Excel and save it again.") from e
        return [_tidy(s.fillna("").values.tolist()) for s in sheets.values()]

    raw = open(path, "rb").read()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):       # Excel: "Unicode text"
        text = raw.decode("utf-16", errors="replace")
    else:
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("cp1252", errors="replace")
    if "\0" in text:
        raise ValueError(f"{name} is not a text file. Save the list as CSV or Excel.")
    # The separator that most lines have; commas can also be inside a text
    lines = [line for line in text.splitlines() if line.strip()][:30]
    separator = max(",;\t|", key=lambda s: sorted(line.count(s) for line in lines)[len(lines) // 2]
                    if lines else 0)
    return [_tidy(csv.reader(io.StringIO(text), delimiter=separator))]


# -------------------------------------------------------
# Finding the columns
# -------------------------------------------------------

def _column_name(cell: str) -> str:
    """The header cell in its plain form, "" when it is not understood."""
    word = re.sub(r"[\W\d_]+", "", cell.lower())
    short = re.sub(r"^taxon|name$", "", word)       # "taxon_family_name"
    return word if word in ALIAS else short if short in ALIAS else ""


def _share(cells: List[str], test) -> float:
    """How many of the filled cells pass a test, 0 to 1."""
    cells = [c for c in map(_clean, cells) if c]
    return sum(bool(test(c)) for c in cells) / len(cells) if cells else 0.0


def _is_name(cell: str) -> bool:
    """Can this be the name of a species? Not a number, link, file or sentence."""
    in_one_text = FAMILY.search(cell) or any(w.lower() in KINGDOMS for w in cell.split())
    return (not NOT_A_NAME.search(cell) and (len(cell.split()) <= 8 or in_one_text)
            and re.search(r"[^\W\d_]{3,}", readable_name(cell)) is not None)


def _holds(key: str, cells: List[str]) -> bool:
    """Does the column hold what its header says?"""
    if key in ("order", "family", "genus"):
        return _share(cells, lambda c: ONE_WORD.match(_no_brackets(c))) >= 0.5
    if key == "rank":
        return any(c.lower() == "species" for c in cells)
    if key in ("scientific", "species", "common_name"):
        return _share(cells, lambda c: _is_name(c) and not re.search(r"\d", c.split()[0])) >= 0.5
    if key == "class_name":
        return _share(cells, lambda c: not NOT_A_NAME.search(c)) >= 0.5
    return True


def _find_columns(rows: List[List[str]]) -> Tuple[Dict[str, int], List[List[str]], bool]:
    """(column number of each part, the rows below the header, own labels?)"""
    # The header is not always the first row: there can be a title above it
    found = [{ALIAS[w] for w in map(_column_name, r) if w} for r in rows[:10]]
    top = max(range(len(found)), key=lambda i: (len(found[i]), -i))
    if len(found[top]) < 2:
        top = 0
    header = [_column_name(c) for c in rows[top]]
    width = max(map(len, rows))
    body = [r + [""] * (width - len(r)) for r in rows[top + 1:]]
    cells = [list(c) for c in zip(*body)] or [[]] * width

    # "class" is a rank when the list has the other ranks too, not the label
    if "order" in header:
        header = ["" if w == "class" else w for w in header]
    use = {}
    for key, names in COLUMNS.items():
        fits = [i for i, w in enumerate(header)
                if w and ALIAS[w] == key and _holds(key, cells[i])]
        if fits:
            use[key] = min(fits, key=lambda i: (names.index(header[i]), i))
    own_label = "class_name" in use and header[use["class_name"]] in OWN_LABEL

    # "Name" and "Species" can hold different things, so look inside
    if "class_name" in use and not own_label and "scientific" not in use:
        if _share(cells[use["class_name"]], LATIN.match) >= 0.6:
            use["scientific"] = use.pop("class_name")
    if "species" in use:
        column = cells[use["species"]]
        if (_share(column, LATIN.match) < 0.5
                and _share(column, lambda c: c[0].islower() or " " not in c) < 0.5):
            i = use.pop("species")                  # "Black-footed Albatross"
            free = next((k for k in ("common_name", "class_name") if k not in use), None)
            if free:
                use[free] = i

    # What the header does not tell is found by its form
    if not any(header):                             # the first row is a species too
        body = [r + [""] * (width - len(r)) for r in rows]
        cells = [list(c) for c in zip(*body)]
    named = any(k in use for k in ("class_name", "scientific", "species", "common_name"))
    for key, form in (("scientific", LATIN), ("family", FAMILY), ("order", ORDER)):
        if key in use or (key == "scientific" and named):
            continue
        shares = [0 if i in use.values() or sum(map(bool, c)) < len(c) / 2     # mostly empty
                  else _share(c, lambda x: form.match(x) and _is_name(x))
                  for i, c in enumerate(cells)]
        if width > 1 and max(shares) >= 0.6:
            use[key] = shares.index(max(shares))
    if not any(header) and "scientific" in use and not LATIN.match(_clean(body[0][use["scientific"]])):
        body = body[1:]                             # a header in words we do not know
    return use, body, own_label


# -------------------------------------------------------
# From one row to one species
# -------------------------------------------------------

def _no_brackets(cell: str) -> str:
    """"Struthionidae (Ostriches)" -> "Struthionidae"."""
    return re.sub(r"\s*[(\[].*", "", cell).strip()


def _latin_words(name: str) -> List[str]:
    """Genus and species without the author: "Katha depressa (Esper, 1787)"."""
    name = _clean(name)
    if name.isupper():
        name = name.capitalize()
    words = re.sub(r"^(\S+) \([A-Z][a-z]+\) (?=[a-z])", r"\1 ", name).split()   # subgenus
    kept = words[:1]
    for w in words[1:]:
        if not (w[0].islower() or w == "-") or w.strip(".") in AUTHOR:
            break
        kept.append(w)
    return kept


def _entry_from_row(row: Dict[str, str]) -> Optional[tuple]:
    """(label, entry) for one row, or None when the row names nothing."""
    row = {k: "" if NOT_A_NAME.search(str(v)) else str(v) for k, v in row.items()}
    order, family, genus = (_no_brackets(_clean(row.get(k))) for k in ("order", "family", "genus"))
    species = _clean(row.get("species"))
    common = re.split(r"\s*[;|]\s*", _clean(row.get("common_name")))[0]
    label = row.get("class_name", "").strip()

    words = _latin_words(species)
    latin = _latin_words(row.get("scientific", ""))
    if len(words) > 1 and words[0][0].isupper():
        # The whole name in the species column: "Katha depressa", "K. depressa"
        genus, species = genus or words[0], " ".join(words[1:])
    elif len(words) > 1 and words[0].lower() == genus.lower():
        species = " ".join(words[1:])
    elif latin:
        genus, species = latin[0], " ".join(latin[1:])
    elif len(words) > 1 and not genus:
        genus, species = words[0], " ".join(words[1:])
    elif words and words[0][0].islower():
        species = " ".join(words)

    if not label:
        label = (f"{genus} {species}".strip() if species else "") \
            or common or genus or family
    if not label:
        return None
    return label, {
        "genus": genus, "family": family, "order": order,
        "species": species, "common_name": common,
        "match_type": row.get("match_type") or "CSV",
        "gbif_confidence": row.get("gbif_confidence") or 0,
    }


def _entry_from_name(name: str) -> tuple:
    """(label, entry) when the list has only names. A name can also be a
    taxonomy in one text, with ranks missing or not:
    "Animalia Arthropoda Insecta Lepidoptera Erebidae Katha depressa"."""
    words = [w for w in re.split(r"[\s;|>,]+", name) if _clean(w)]
    if not words or not (words[0].lower() in KINGDOMS or any(map(FAMILY.match, words))):
        return name, parse_taxonomy_from_names([name], quiet=True)[name]

    # The species starts at the capital word before the first small word.
    small = [i for i, w in enumerate(words) if i and w[0].islower()]
    cut = small[0] - 1 if small else len(words)
    ranks, latin = words[:cut], words[cut:]
    if ranks and ranks[0].lower() in KINGDOMS:
        ranks = ranks[1:]
    at = next((i for i, w in enumerate(ranks) if FAMILY.match(w)), None)
    if at is None:
        family, before, after = "", ranks, []
    else:
        family, before, after = ranks[at], ranks[:at], ranks[at + 1:]
    # The order is the last rank before the family.
    return _entry_from_row({
        "order": before[-1] if before else "", "family": family,
        "genus": latin[0] if latin else (after[0] if after else ""),
        "species": " ".join(latin[1:])}) or (name, {})


# -------------------------------------------------------
# The whole list
# -------------------------------------------------------

def _read_table(rows: List[List[str]], file_name: str) -> Tuple[TaxonomyTable, dict]:
    if not rows:
        raise ValueError(f"{file_name} is empty.")
    use, body, own_label = _find_columns(rows)
    left_out = Counter()
    if any(k in use for k in ("class_name", "scientific", "species", "common_name", "genus")):
        if "rank" in use and not own_label:         # families and subspecies are no species
            left_out.update(r[use["rank"]].lower() or "no rank" for r in body
                            if r[use["rank"]].lower() != "species")
            body = [r for r in body if r[use["rank"]].lower() == "species"]
        pairs = [_entry_from_row({k: r[i] for k, i in use.items()}) for r in body]
    elif (max(map(len, rows)) == 1 or any(w.lower() in KINGDOMS for w in rows[0][0].split())
          or any(map(FAMILY.search, rows[0]))):
        use = {}
        lines = [";".join(c for c in r if c not in MISSING) for r in rows]
        if _share([line.replace(";", " ") for line in lines], _is_name) < 0.5:
            lines = []
        pairs = [_entry_from_name(line) for line in lines]
    else:
        pairs = []

    table, twice = {}, 0
    for label, entry in filter(None, pairs):
        twice += label in table
        table.setdefault(label, entry)
    if not table or _share(list(table), _is_name) < 0.5 and not any(
            e["genus"] or e["species"] or e["common_name"] for e in table.values()):
        columns = [c for c in rows[0] if c]
        raise ValueError(
            f"No species names were found in {file_name}. Its columns are: "
            + ", ".join(columns[:12]) + (", ..." if len(columns) > 12 else "")
            + ". A species list needs a column with scientific names or common names. "
              "Good column names are: scientific name, order, family, genus, species, "
              "common name.")
    return table, {"columns": sorted(use, key=use.get), "left_out": dict(left_out),
                   "twice": twice}


def read_species_list(path: str) -> Tuple[TaxonomyTable, dict]:
    """
    Read a .csv, .tsv, .txt or .xlsx list. Returns the taxonomy table and what
    was done: {"columns": parts found, "left_out": {rank: rows}, "twice": rows}.
    Raises ValueError with a clear text when the file has no species names.
    """
    name = os.path.basename(path)
    results, problem = [], None
    for rows in _read_tables(path):
        try:
            results.append(_read_table(rows, name))
        except ValueError as e:
            problem = problem or e
    if not results:
        raise problem or ValueError(f"{name} is empty.")
    # Several Excel sheets: the one with real columns and the most species
    return max(results, key=lambda r: (bool(r[1]["columns"]), len(r[0])))


def describe(table: TaxonomyTable, info: dict) -> str:
    """One short text for the user: what was read, what not, and an example."""
    known = [(k.replace("_", " "), sum(1 for e in table.values() if e.get(k)))
             for k in ("order", "family", "common_name")]
    found = ", ".join(f"{k} ({n:,})" for k, n in known if n)
    text = f"{len(table):,} species read" + (f", with {found}." if found else ", only names.")
    if info["left_out"]:
        text += (f" Left out: {sum(info['left_out'].values()):,} rows that are not species ("
                 + ", ".join(f"{k} {n:,}" for k, n in Counter(info["left_out"]).most_common(4)) + ").")
    if info["twice"]:
        text += f" Found twice and used once: {info['twice']:,}."
    # The entry with the most parts shows best how the list was understood
    label = max(list(table)[:200], key=lambda n: sum(bool(v) for v in table[n].values()))
    return text + f' Example for the model: "{species_prompt(label, table[label])}"'
