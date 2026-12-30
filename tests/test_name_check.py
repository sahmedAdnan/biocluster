"""The name check: it suggests, the user decides, and labels never change.
Offline: a small made-up Tree of Life list and stubbed GBIF answers."""
import pytest

from biocluster.annotation import name_check as nc
from biocluster.annotation.taxonomy import parse_taxonomy_from_names, species_prompt

MOTH = ["Animalia", "Arthropoda", "Insecta", "Lepidoptera"]
BIRD = ["Animalia", "Chordata", "Aves", "Passeriformes"]


def row(top, family, genus, species, common):
    return [top + [family, genus, species], common]


TREE = nc.TreeOfLife([
    row(MOTH, "Erebidae", "Katha", "depressa", "Buff Footman"),
    row(MOTH, "Geometridae", "Biston", "betularia", "Peppered Moth"),
    row(MOTH, "Geometridae", "Chloroclystis", "v-ata", "V-Pug"),
    row(MOTH, "Noctuidae", "Noctua", "pronuba", "Large Yellow Underwing"),
    row(BIRD, "Icteridae", "Euphagus", "cyanocephalus", "Brewer's blackbird"),
    row(BIRD, "Fringillidae", "Fringilla", "coelebs", "Common chaffinch"),
    row(BIRD, "Motacillidae", "Anthus", "rubescens", "Buff-bellied pipit"),
    row(BIRD, "Motacillidae", "Anthus", "cinnamomeus", "African pipit"),
    row(BIRD, "Corvidae", "Cyanocorax", "yncas", "Green jay"),
    row(BIRD, "Corvidae", "Cyanocorax", "luxuosus", "Green jay"),
])


@pytest.fixture()
def gbif(monkeypatch):
    monkeypatch.setattr(nc, "_ask_gbif", lambda name: {
        "eilema depressa": {"name": "Katha depressa", "older": True, "spelling": False},
        "Rara avis": {"name": "Rara avis", "older": False, "spelling": False},
    }.get(name, {}))
    monkeypatch.setattr(nc, "_ask_gbif_common", lambda name: {
        "species": ["Aglaura hemistoma", "Anthus rubescens"] if name == "American Pipit" else []})


def check(names):
    table = parse_taxonomy_from_names(names, quiet=True)
    out = nc.check_names(table, TREE)
    return table, out, {s["label"]: s for s in out["suggestions"]}


def test_moth_names(gbif):
    table, out, got = check(["biston_betularia", "eilema_depressa", "chlroclystis_v-ata",
                             "noctua_pronuba", "Rara avis", "noctua_janthina_-_janthe"])
    assert got["biston_betularia"]["sure"]
    old = got["eilema_depressa"]
    assert (old["why"], old["gbif"], old["sure"]) == ("GBIF uses another name", "Katha depressa", True)
    typo = got["chlroclystis_v-ata"]
    assert typo["why"] == "spelling" and not typo["sure"]       # a guess is never pre-ticked
    assert typo["tree_of_life"] == "Chloroclystis v-ata (V-Pug)"
    left = {n["label"]: n["why"] for n in out["not_found"]}
    assert "Tree of Life" in left["Rara avis"] and "single" in left["noctua_janthina_-_janthe"]


def test_bird_names(gbif):
    _, out, got = check(["009.Brewer_Blackbird", "Common_chafflinch", "American Pipit", "Green_Jay"])
    assert got["009.Brewer_Blackbird"]["why"] == "found by its common name"
    assert got["Common_chafflinch"]["new"]["species"] == "coelebs"
    # GBIF knows the name; the closest spelling would have been "African pipit"
    assert got["American Pipit"]["new"]["species"] == "rubescens"
    assert "several species" in out["not_found"][0]["why"]      # two Green jays: no guess


def test_only_agreed_names_change_and_labels_stay(gbif):
    table, _, got = check(["biston_betularia", "eilema_depressa"])
    new = nc.apply_changes(table, {"eilema_depressa": got["eilema_depressa"]["new"], "unknown": {}})
    assert list(new) == list(table)
    assert new["biston_betularia"] == table["biston_betularia"]
    assert (species_prompt("eilema_depressa", new["eilema_depressa"])
            == "a photo of Lepidoptera Erebidae Katha depressa with common name Buff Footman")
    assert nc.apply_changes(table, None) == table


def test_a_complete_list_needs_nothing(gbif):
    entry = dict(order="Lepidoptera", family="Erebidae", genus="Katha", species="depressa",
                 common_name="Buff Footman")
    out = nc.check_names({"moth 1": entry}, TREE)
    assert out["n_ok"] == 1 and not out["suggestions"] and not out["not_found"]


def test_works_without_internet(monkeypatch):
    def offline(*a, **k):
        raise nc.requests.exceptions.ConnectionError()
    monkeypatch.setattr(nc.requests, "get", offline)
    _, out, got = check(["eilema_depressa", "chlroclystis_v-ata"])
    assert out["gbif_failed"]
    assert got["chlroclystis_v-ata"]["new"]["genus"] == "Chloroclystis"


def test_the_desktop_window_uses_only_ticked_names(gbif, monkeypatch):
    pytest.importorskip("PySide6", reason="GUI extra not installed")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    from biocluster.app.name_check_dialog import NameCheckDialog
    app = QApplication.instance() or QApplication([])
    _, out, got = check(["biston_betularia", "eilema_depressa", "chlroclystis_v-ata"])
    assert out["suggestions"][0]["label"] == "chlroclystis_v-ata"          # guesses come first

    dlg = NameCheckDialog(out)
    assert dlg.changes is None                                             # nothing decided yet
    dlg.btn_use.click()
    assert set(dlg.changes) == {"biston_betularia", "eilema_depressa"}     # the guess was not ticked

    dlg = NameCheckDialog(out)
    dlg.table.item(0, 0).setCheckState(Qt.Checked)
    dlg.btn_use.click()
    assert dlg.changes["chlroclystis_v-ata"] == got["chlroclystis_v-ata"]["new"]

    dlg = NameCheckDialog(out)
    dlg.btn_keep.click()
    assert dlg.changes == {}
    del app


def test_another_valid_species_is_not_a_spelling_mistake(monkeypatch):
    """Cinnyris ornatus is not a misspelled Cinnyris notatus."""
    monkeypatch.setattr(nc, "_ask_gbif", lambda name: {
        "Syndactyla roraimae": {"name": "Automolus roraimae", "older": True, "spelling": False}}.get(name, {}))
    monkeypatch.setattr(nc, "_ask_gbif_common", lambda name: {"species": []})
    tree = nc.TreeOfLife([row(BIRD, "Nectariniidae", "Cinnyris", "notatus", "Malagasy green sunbird"),
                          row(BIRD, "Furnariidae", "Anabacerthia", "amaurotis", "White-browed foliage-gleaner")])
    out = nc.check_names({
        "Cinnyris ornatus": dict(genus="Cinnyris", species="ornatus", common_name="Ornate Sunbird"),
        "Syndactyla roraimae": dict(genus="Syndactyla", species="roraimae",
                                    common_name="White-throated Foliage-gleaner")}, tree)
    assert not out["suggestions"] and len(out["not_found"]) == 2
    assert out["summary"].startswith("Only 0 of 2 names were found.")


def test_a_split_species_is_not_ticked(monkeypatch):
    """Two species of a new list are still one in the Tree of Life."""
    monkeypatch.setattr(nc, "_ask_gbif", lambda name: {"name": "Eclectus roratus", "older": True, "spelling": False})
    tree = nc.TreeOfLife([row(BIRD, "Psittaculidae", "Eclectus", "roratus", "Moluccan Eclectus")])
    entry = dict(order="Psittaciformes", family="Psittaculidae", genus="Eclectus")
    out = nc.check_names({"a": {**entry, "species": "roratus", "common_name": "Moluccan Eclectus"},
                          "b": {**entry, "species": "polychloros", "common_name": "Papuan Eclectus"}}, tree)
    assert [(s["label"], s["sure"], s["why"]) for s in out["suggestions"]] == [
        ("b", False, "already in your list under this name")]
