"""Any species list should work, and only what is known goes into the text."""
import pytest

from biocluster.annotation.species_list import describe, read_species_list
from biocluster.annotation.taxonomy import (
    find_entry, load_taxonomy_csv, parse_taxonomy_from_names, species_prompt)

FULL = "a photo of Lepidoptera Erebidae Katha depressa with common name Buff Footman"


def texts(tmp_path, content, name="list.csv"):
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    table = load_taxonomy_csv(str(path))
    return {label: species_prompt(label, entry) for label, entry in table.items()}


@pytest.mark.parametrize("content", [
    "class_name,order,family,genus,species,common_name\nmoth_1,Lepidoptera,Erebidae,Katha,depressa,Buff Footman\n",
    "Kingdom,Phylum,Class,Order,Family,Genus,Species,Common name\nAnimalia,Arthropoda,Insecta,Lepidoptera,Erebidae,Katha,Katha depressa,Buff Footman\n",
    "scientificName\torder\tfamily\tvernacularName\nKatha depressa (Esper, 1787)\tLepidoptera\tErebidae\tBuff Footman\n",
    "\ufeffLabel;Order;Family;Scientific name;English name\nmoth_1;Lepidoptera;Erebidae;Katha depressa;Buff Footman\n",
])
def test_different_tables_give_the_same_text(tmp_path, content):
    assert list(texts(tmp_path, content).values()) == [FULL]


def test_lists_with_only_names(tmp_path):
    assert texts(tmp_path, "Katha depressa\nKiwi\n", "list.txt") == {
        "Katha depressa": "a photo of Katha depressa", "Kiwi": "a photo of Kiwi"}
    assert texts(tmp_path, "common_name\nCommon Myna\n") == {
        "Common Myna": "a photo of Common Myna"}


def test_whole_taxonomy_in_one_text(tmp_path):
    line = "Animalia Arthropoda Insecta Lepidoptera Erebidae Katha depressa\n"
    assert texts(tmp_path, line, "list.txt") == {
        "Katha depressa": "a photo of Lepidoptera Erebidae Katha depressa"}


def test_taxonomy_in_one_text_with_missing_ranks(tmp_path):
    got = texts(tmp_path, "Animalia Arthropoda Insecta Lepidoptera Katha depressa\n"
                          "Lepidoptera Erebidae Manulea complana\n"
                          "New Zealand robin\n", "list.txt")
    assert list(got.values()) == [
        "a photo of Lepidoptera Katha depressa",
        "a photo of Lepidoptera Erebidae Manulea complana",
        "a photo of New Zealand robin"]
    rows = "Animalia,Arthropoda,Insecta,Lepidoptera,,Katha,depressa\n"
    assert list(texts(tmp_path, rows).values()) == ["a photo of Lepidoptera Katha depressa"]


def test_a_code_is_not_written_into_the_text(tmp_path):
    got = texts(tmp_path, "class_name,order,family,genus,species,common_name\n"
                          "sp_7,Lepidoptera,Erebidae,Katha,,\n"
                          "sp_8,,,,,\n")
    assert got == {"sp_7": "a photo of Lepidoptera Erebidae Katha", "sp_8": "a photo of sp 8"}


def test_a_missing_part_is_left_out(tmp_path):
    got = texts(tmp_path, "class_name,order,family,genus,species,common_name\n"
                          "a,Lepidoptera,Unknown,Katha,depressa,\n"
                          "Petrel,Procellariiformes,,,,Petrel\n")
    assert got["a"] == "a photo of Lepidoptera Katha depressa"
    assert got["Petrel"] == "a photo of Procellariiformes with common name Petrel"


def test_gbif_genus_replaces_an_older_genus(tmp_path):
    got = texts(tmp_path, "class_name,family,order,genus,match_type\n"
                          "Eilema depressa,Erebidae,Lepidoptera,Katha,EXACT\n")
    assert got["Eilema depressa"] == "a photo of Lepidoptera Erebidae Katha depressa"


def test_a_label_that_is_the_common_name_is_not_written_twice(tmp_path):
    got = texts(tmp_path, "class_name,order,family,genus,common_name\n"
                          "Fantails,Passeriformes,Rhipiduridae,Rhipidura,Fantail\n")
    assert got["Fantails"] == ("a photo of Passeriformes Rhipiduridae Rhipidura "
                               "with common name Fantail")


def test_folder_names_alone():
    table = parse_taxonomy_from_names(["001.Black_footed_Albatross"])
    entry = find_entry(table, "black footed albatross")
    assert species_prompt("001.Black_footed_Albatross", entry) == "a photo of Black footed Albatross"


def test_a_table_without_names_says_so(tmp_path):
    with pytest.raises(ValueError, match="No species names were found"):
        texts(tmp_path, "site,date\nA,2022\n")


# ---- lists as people really have them ----

def read(tmp_path, content, name="list.csv", encoding="utf-8"):
    path = tmp_path / name
    path.write_bytes(content.encode(encoding))
    return read_species_list(str(path))


def written(table):
    return [species_prompt(n, e) for n, e in table.items()]


OSTRICH = "a photo of Struthioniformes Struthionidae Struthio camelus with common name Common Ostrich"
FOOTMAN = "a photo of Lepidoptera Erebidae Katha depressa with common name Buff Footman"


def test_checklist_with_families_and_subspecies_as_rows(tmp_path):
    """The Clements bird list: only the species rows are species."""
    table, info = read(tmp_path, """sort,category,English name,scientific name,authority,order,family
1,family,Ostriches,Struthionidae,,Struthioniformes,Struthionidae (Ostriches)
2,species,Common Ostrich,Struthio camelus,"Linnaeus, 1758",Struthioniformes,Struthionidae (Ostriches)
3,subspecies,,Struthio camelus camelus,"Linnaeus, 1758",Struthioniformes,Struthionidae (Ostriches)
""")
    assert written(table) == [OSTRICH]
    assert info["left_out"] == {"family": 1, "subspecies": 1}
    assert "2 rows that are not species" in describe(table, info)


def test_a_web_link_is_not_a_species_name(tmp_path):
    """The Atlas of Living Australia: "Species" holds links."""
    table, _ = read(tmp_path, """Species,Species Name,Scientific Name Authorship,Taxon Rank,Order,Family,Genus,Vernacular Name
https://x.org/afd/1,Katha depressa,"(Esper, 1787)",species,Lepidoptera,Erebidae,Katha,Buff Footman
""")
    assert written(table) == [FOOTMAN]


def test_ebird_list_where_taxon_order_is_a_number(tmp_path):
    table, _ = read(tmp_path, """TAXON_ORDER,CATEGORY,SPECIES_CODE,PRIMARY_COM_NAME,SCI_NAME,ORDER,FAMILY
2,species,ostric2,Common Ostrich,Struthio camelus,Struthioniformes,Struthionidae (Ostriches)
""")
    assert written(table) == [OSTRICH]


def test_gbif_download_uses_the_accepted_name(tmp_path):
    table, info = read(tmp_path, "\t".join(["taxonKey", "scientificName", "taxonRank", "taxonomicStatus", "order", "orderKey", "family", "genus", "species"])
                       + "\n" + "\t".join(["1", "Eilema depressa (Esper, 1787)", "SPECIES", "SYNONYM", "Lepidoptera", "797", "Erebidae", "Katha", "Katha depressa"])
                       + "\n" + "\t".join(["2", "Katha Moore, 1878", "GENUS", "ACCEPTED", "Lepidoptera", "797", "Erebidae", "Katha", ""]), "list.tsv")
    assert written(table) == ["a photo of Lepidoptera Erebidae Katha depressa"]
    assert info["left_out"] == {"genus": 1}


def test_inaturalist_export(tmp_path):
    table, _ = read(tmp_path, """id,scientific_name,common_name,taxon_order_name,taxon_family_name,taxon_genus_name,taxon_species_name
17,Katha depressa,Buff Footman,Lepidoptera,Erebidae,Katha,Katha depressa
""")
    assert written(table) == [FOOTMAN]


@pytest.mark.parametrize("content", [
    # a title above the header
    "Moths of the area,,,,\nmade in 2026,,,,\nOrder,Family,Genus,Species,Common name\nLepidoptera,Erebidae,Katha,depressa,Buff Footman",
    # Danish
    "Orden;Familie;Slægt;Art;English name\nLepidoptera;Erebidae;Katha;depressa;Buff Footman",
    # a name with subgenus and author, an abbreviated genus, capitals
    'order,family,scientific name,english\nLepidoptera,Erebidae,"Katha (Katha) depressa (Esper, 1787)",Buff Footman',
    "order,family,genus,species,english\nLepidoptera,Erebidae,Katha,K. depressa,Buff Footman",
    "order,family,scientific name,english\nLepidoptera,Erebidae,KATHA DEPRESSA,Buff Footman",
    "order,family,scientific name,english\nLepidoptera,Erebidae,Katha depressa de Geer,Buff Footman",
    # a line break inside a cell, several common names
    'order,family,scientific name,english\nLepidoptera,Erebidae,"Katha\ndepressa",Buff Footman; Other name',
])
def test_the_same_moth_written_in_many_ways(tmp_path, content):
    assert written(read(tmp_path, content)[0]) == [FOOTMAN]


def test_english_names_in_the_species_column(tmp_path):
    table, _ = read(tmp_path, "species,genus,family\nBlack-footed Albatross,Phoebastria,Diomedeidae\nLaysan Albatross,Phoebastria,Diomedeidae")
    assert written(table)[0] == "a photo of Diomedeidae Phoebastria with common name Black-footed Albatross"


@pytest.mark.parametrize("first_line", ["", "Navn A,Navn B,Navn C,Antal\n"])
def test_columns_are_found_by_what_is_inside(tmp_path, first_line):
    table, _ = read(tmp_path, first_line + "Katha depressa,Erebidae,Lepidoptera,12\nBiston betularia,Geometridae,Lepidoptera,7\nNoctua pronuba,Noctuidae,Lepidoptera,3")
    assert written(table) == ["a photo of Lepidoptera Erebidae Katha depressa",
                            "a photo of Lepidoptera Geometridae Biston betularia",
                            "a photo of Lepidoptera Noctuidae Noctua pronuba"]


def test_own_labels_are_never_left_out(tmp_path):
    """With class_name every row is one of the user's classes, whatever its rank."""
    table, _ = read(tmp_path, "class_name,rank,order,genus\nKiwi,genus,Apterygiformes,Apteryx\nOstrich,species,Struthioniformes,Struthio")
    assert list(table) == ["Kiwi", "Ostrich"]


def test_excel_unicode_text_and_a_sheet_with_notes(tmp_path):
    assert written(read(tmp_path, "Order\tFamily\tGenus\tSpecies\tCommon name\nLepidoptera\tErebidae\tKatha\tdepressa\tBuff Footman",
                      "list.txt", "utf-16")[0]) == [FOOTMAN]
    pd = pytest.importorskip("pandas")
    pytest.importorskip("openpyxl")
    path = str(tmp_path / "list.xlsx")
    with pd.ExcelWriter(path) as book:
        pd.DataFrame(["About this list", "Made in 2026", "Please cite us"]).to_excel(book, sheet_name="Read me", index=False, header=False)
        pd.DataFrame({"Order": ["Lepidoptera"], "Family": ["Erebidae"], "Scientific name": ["Katha depressa"], "English": ["Buff Footman"]}).to_excel(book, sheet_name="Species", index=False)
    assert written(read_species_list(path)[0]) == [FOOTMAN]


@pytest.mark.parametrize("content", [
    "image,group,name\n1,156,\n2,156,",                                       # the name column is empty
    "name,size\nimg_001.jpg,12\nimg_002.jpg,14",                             # file names
    "name\n12\n15\n19",                                                      # numbers
    "image,true_order\nAbraxas sylvata/a.jpg,Lepidoptera\nBiston betularia/b.jpg,Lepidoptera",
    "id,notes\n1,\n2,\n3,Cluster is correct but the annotation is not correct at all",
    "Project,Hours\nThesis,3.7\nPaper,2.1",
    "PK\x03\x04\x00\x00 not a text file",
    "",
])
def test_a_file_without_species_names_is_refused(tmp_path, content):
    with pytest.raises(ValueError, match="No species names|is empty|not a text file"):
        read(tmp_path, content)


def test_a_broken_excel_file_is_refused(tmp_path):
    pytest.importorskip("openpyxl")
    with pytest.raises(ValueError, match="could not be opened"):
        read(tmp_path, "this is no Excel file", "list.xlsx")
