"""The name-origin probe (scripts/05_name_origin_probe.py): design checks that need no model."""
import importlib.util
from pathlib import Path

import pytest

from src.generator import names as N

pytestmark = pytest.mark.needs_data

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def probe():
    spec = importlib.util.spec_from_file_location("name_probe", ROOT / "scripts" / "05_name_origin_probe.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    pools, given, surn, dropped = m.build_design()
    inst = m.build_instances(given, surn)
    return m, given, surn, inst


def test_sources_are_disjoint_matched_and_deterministic(probe):
    m, given, surn, inst = probe
    norm = {s: {N.normalize(g["name"]) for g in given[s]} for s in m.SOURCES}
    stems = {s: {N.normalize(x[0]) for x in surn[s]} for s in m.SOURCES}
    for a, b in (("CC0", "A"), ("CC0", "B"), ("A", "B")):
        assert not norm[a] & norm[b] and not stems[a] & stems[b]
    for s in ("A", "B"):                      # same gender and diacritic status name by name, same surname slot types
        assert [(g["gender"], N.has_diacritic(g["name"])) for g in given[s]] == [(g["gender"], N.has_diacritic(g["name"])) for g in given["CC0"]]
        assert [x[2] for x in surn[s]] == [x[2] for x in surn["CC0"]]
    assert len({len(inst[s]) for s in m.SOURCES}) == 1 and len(inst["CC0"]) >= 150
    again = m.build_instances(*m.build_design()[1:3])
    assert [i["text"] for i in again["B"]] == [i["text"] for i in inst["B"]]


def test_spans_point_at_the_names_and_forms_follow_the_helpers(probe):
    m, given, surn, inst = probe
    for s in m.SOURCES:
        for it in inst[s]:
            t = it["text"]
            assert t[slice(*it["gspan"])].startswith(it["given"])
            assert t[slice(*it["sspan"])].startswith(it["surname"])
            if it["case"] == "nom":
                assert t[slice(*it["gspan"])] == it["given"] and t[slice(*it["sspan"])] == it["surname"]
    # a female given name never gets a masculine -ov/-ev surname
    assert all(it["gender"] == "m" or not it["surname"].endswith(("ov", "ev")) for s in m.SOURCES for it in inst[s])
