"""Static checks of scripts/05_models_dev.py (no model is loaded): dev only, consistent system lists."""
import importlib.util
from pathlib import Path

from src import redact

PATH = Path(__file__).resolve().parents[1] / "scripts" / "05_models_dev.py"


def load():
    spec = importlib.util.spec_from_file_location("models_dev", PATH)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_script_is_dev_only():
    src = PATH.read_text(encoding="utf-8")
    assert 'load_docs("dev")' in src
    assert "--final" not in src and "allow_test" not in src and "allow-test" not in src and 'load_docs("test")' not in src


def test_system_lists_are_consistent():
    m = load()
    assert set(m.BUILD_NAMES) <= set(redact.ALL_NAMES)
    assert set(m.SINGLE + m.UNIONS + m.THRESH) == set(m.LABEL_TEXT)
    assert len(set(m.ORDER)) == len(m.ORDER)
    assert set(m.TIMED) <= set(m.SINGLE)
    assert m.parse([]).conditions == "C1" and "tess_psm6_eng" in m.parse([]).engines


def test_gliner_thresholds_are_the_declared_ones():
    m = load()
    assert [n for n in m.THRESH if n.startswith("Z1_")] == ["Z1_t30", "Z1_t70"]
    assert len(m.THRESH) == 6


def test_label_list_has_the_fourteen_scored_labels():
    m = load()
    assert len(m.LABELS) == 14 and m.LABELS[0] == "GIVENNAME" and m.LABELS[-1] == "CITY"
