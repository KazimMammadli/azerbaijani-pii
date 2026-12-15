import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.generator import build as B  # noqa: E402
from src.generator import lexicon, names  # noqa: E402

# Datasets (first-generation corpus, name pools, real-text sets) are not distributed with the public code.
# Tests that need them skip when they are absent.
HAS_SYNTH = (ROOT / "data" / "synth" / "manifest.json").exists()
HAS_NAMES = Path(B.CC0_PATH).exists() and (ROOT / "data" / "names_v5").is_dir()
HAS_MANIFESTS = (ROOT / "reports" / "05_oog_manifest.json").exists() and (ROOT / "reports" / "06_oog_dev_manifest.json").exists()
NO_DATA_REASON = "dataset not distributed with the code (data/ is git-ignored)"


def pytest_collection_modifyitems(config, items):
    if HAS_SYNTH and HAS_NAMES and HAS_MANIFESTS:
        return
    skip = pytest.mark.skip(reason=NO_DATA_REASON)
    for item in items:
        if item.get_closest_marker("needs_data"):
            item.add_marker(skip)


@pytest.fixture(scope="session")
def corpus_dir():
    """The committed corpus data/synth (JSON, manifest, splits, frozen file). PDFs are not required here."""
    d = ROOT / "data" / "synth"
    if not (d / "manifest.json").exists():
        pytest.skip(NO_DATA_REASON)
    return d


@pytest.fixture(scope="session")
def pdf_dir(corpus_dir, tmp_path_factory):
    """Directory with the PDFs of the committed corpus; rebuilt into a temp dir if they are absent (git-ignored)."""
    m = json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    d = corpus_dir / "pdf"
    if d.exists() and all((d / f"{e['doc_id']}.pdf").exists() for e in m["docs"]):
        return d
    out = tmp_path_factory.mktemp("synthpdf") / "synth"
    B.build(out, seed=m["seed"], n_per_type=m["n_per_type"])
    return out / "pdf"


@pytest.fixture(scope="session")
def manifest(corpus_dir):
    return json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def docs(corpus_dir, manifest):
    return [json.loads((corpus_dir / "docs" / f"{e['doc_id']}.json").read_text(encoding="utf-8")) for e in manifest["docs"]]


@pytest.fixture(scope="session")
def pools():
    if not HAS_NAMES:
        pytest.skip(NO_DATA_REASON)
    return names.build_pools(B.CC0_PATH, lexicon.static_vocabulary())
