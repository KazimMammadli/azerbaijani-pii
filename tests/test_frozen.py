import json
import shutil

import pytest

from src.common import frozen
from src.generator import build as B

pytestmark = pytest.mark.needs_data


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    out = tmp_path_factory.mktemp("frz") / "synth"
    B.build(out, seed=11, n_per_type=4, render_pdf=False)
    return out


def _copy(small, tmp_path):
    dst = tmp_path / "copy"
    shutil.copytree(small, dst)
    return dst


def test_test_split_loads_when_frozen_and_dev_loads(small):
    t = frozen.load_split("test", small)
    d = frozen.load_split("dev", small)
    assert t and d and not ({x["doc_id"] for x in t} & {x["doc_id"] for x in d})
    assert all(x["split"] == "test" for x in t)


def test_modified_test_doc_raises(small, tmp_path):
    dst = _copy(small, tmp_path)
    tid = sorted(x["doc_id"] for x in frozen.load_split("test", dst))[0]
    p = dst / "docs" / f"{tid}.json"
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc["pages"][0]["text"] += " "
    p.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(frozen.FrozenError):
        frozen.load_split("test", dst)
    with pytest.raises(frozen.FrozenError):  # dev is integrity-checked against the frozen hash as well
        frozen.load_split("dev", dst)


def test_missing_frozen_file_or_doc_raises(small, tmp_path):
    dst = _copy(small, tmp_path)
    (dst / frozen.FROZEN_NAME).unlink()
    with pytest.raises(frozen.FrozenError):
        frozen.load_split("test", dst)
    with pytest.raises(frozen.FrozenError):
        frozen.load_split("dev", dst)
    dst2 = _copy(small, tmp_path / "x")
    tid = sorted(json.loads((dst2 / "splits.json").read_text()).items())
    victim = next(d for d, s in tid if s == "test")
    (dst2 / "docs" / f"{victim}.json").unlink()
    with pytest.raises(frozen.FrozenError):
        frozen.load_split("test", dst2)


def test_moving_a_doc_between_splits_changes_hash(small, tmp_path):
    dst = _copy(small, tmp_path)
    sp = json.loads((dst / "splits.json").read_text())
    victim = next(d for d, s in sp.items() if s == "test")
    sp[victim] = "dev"
    (dst / "splits.json").write_text(json.dumps(sp))
    with pytest.raises(frozen.FrozenError):
        frozen.load_split("test", dst)


def test_rebuild_refuses_to_overwrite_frozen_unless_refreeze(small, tmp_path):
    dst = _copy(small, tmp_path)
    before = (dst / frozen.FROZEN_NAME).read_text()
    assert before.startswith("sha256:") and len(before.splitlines()) > 5  # digest line + frozen test ids
    docs_before = sorted(p.name for p in (dst / "docs").iterdir())
    with pytest.raises(B.FrozenExistsError):
        B.build(dst, seed=12, n_per_type=4, render_pdf=False)
    assert (dst / frozen.FROZEN_NAME).read_text() == before  # untouched
    assert frozen.load_split("test", dst)  # still valid
    assert sorted(p.name for p in (dst / "docs").iterdir()) == docs_before
    # same seed: identical hash, allowed without --refreeze
    B.build(dst, seed=11, n_per_type=4, render_pdf=False)
    assert (dst / frozen.FROZEN_NAME).read_text() == before
    # explicit refreeze overwrites
    B.build(dst, seed=12, n_per_type=4, render_pdf=False, refreeze=True)
    assert (dst / frozen.FROZEN_NAME).read_text() != before
    assert frozen.load_split("test", dst)


def test_committed_test_split_is_frozen(corpus_dir):
    assert (corpus_dir / frozen.FROZEN_NAME).exists()
    assert len(frozen.load_split("test", corpus_dir)) > 0


def test_relabelling_all_docs_as_dev_is_detected(small, tmp_path):
    dst = _copy(small, tmp_path)
    sp = json.loads((dst / "splits.json").read_text())
    (dst / "splits.json").write_text(json.dumps({d: "dev" for d in sp}))
    with pytest.raises(frozen.FrozenError):
        frozen.load_split("dev", dst)
    with pytest.raises(frozen.FrozenError):
        frozen.load_split("test", dst)


def test_swapping_a_dev_and_a_test_doc_is_detected(small, tmp_path):
    dst = _copy(small, tmp_path)
    sp = json.loads((dst / "splits.json").read_text())
    a = next(d for d, s in sorted(sp.items()) if s == "dev")
    b = next(d for d, s in sorted(sp.items()) if s == "test")
    sp[a], sp[b] = "test", "dev"
    (dst / "splits.json").write_text(json.dumps(sp))
    with pytest.raises(frozen.FrozenError):
        frozen.load_split("dev", dst)
    with pytest.raises(frozen.FrozenError):
        frozen.load_split("test", dst)


def test_doc_split_field_must_match_requested_split(small, tmp_path):
    dst = _copy(small, tmp_path)
    sp = json.loads((dst / "splits.json").read_text())
    a = next(d for d, s in sorted(sp.items()) if s == "dev")
    p = dst / "docs" / f"{a}.json"
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc["split"] = "test"
    p.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(frozen.FrozenError):
        frozen.load_split("dev", dst)


@pytest.mark.parametrize("content", ["", "\n", "garbage", "sha256:abc\tn_docs=1\n", "sha256:" + "0" * 64 + "\tn_docs=x\n",
                                     "sha256:" + "0" * 64 + "\tn_docs=3\nonly-one-id\n"])
def test_malformed_frozen_file_raises_frozen_error(small, tmp_path, content):
    dst = _copy(small, tmp_path)
    (dst / frozen.FROZEN_NAME).write_text(content)
    for name in ("dev", "test"):
        with pytest.raises(frozen.FrozenError):
            frozen.load_split(name, dst)
