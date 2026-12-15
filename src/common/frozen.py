"""Frozen-test guard (mirrors the az-ner frozen-test rule).

FROZEN_TEST.sha256 stores the sha256 over the sorted list of (doc_id, sha256 of the doc JSON file bytes)
of the test split, the document count, and the sorted list of frozen test doc ids. Both splits are
integrity-checked on load:

* `load_split("test")` recomputes the hash and raises unless the frozen file exists and matches;
* `load_split("dev")` verifies the same frozen hash over the test ids implied by splits.json (so a relabelled
  or swapped splits.json cannot leak test documents into dev), checks that dev and the frozen id list are
  disjoint, and that every loaded document says it belongs to the requested split.

Any malformed frozen file raises FrozenError. Overwriting the frozen file needs an explicit `refreeze`
(CLI flag --refreeze).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "data" / "synth"
FROZEN_NAME = "FROZEN_TEST.sha256"


class FrozenError(RuntimeError):
    pass


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def split_hash(docs_dir: Path, doc_ids) -> str:
    h = hashlib.sha256()
    for d in sorted(doc_ids):
        h.update(f"{d}\t{file_sha256(Path(docs_dir) / (d + '.json'))}\n".encode())
    return h.hexdigest()


def read_frozen(data_dir: Path):
    """Return (digest, n_docs, ids) or None if the file does not exist. Raises FrozenError if malformed."""
    f = Path(data_dir) / FROZEN_NAME
    if not f.exists():
        return None
    try:
        lines = f.read_text(encoding="utf-8").splitlines()
        head = lines[0].split("\t")
        if not head[0].startswith("sha256:") or len(head[0]) != len("sha256:") + 64:
            raise ValueError("bad digest")
        digest = head[0][len("sha256:"):]
        int(digest, 16)
        n = int(head[1].split("=")[1])
        ids = [x for x in lines[1:] if x]
        if len(ids) != n:
            raise ValueError("id list length differs from n_docs")
    except (IndexError, ValueError, UnicodeDecodeError) as e:
        raise FrozenError(f"malformed {FROZEN_NAME}: {e}") from e
    return digest, n, ids


def read_frozen_digest(data_dir: Path):
    r = read_frozen(data_dir)
    return None if r is None else r[0]


def write_frozen(data_dir: Path, digest: str, ids) -> None:
    ids = sorted(ids)
    (Path(data_dir) / FROZEN_NAME).write_text(f"sha256:{digest}\tn_docs={len(ids)}\n" + "".join(i + "\n" for i in ids))


def load_split(name: str, data_dir: Path | str | None = None) -> list[dict]:
    """Return the list of document dicts of split `name` ("dev" or "test")."""
    data_dir = Path(data_dir) if data_dir else DEFAULT_DIR
    if name not in ("dev", "test"):
        raise ValueError("split must be 'dev' or 'test'")
    fr = read_frozen(data_dir)
    if fr is None:
        raise FrozenError(f"{FROZEN_NAME} is missing: refusing to read any split before the test split is frozen")
    digest, _, frozen_ids = fr
    try:
        splits = json.loads((data_dir / "splits.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise FrozenError(f"cannot read splits.json: {e}") from e
    docs_dir = data_dir / "docs"
    test_ids = sorted(d for d, s in splits.items() if s == "test")
    if test_ids != sorted(frozen_ids):
        raise FrozenError("splits.json disagrees with the frozen test id list (documents moved between splits?)")
    try:
        got = split_hash(docs_dir, test_ids)
    except FileNotFoundError as e:
        raise FrozenError(f"test document missing: {e}") from e
    if got != digest:
        raise FrozenError("test split hash mismatch: the frozen test documents were modified "
                          f"(expected {digest[:12]}..., got {got[:12]}...)")
    ids = test_ids if name == "test" else sorted(d for d, s in splits.items() if s == "dev")
    if name == "dev" and set(ids) & set(frozen_ids):
        raise FrozenError("dev and frozen test ids overlap")
    out = []
    for d in ids:
        try:
            doc = json.loads((docs_dir / f"{d}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise FrozenError(f"cannot read document {d}: {e}") from e
        if doc.get("split") != name or doc.get("doc_id") != d:
            raise FrozenError(f"document {d} claims split {doc.get('split')!r}, requested {name!r}")
        out.append(doc)
    return out
