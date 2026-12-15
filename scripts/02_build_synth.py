#!/usr/bin/env python
"""Build the synthetic corpus (step 2). Thin CLI over src.generator.build.

Default: refuses to overwrite an existing data/synth/FROZEN_TEST.sha256 with a different hash.
--refreeze: deliberately overwrite the frozen test hash (the test split changes).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.generator.build import DEFAULT_SEED, FrozenExistsError, build  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data" / "synth"))
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--n-per-type", type=int, default=40)
    ap.add_argument("--no-pdf", action="store_true", help="skip PDF rendering and text-layer verification")
    ap.add_argument("--refreeze", action="store_true",
                    help="overwrite an existing FROZEN_TEST.sha256 (required if the test split changed)")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    try:
        m = build(a.out, a.seed, a.n_per_type, render_pdf=not a.no_pdf, refreeze=a.refreeze, verbose=a.verbose)
    except FrozenExistsError as e:
        print("REFUSED:", e, file=sys.stderr)
        sys.exit(2)
    print(f"docs={m['n_docs']} pages={m['n_pages']} frozen_test_sha256={m['frozen_test_sha256']}")
    print("pdf_check:", m["pdf_check"])


if __name__ == "__main__":
    main()
