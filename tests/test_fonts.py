import os
import pytest

from src.generator import render


def _pinned_fonts_present():
    try:
        for key in render.FONTS:
            render.font_file(key, 0)
        return True
    except render.FontIntegrityError:
        return False


needs_pinned_fonts = pytest.mark.skipif(not _pinned_fonts_present(),
                                        reason="the pinned font files (exact sha256) are not installed on this machine")


@needs_pinned_fonts
def test_fonts_have_full_az_glyph_coverage_and_distinct_schwa():
    rep = render.font_report()
    families = {k.split(":")[0] for k in rep}
    assert len(families) >= 2
    for k, v in rep.items():
        assert v["missing"] == [], (k, v["missing"])
        assert v["schwa_distinct_from_o_e"], k
    for ch in "əığşçöüƏİĞŞÇÖÜ₼":
        assert ch in render.REQUIRED_GLYPHS


def test_every_template_uses_a_covered_font():
    fams = {render.PROFILES[t]["font"] for t in render.PROFILES}
    assert len(fams) >= 2
    assert fams <= set(render.FONTS)


@needs_pinned_fonts
def test_font_sha256_is_pinned(monkeypatch):
    for key in render.FONTS:
        assert render._sha(render.font_file(key, 0)) == render.FONT_LOCK[f"{key}:0"]
    monkeypatch.setattr(render, "_RESOLVED", {})
    monkeypatch.setitem(render.FONT_LOCK, "serif:0", "0" * 64)
    with pytest.raises(render.FontIntegrityError):
        render.font_file("serif", 0)


def test_outline_check_catches_composite_copy_of_o():
    """Inconsolata's schwa is a composite reusing O; the decomposing-pen check must flag it."""
    import json
    from pathlib import Path

    from fontTools.pens.recordingPen import DecomposingRecordingPen
    from fontTools.ttLib import TTFont
    env_path = os.environ.get("INCONSOLATA_TTF")
    if not env_path or not Path(env_path).is_file():
        pytest.skip("set INCONSOLATA_TTF to a local Inconsolata-Regular.ttf to run this check")
    path = Path(env_path)
    tt = TTFont(path)
    gs, cm = tt.getGlyphSet(), tt.getBestCmap()

    def outline(ch):
        pen = DecomposingRecordingPen(gs)
        gs[cm[ord(ch)]].draw(pen)
        return json.dumps(pen.value)
    assert outline("Ə") == outline("O")  # the plain RecordingPen reports them as different; this one does not
