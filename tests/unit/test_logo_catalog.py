"""Clean-artwork import preserves source identity and provides tentative hints."""

import io
import sqlite3
import zipfile

import pytest
from PIL import Image, ImageDraw

from video_logo_masker.core.exceptions import ConfigurationError
from video_logo_masker.identity.catalog import import_kaggle_artwork, suggest_identity


def _image() -> Image.Image:
    image = Image.new("RGB", (32, 32), "white")
    ImageDraw.Draw(image).rectangle((3, 3, 14, 25), fill="black")
    return image


def test_catalog_import_and_identity_hint(tmp_path):
    archive = tmp_path / "logos.zip"
    memory = io.BytesIO()
    image = _image()
    image.save(memory, format="PNG")
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("LogoDatabase.csv", "logoName,fileName\nExample Brand,example.png\n")
        bundle.writestr("Logos/example.png", memory.getvalue())
        bundle.writestr("Logos/broken.jpg", b"broken")
    root = tmp_path / "catalog"
    result = import_kaggle_artwork(archive, root)
    assert result["exemplars"] == 1
    assert import_kaggle_artwork(archive, root)["already_imported"] is True
    with sqlite3.connect(root / "catalog.sqlite") as db:
        assert db.execute("SELECT identity FROM exemplars").fetchone()[0] == "Example Brand"
        asset = db.execute("SELECT path FROM assets").fetchone()[0]
    assert (root / asset).is_file()
    hints = suggest_identity(root, image)
    assert hints[0]["identity"] == "Example Brand"
    assert hints[0]["visual_similarity"] == 1.0
    with zipfile.ZipFile(archive, "a") as bundle:
        bundle.writestr("new.txt", "another archive version")
    with pytest.raises(ConfigurationError, match="different archive version"):
        import_kaggle_artwork(archive, root)


def test_catalog_missing_is_explicit(tmp_path):
    with pytest.raises(ConfigurationError, match="does not exist"):
        suggest_identity(tmp_path / "missing", _image())
