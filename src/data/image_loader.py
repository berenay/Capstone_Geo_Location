"""Görselleri doğrular ve model için RGB biçiminde açar."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, UnidentifiedImageError


def load_rgb_image(path: Path) -> Image.Image:
    """Bozuk/desteklenmeyen görseller için açıklayıcı hata vererek RGB yükler."""
    path = Path(path)
    try:
        with Image.open(path) as source:
            source.verify()
        with Image.open(path) as source:
            return source.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Görsel açılamadı veya desteklenmiyor: {path}\nAyrıntı: {exc}") from exc


def inspect_image(path: Path) -> dict[str, object]:
    """Görselin açılabildiğini doğrular ve temel bilgilerini döndürür."""
    image = load_rgb_image(path)
    return {
        "width": image.width,
        "height": image.height,
        "format": Path(path).suffix.lstrip(".").upper(),
        "mode": image.mode,
    }

