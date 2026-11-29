"""Labelled contact sheets shared by street, walk and video tools."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


def contact_sheet(paths: list[Path], dest: Path, cols: int = 2,
                  rows: int = 3, labels: list[str] | None = None) -> Path:
    if not paths:
        raise ValueError("contact sheet needs at least one image")
    tile_w, tile_h = 480, 320
    sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), (18, 18, 20))
    draw = ImageDraw.Draw(sheet)
    for index, path in enumerate(paths[: cols * rows]):
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        image.thumbnail((tile_w - 8, tile_h - 24), Image.Resampling.LANCZOS)
        col, row = index % cols, index // cols
        sheet.paste(image, (col * tile_w + 4, row * tile_h + 4))
        label = labels[index] if labels and index < len(labels) else (
            f"{index + 1}: {path.name}")
        draw.text((col * tile_w + 6, row * tile_h + tile_h - 18),
                  label[:78], fill=(230, 230, 235))
    dest.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(dest, format="PNG")
    return dest
