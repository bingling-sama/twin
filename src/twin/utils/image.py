import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tiff"}


def load_image(path: str | Path) -> Image.Image | None:
    """Safely load an image from path. Returns None if file missing/corrupt.

    Preserves RGBA transparency for Minecraft skins/capes and transparent images;
    converts opaque formats (JPEG, grayscale, CMYK) to RGB.
    """
    try:
        img = Image.open(path)
        img.load()
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            return img.convert("RGBA")
        if img.mode != "RGB":
            return img.convert("RGB")
        return img
    except Exception:
        logger.warning("Failed to load image: %s", path, exc_info=True)
        return None


def load_images(paths: list, max_workers: int = 8) -> tuple[list[Image.Image], list, list]:
    """Load a batch of images in parallel. Returns (valid_images, valid_paths, failed_paths)."""
    if not paths:
        return [], [], []

    if len(paths) <= 4:
        imgs = []
        ok = []
        failed = []
        for p in paths:
            img = load_image(p)
            if img is not None:
                imgs.append(img)
                ok.append(p)
            else:
                failed.append(p)
        return imgs, ok, failed

    with ThreadPoolExecutor(max_workers=min(max_workers, len(paths))) as executor:
        results = list(executor.map(load_image, paths))

    imgs = []
    ok = []
    failed = []
    for p, img in zip(paths, results):
        if img is not None:
            imgs.append(img)
            ok.append(p)
        else:
            failed.append(p)
    return imgs, ok, failed


def iter_image_files(directory: Path) -> list[Path]:
    """Return sorted list of image files in a directory."""
    return sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
