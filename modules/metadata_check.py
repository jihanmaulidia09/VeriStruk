import logging
from typing import Any
from PIL import ExifTags, Image

logger = logging.getLogger(__name__)


def extract_exif_metadata(pil_img: Image.Image, raw_bytes: bytes | None = None) -> dict[str, Any]:
    """Mengekstrak metadata EXIF (JPEG), Info Chunks (PNG/WEBP), dan jejak biner editor grafis manual."""
    metadata_info: dict[str, str] = {}
    suspicious_software = [
        "photoshop", "gimp", "canva", "picsart", "corel",
        "figma", "illustrator", "lightroom", "snapseed", "pixellab", "affinity photo",
    ]
    detected_editor: str | None = None

    # 1. Periksa EXIF standar (umum pada JPG/JPEG)
    try:
        exif = pil_img.getexif()
        if exif:
            for tag, value in exif.items():
                decoded = ExifTags.TAGS.get(tag, tag)
                if decoded in ("Software", "Make", "Model", "DateTime", "Artist", "HostComputer", "ImageDescription"):
                    val_str = str(value).strip()
                    if val_str:
                        metadata_info[str(decoded)] = val_str
                        for app_name in suspicious_software:
                            if app_name in val_str.lower():
                                detected_editor = val_str
                                break
    except Exception as exc:
        logger.warning("Gagal membaca tag EXIF citra: %s", exc)

    # 2. Periksa Info Chunks (umum pada PNG/WEBP)
    try:
        if hasattr(pil_img, "info") and isinstance(pil_img.info, dict):
            for key, val in pil_img.info.items():
                if key in ("Software", "Comment", "Description", "Author", "Creation Time", "Source"):
                    val_str = str(val).strip()[:300]
                    if val_str:
                        metadata_info[str(key)] = val_str
                        for app_name in suspicious_software:
                            if app_name in val_str.lower():
                                detected_editor = val_str
                                break
    except Exception as exc:
        logger.warning("Gagal membaca info chunk citra: %s", exc)

    # 3. Periksa header/tail biner file untuk mendeteksi jejak software grafis manual (mis. Canva, Photoshop)
    if raw_bytes:
        try:
            header_slice = raw_bytes[:300_000].lower()
            tail_slice = raw_bytes[-150_000:].lower() if len(raw_bytes) > 300_000 else b""
            combined = header_slice + b" " + tail_slice

            binary_editors = {
                b"canva": "Canva",
                b"adobe photoshop": "Adobe Photoshop",
                b"gimp": "GIMP",
                b"picsart": "PicsArt",
                b"coreldraw": "CorelDRAW",
                b"figma": "Figma",
                b"adobe illustrator": "Adobe Illustrator",
                b"lightroom": "Adobe Lightroom",
                b"snapseed": "Snapseed",
                b"pixellab": "PixelLab",
                b"affinity photo": "Affinity Photo",
            }
            for marker, label in binary_editors.items():
                if marker in combined:
                    metadata_info["Binary_Editor_Trace"] = label
                    if detected_editor is None:
                        detected_editor = f"{label} (Metadata Biner File)"
                    break
        except Exception as exc:
            logger.warning("Gagal memindai jejak editor biner: %s", exc)

    return {
        "data": metadata_info,
        "is_edited_by_software": detected_editor is not None,
        "editor_name": detected_editor,
    }
