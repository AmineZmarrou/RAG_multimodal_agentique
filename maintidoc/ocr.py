"""Lecture locale des pages numérisées avec le moteur Tesseract de PyMuPDF."""
import math
import os
from pathlib import Path

import pymupdf

from .config import ROOT

MODES = {
    "auto": "Automatique",
    "force": "Toutes les pages",
    "off": "Désactivé",
}


def dossier_modeles():
    dossier = Path(os.getenv("TESSDATA_PREFIX") or ROOT / "data" / "tessdata")
    if not all((dossier / f"{lang}.traineddata").is_file() for lang in ("fra", "eng")):
        raise ValueError(
            "Modèles OCR français et anglais introuvables. Exécutez "
            "python -m maintidoc.installer_ocr ou vérifiez TESSDATA_PREFIX."
        )
    return str(dossier.resolve())


def _scan_probable(page, texte):
    # Un numéro ou un court en-tête peut être la seule couche de texte du scan.
    if not texte or texte.count("\ufffd") > len(texte) * 0.15:
        return True
    if sum(c.isalnum() for c in texte) >= 60:
        return False
    surface = page.rect.get_area()
    return any(
        pymupdf.Rect(image["bbox"]).get_area() >= surface * 0.30
        for image in page.get_image_info()
    )


def lire_page(page, mode="auto"):
    """Retourner le texte et son origine sans dupliquer la couche native."""
    if mode not in MODES:
        raise ValueError("Mode OCR inconnu.")
    natif = page.get_text("text").replace("\x00", " ").strip()
    if mode == "off" or (mode == "auto" and not _scan_probable(page, natif)):
        return natif, False

    # Limiter la surface de rendu à environ 12 millions de pixels.
    dpi = min(300, int(72 * math.sqrt(12_000_000 / max(page.rect.get_area(), 1))))
    if dpi < 36:
        raise ValueError(f"Page {page.number + 1} trop grande pour l’OCR.")
    try:
        couche = page.get_textpage_ocr(
            language="fra+eng", tessdata=dossier_modeles(), dpi=dpi, full=True
        )
        texte = page.get_text("text", textpage=couche).replace("\x00", " ").strip()
    except (RuntimeError, OSError) as erreur:
        raise ValueError(
            f"Échec de l’OCR page {page.number + 1}. Vérifiez les modèles Tesseract."
        ) from erreur
    return (texte, True) if texte else (natif, False)
