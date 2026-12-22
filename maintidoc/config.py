"""Chemins et modèles partagés par le serveur et la ligne de commande."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = ROOT / "data" / "pdfs"
IMAGE_DIR = ROOT / "extracted_images"
CLIP_MODEL_NAME = "clip-ViT-B-32"
LLM_MODEL = "qwen2.5:1.5b"


def pdf_local(nom):
    """Chercher un original par nom simple, y compris dans l'ancien dossier."""
    if not nom or Path(nom).name != nom or not nom.lower().endswith(".pdf"):
        return None
    for dossier in (PDF_DIR, ROOT):
        chemin = (dossier / nom).resolve()
        if chemin.parent == dossier and chemin.is_file():
            return chemin
    return None
