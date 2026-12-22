"""Installer les données linguistiques de Tesseract, sans envoyer de PDF."""
import hashlib
from urllib.request import urlopen

from .config import ROOT

URL = "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/4.1.0"
MODELES = {
    "fra": "ced037562e8c80c13122dece28dd477d399af80911a28791a66a63ac1e3445ca",
    "eng": "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2",
}


def main():
    dossier = ROOT / "data" / "tessdata"
    dossier.mkdir(exist_ok=True, parents=True)
    for langue, attendu in MODELES.items():
        fichier = dossier / f"{langue}.traineddata"
        if not fichier.is_file() or hashlib.sha256(fichier.read_bytes()).hexdigest() != attendu:
            with urlopen(f"{URL}/{fichier.name}", timeout=60) as reponse:
                contenu = reponse.read()
            if hashlib.sha256(contenu).hexdigest() != attendu:
                raise SystemExit(f"Empreinte incorrecte pour {fichier.name}.")
            fichier.write_bytes(contenu)
        print(f"{fichier.name} vérifié")


if __name__ == "__main__":
    main()
