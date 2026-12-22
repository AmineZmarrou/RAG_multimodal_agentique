"""Télécharger les modèles ONNX à des révisions fixes, sans transmettre le corpus."""
import hashlib
import json
import shutil
from urllib.request import urlopen

from .config import ROOT

DOSSIER = ROOT / "data/modeles"
MODELES = {
    "reranker": ("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
                 "1427fd652930e4ba29e8149678df786c240d8825", "model_quint8_avx2.onnx"),
    "bge": ("Xenova/bge-m3", "4de13258303883538bd53b696b452bf8099f0858", "model_int8.onnx"),
}


def empreinte(fichier):
    with fichier.open("rb") as flux:
        return hashlib.file_digest(flux, "sha256").hexdigest()


def main():
    for nom, (repo, revision, poids) in MODELES.items():
        dossier = DOSSIER / nom
        dossier.mkdir(parents=True, exist_ok=True)
        with urlopen(f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true",
                     timeout=30) as flux:
            fichiers = {f["rfilename"]: f for f in json.load(flux)["siblings"]}
        for chemin in ("tokenizer.json", f"onnx/{poids}"):
            cible = dossier / chemin.split("/")[-1]
            attendu = fichiers[chemin]["lfs"]["sha256"]
            if not cible.is_file() or empreinte(cible) != attendu:
                temporaire = cible.with_suffix(".part")
                url = f"https://huggingface.co/{repo}/resolve/{revision}/{chemin}"
                with urlopen(url, timeout=120) as source, temporaire.open("wb") as sortie:
                    shutil.copyfileobj(source, sortie, 1024 * 1024)
                if empreinte(temporaire) != attendu:
                    raise ValueError(f"Empreinte invalide pour {cible.name}")
                temporaire.replace(cible)
            print(nom, cible.name, "OK", flush=True)


if __name__ == "__main__":
    main()
