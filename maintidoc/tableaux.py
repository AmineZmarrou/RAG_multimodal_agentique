"""Extraire les bornes explicitement associées à une grandeur du manuel."""

import re
from .config import pdf_local

import pymupdf


_TITRE_DEFAUTS = "Tableau des défauts de fonctionnement"


def lignes_defauts(source):
    """Associer chaque nombre de clignotements au libellé qui le précède."""
    _, titre, suite = source["contenu"].partition(_TITRE_DEFAUTS)
    if not titre:
        return {}
    bloc = suite.partition("Informations connexes")[0]
    lignes = {}
    morceaux = []
    for ligne in bloc.splitlines():
        ligne = ligne.strip()
        signal = re.fullmatch(r"(\d+)\s+clignotements?", ligne, re.I)
        if not signal:
            if ligne:
                morceaux.append(ligne)
            continue
        # Un même défaut peut figurer dans les deux colonnes de couleur.
        if morceaux:
            nombre = int(signal[1])
            lignes.setdefault(nombre, []).append(" ".join(morceaux))
            morceaux.clear()
    return lignes


def nombre_clignotements(question):
    nombres = {"un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4}
    correspondances = re.findall(
        r"\b(\d{1,3}|un|une|deux|trois|quatre)\s+clignotements?\b",
        question.casefold(),
    )
    if len(correspondances) == 1:
        valeur = correspondances[0]
        return int(valeur) if valeur.isdigit() else nombres[valeur]
    return None


def tableau_original(source, titres=()):
    """Retrouver un tableau à lignes horizontales dans le PDF local correspondant."""
    try:
        chemin = pdf_local(source["nom"])
        if chemin is None:
            return None
        with pymupdf.open(chemin) as pdf:
            if pdf.needs_pass or not 1 <= source["page"] <= len(pdf):
                return None
            page = pdf[source["page"] - 1]
            extrait = " ".join(source["contenu"].split())
            if not extrait or extrait not in " ".join(page.get_text().split()):
                return None

            lignes = [
                d for d in page.get_drawings()
                if d["rect"].height < 2 and d["rect"].width > 30
            ]
            if not lignes:
                return None
            for zone in page.cluster_drawings(drawings=lignes, y_tolerance=50):
                texte = " ".join(page.get_text(clip=zone).split())
                if titres:
                    if not all(t in texte for t in titres) or not _BORNES.search(texte):
                        continue
                else:
                    # Inclure l'en-tête illustré, séparé du corps par une grande cellule.
                    if "clignotement" not in texte or texte not in extrait:
                        continue
                    entetes = [
                        r for r in page.search_for(_TITRE_DEFAUTS)
                        if zone.x0 - 3 <= r.x0 < zone.x1 and 0 < zone.y0 - r.y1 < 100
                    ]
                    if not entetes:
                        continue
                    zone.y0 = max(r.y0 for r in entetes) - 2
                if zone.get_area() < 900_000:
                    return page.get_pixmap(clip=zone, dpi=180, annots=False).tobytes("png")
    except (OSError, ValueError, RuntimeError, pymupdf.FileDataError):
        return None
    return None


_BORNES = re.compile(
    r"\bmin(?:imum|imale?)?\.?\s*:?\s*(-?\d+(?:[.,]\d+)?)\s*([a-zA-Z°%µΩ]+)"
    r"\s+max(?:imum|imale?)?\.?\s*:?\s*(-?\d+(?:[.,]\d+)?)\s*\2(?!\w)",
    re.IGNORECASE,
)


def extraire_bornes(question, sources):
    """Conserver la formulation originale et le lien vers chaque extrait."""
    q = " ".join(question.casefold().split())
    if not (re.search(r"\bmin(?:imum|imales?)?\b", q)
            and re.search(r"\bmax(?:imum|imales?)?\b", q)):
        return []

    resultats = []
    for source in sources:
        contenu = " ".join(source["contenu"].replace("|", " ").split())
        for match in _BORNES.finditer(contenu):
            # Chercher le libellé juste avant les valeurs, avec son éventuel qualificatif.
            avant = contenu[:match.start()].rstrip(" :")
            libelle = re.sub(r"\s*\([^()]{1,40}\)$", "", avant)
            mots = libelle.split()
            for taille in range(min(6, len(mots)), 1, -1):
                terme = " ".join(mots[-taille:])
                if re.search(r"(?<!\w)" + re.escape(terme.casefold()) + r"(?!\w)", q):
                    titre = avant[len(libelle) - len(terme):]
                    resultats.append((source, titre, match.group(1), match.group(3), match.group(2)))
                    break
    return resultats
