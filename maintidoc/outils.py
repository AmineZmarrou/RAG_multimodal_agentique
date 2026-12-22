"""Outils LangChain liés à la recherche de la requête en cours."""
import re

from langchain_core.tools import tool


def demande_affichage_image(question):
    """Réserver l'affichage direct aux demandes sans explication."""
    q = question.casefold().strip()
    return bool(
        re.search(r"\b(?:montre[rz]?|affiche[rz]?|voir|visualise[rz]?)\b", q)
        and re.search(r"\b(?:images?|photos?|sch[eé]mas?|figures?|diagrammes?|visuels?|illustrations?)\b", q)
        and not re.search(
            r"\b(?:expl\w*|d[ée]cri\w*|analys\w*|interpr[ée]t\w*|compar\w*|"
            r"signifi\w*|indiqu\w*|pourquoi|comment|que|quoi|quel(?:le)?s?|"
            r"r[ée]sum\w*|identifi\w*|pr[ée]cis\w*|tableaux?)\b", q
        )
    )


def routeur_agentique_langchain(question, rechercher_sources):
    @tool
    def chercher_texte(requete: str) -> list:
        """Recherche les passages textuels des manuels."""

        return rechercher_sources(
            requete,
            ["texte"],
            3
        )


    @tool
    def chercher_tableaux(requete: str) -> list:
        """Recherche les tableaux et les passages associés."""

        resultats_tableaux = rechercher_sources(
            requete,
            ["tableau"],
            2
        )

        textes = rechercher_sources(
            requete,
            ["texte"],
            2
        )

        candidats = resultats_tableaux + textes
        # Les tableaux sans bordures sont souvent indexés comme texte.
        if any(s["nb_mots"] >= 2 for s in candidats):
            candidats = [s for s in candidats if s["nb_mots"] > 0]
        return sorted(candidats, key=lambda s: s.get("score_tri", s["nb_mots"]), reverse=True)


    @tool
    def chercher_images(requete: str) -> list:
        """Recherche les images et les schémas du manuel."""

        return rechercher_sources(
            requete,
            ["image"],
            2
        )


    if demande_affichage_image(question):
        return [chercher_images]

    q = question.lower()

    outils = []

    mots_tableaux = (
        "tableau",
        "table",
        "résultat",
        "valeur",
        "chiffre",
        "score",
        "bleu",
        "performance",
        "seuil",
        "heure",
        "consommation",
        "puissance",
        "minimum",
        "maximum",
        "minimale",
        "maximale",
        "clignotement"
    )

    mots_images = (
        "image",
        "photo",
        "schéma",
        "schema",
        "figure",
        "architecture",
        "montre",
        "affiche",
        "diagramme",
        "visuel",
        "coupe"
    )

    mots_texte = (
        "principe",
        "explique",
        "comment",
        "quoi",
        "attention",
        "composant",
        "procédure",
        "cavitation"
    )

    if any(mot in q for mot in mots_tableaux):
        outils.append(chercher_tableaux)

    if any(mot in q for mot in mots_images):
        outils.append(chercher_images)

    if not outils or any(
        mot in q for mot in mots_texte
    ):
        outils.append(chercher_texte)

    return outils
