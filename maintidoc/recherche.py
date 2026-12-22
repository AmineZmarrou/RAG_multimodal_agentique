"""Lecture PostgreSQL et classement hybride sur le périmètre demandé."""
import re
from collections import namedtuple
from .auth.users import transaction
from .classement import disponible, encoder_bge, fusion_rrf, reclasser
from .tableaux import lignes_defauts, nombre_clignotements

Resultat = namedtuple("Resultat", "id contenu type page chemin document_id version nom "
                     "element_id equipement nb_mots dense lexical")

VISIBLE = """
    document_id IS NOT NULL
    AND document_version IS NOT NULL
    AND element_id IS NOT NULL
    AND access_groups && %s::text[]
"""


def liste_documents(db_url, utilisateur):
    with transaction(db_url, utilisateur, administration=False) as cur:
        cur.execute(
            f"""
            SELECT DISTINCT
                document_id,
                document_version,
                document_name,
                equipment_type
            FROM public.documents_multimodaux
            WHERE {VISIBLE}
            ORDER BY document_id, document_version
            """,
            (utilisateur.groupes,)
        )

        return {
            (doc_id, version): (name, equipment)
            for doc_id, version, name, equipment
            in cur.fetchall()
        }


def rechercher_sources(requete, types, limite, *, db_url, selection, modele, utilisateur,
                       encoder=encoder_bge):
    image = types == ["image"]
    bge = not image and disponible("bge")
    if bge:
        vecteur = encoder(requete)
    else:
        vecteur = modele().encode(requete[:300]).tolist()

    # Mots génériques à ignorer

    stop = set(
        """
        quel quelle quels quelles sont est dans pour
        avec selon cette cet ces des les une aux
        par sur sous sans entre qui que quoi dont
        pas plus très tout tous toute toutes son ses
        leur leurs fait peut être avoir cite page
        pages manuel notice section tableau tableaux
        figure figures image images schéma schémas
        schema schemas diagramme diagrammes photo
        photos visuel visuels affiche voir montre
        explique donne valeur valeurs minimale maximale
        minimum maximum
        """.split()
    )

    mots = sorted({
        mot
        for mot in re.findall(
            r"[^\W_]+",
            requete.lower()
        )
        if len(mot) >= 3 and mot not in stop
    })

    # Construction des paramètres SQL

    filtre = ""

    params = [
        mots,
        utilisateur.groupes,
        types
    ]

    # Filtrer sur un document précis si sélectionné

    if selection is not None:
        filtre = """
            AND document_id = %s
            AND document_version = %s
        """

        params.extend(selection)

    taille = max(12, limite)
    params.extend([str(vecteur), taille, taille])
    colonne = "embedding_bge" if bge else "embedding"

    # Le filtrage des droits et de la version précède les deux classements.
    sql = f"""
        WITH autorises AS (
            SELECT id, content, doc_type, page_num, image_path, document_id,
                   document_version, document_name, element_id, equipment_type,
                   (SELECT count(*) FROM unnest(%s::text[]) AS terme(mot)
                    WHERE strpos(lower(content), terme.mot) > 0) AS nb_mots,
                   {colonne} AS vecteur
            FROM public.documents_multimodaux
            WHERE {VISIBLE} AND doc_type = ANY(%s) {filtre}
        ), distances AS (
            SELECT *, vecteur <=> %s::vector AS distance FROM autorises
        ), rangs AS (
            SELECT *,
                row_number() OVER (ORDER BY distance NULLS LAST, id) AS dense,
                row_number() OVER (ORDER BY nb_mots DESC, distance NULLS LAST, id) AS lexical
            FROM distances
        )
        SELECT id, content, doc_type, page_num, image_path, document_id,
               document_version, document_name, element_id, equipment_type,
               nb_mots, CASE WHEN distance IS NOT NULL THEN dense END, lexical
        FROM rangs
        WHERE (dense <= %s AND distance IS NOT NULL) OR (lexical <= %s AND nb_mots > 0)
    """
    with transaction(db_url, utilisateur, administration=False) as cur:
        cur.execute(sql, params)
        resultats = [Resultat(*r) for r in cur.fetchall()]

    lexical = sorted((r for r in resultats if r.nb_mots and r.lexical <= taille),
                     key=lambda r: r.lexical)
    dense = sorted((r for r in resultats if r.dense and r.dense <= taille),
                   key=lambda r: r.dense)
    ordre = fusion_rrf([r.id for r in lexical], [r.id for r in dense])
    par_id = {r.id: r for r in resultats}
    rows = [par_id[i] for i in ordre]
    if image and lexical and lexical[0].nb_mots >= 2:
        rows = [r for r in rows if r.nb_mots == lexical[0].nb_mots]

    candidats = []
    for row in rows[:max(8, limite)]:
        source = row._asdict()
        del source["dense"], source["lexical"]
        source["contenu"] = re.sub(r"<br\s*/?\s*>", " ", row.contenu, flags=re.I)
        candidats.append(source)
    if not image and candidats and disponible("reranker"):
        candidats = reclasser(requete, candidats)
    # Préserver la ligne exacte d'un tableau de défauts avant de couper la liste.
    nombre = nombre_clignotements(requete)
    if nombre is not None and not image:
        candidats.sort(key=lambda s: nombre in lignes_defauts(s), reverse=True)
    return candidats[:limite]


def verifier_sources(db_url, utilisateur, sources):
    ids = {s["id"] for s in sources}
    with transaction(db_url, utilisateur, administration=False) as cur:
        cur.execute(f"SELECT id FROM public.documents_multimodaux WHERE {VISIBLE} AND id = ANY(%s)",
                    (utilisateur.groupes, list(ids)))
        if {row[0] for row in cur.fetchall()} != ids:
            raise PermissionError("Source inaccessible.")
