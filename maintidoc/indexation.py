import os
import re

from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import psycopg2
import pymupdf
from sentence_transformers import SentenceTransformer

from .config import CLIP_MODEL_NAME, IMAGE_DIR, ROOT, pdf_local
from .auth.users import transaction
from .auth.permissions import verifier_session
from .extraction import extract_rows
from .classement import disponible, encoder_bge

INSERT_DOCUMENT = """
INSERT INTO public.documents_multimodaux (
    content,
    doc_type,
    page_num,
    image_path,
    embedding,
    document_id,
    document_name,
    document_version,
    equipment_type,
    element_id,
    access_groups,
    embedding_bge
)
VALUES (
    %s,
    %s,
    %s,
    %s,
    %s::vector,
    %s,
    %s,
    %s,
    %s,
    %s,
    %s::text[],
    %s::vector
)
"""


def default_id(name):
    """Génère un identifiant à partir du nom du PDF."""

    return re.sub(
        r"[^a-z0-9_-]+",
        "_",
        Path(name).stem.lower()
    ).strip("_")[:100]


def index_pdf(
    pdf_path,
    clip_model=None,
    *,
    utilisateur,
    groupe="techniciens",
    ocr="auto",
    document_id=None,
    document_name=None,
    document_version="v1.0",
    equipment_type=None,
    replace_existing=False
):
    # Connexion PostgreSQL
    db_url = os.getenv("DATABASE_URL")

    if not db_url:
        raise ValueError(
            "La variable DATABASE_URL est absente."
        )

    if not utilisateur.responsable or groupe not in utilisateur.groupes:
        raise PermissionError("Indexation réservée aux responsables.")
    with transaction(db_url, utilisateur):
        pass

    # Accepter les anciens chemins à la racine et les noms simples.
    chemin = Path(pdf_path)
    if not chemin.exists() and chemin.parent in (Path("."), ROOT):
        pdf_path = pdf_local(chemin.name) or chemin

    # Récupération des métadonnées
    name = (
        document_name
        if document_name is not None
        else Path(pdf_path).name
    ).strip()

    doc_id = (
        document_id
        if document_id is not None
        else default_id(name)
    ).strip()

    version = (document_version or "").strip()

    equipment = (equipment_type or "").strip()

    # Validation des métadonnées
    if not re.fullmatch(
        r"[a-zA-Z0-9_-]{1,100}",
        doc_id
    ):
        raise ValueError(
            "Identifiant invalide. Utilisez des lettres "
            "sans accents, des chiffres, des tirets ou _."
        )

    if not re.fullmatch(
        r"[a-zA-Z0-9_.-]{1,40}",
        version
    ):
        raise ValueError(
            "Version invalide. Exemple : v1.0"
        )

    if not name or not equipment or len(equipment) > 120:
        raise ValueError(
            "Renseignez le nom et le type d'équipement."
        )

    # Chargement de CLIP
    if clip_model is None:
        clip_model = SentenceTransformer(
            CLIP_MODEL_NAME
        )

    # Création du dossier des images
    IMAGE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Dossier unique pour chaque indexation
    batch = IMAGE_DIR / uuid4().hex

    with TemporaryDirectory(dir=IMAGE_DIR) as temp:
        folder = Path(temp) / "png"

        folder.mkdir()

        # Extraction avant modification de la base
        with pymupdf.open(pdf_path) as pdf:
            if not pdf.is_pdf or pdf.needs_pass:
                raise ValueError(
                    "Choisissez un PDF lisible "
                    "et sans mot de passe."
                )

            rows = list(
                extract_rows(
                    pdf,
                    folder,
                    batch,
                    clip_model,
                    ocr=ocr
                )
            )

        if not rows:
            raise ValueError(
                "Aucun élément exploitable. "
                "L'index existant est conservé."
            )

        # Calcul local avant de prendre les verrous de la transaction.
        vecteurs_bge = {}
        if disponible("bge"):
            for contenu, type_doc, _, _, _, identifiant in rows:
                if type_doc in ("texte", "tableau"):
                    vecteurs_bge[identifiant] = str(encoder_bge(contenu))

        # Transaction PostgreSQL
        with closing(
            psycopg2.connect(db_url)
        ) as conn, conn, conn.cursor() as cur:
            verifier_session(cur, utilisateur, administration=True)
            # Éviter deux indexations simultanées
            # du même document et de la même version

            cur.execute(
                """
                SELECT pg_advisory_xact_lock(
                    hashtext(%s),
                    hashtext(%s)
                )
                """,
                (doc_id, version)
            )

            # Vérifier si cette version existe déjà

            cur.execute(
                """
                SELECT DISTINCT access_groups
                FROM public.documents_multimodaux
                WHERE document_id = %s
                AND document_version = %s
                """,
                (doc_id, version)
            )

            previous = cur.fetchall()

            if previous:
                if not replace_existing:
                    raise ValueError(
                        "Cette version existe déjà. "
                        "Confirmez le remplacement "
                        "ou changez la version."
                    )

                if any(
                    groups != [groupe]
                    for (groups,) in previous
                ):
                    raise ValueError(
                        "Cette version possède des droits "
                        "différents. Remplacement refusé."
                    )

                # Remplacer uniquement la version choisie

                cur.execute(
                    """
                    DELETE FROM public.documents_multimodaux
                    WHERE document_id = %s
                    AND document_version = %s
                    AND access_groups = %s::text[]
                    """,
                    (
                        doc_id,
                        version,
                        [groupe]
                    )
                )

            # Insertion de tous les éléments avec métadonnées

            for (
                content,
                kind,
                page,
                path,
                vector,
                element
            ) in rows:
                cur.execute(
                    INSERT_DOCUMENT,
                    (
                        content,
                        kind,
                        page,
                        path,
                        str(vector),
                        doc_id,
                        name,
                        version,
                        equipment,
                        element,
                        [groupe],
                        vecteurs_bge.get(element)
                    )
                )

            # Enregistrement définitif des images
            if any(row[3] for row in rows):
                folder.rename(batch)

    # Retourner les statistiques à Streamlit

    counts = Counter(row[1] for row in rows)
    counts["pages_ocr"] = len({row[2] for row in rows if row[5].startswith("ocr_")})
    return dict(counts)
