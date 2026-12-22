"""Composants Streamlit de chargement, de sélection et de consultation."""
import hashlib
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import psycopg2
import pymupdf
import streamlit as st
from sentence_transformers import SentenceTransformer

from . import tableaux
from .config import CLIP_MODEL_NAME, IMAGE_DIR
from .generation import reference
from .indexation import default_id, index_pdf
from .recherche import liste_documents, verifier_sources
from .auth.interface import deconnexion, gestion_comptes
from .ocr import MODES
from .classement import disponible


@st.cache_resource
def get_clip_model():
    return SentenceTransformer(
        CLIP_MODEL_NAME
    )


def formulaire(documents, utilisateur):
    if not utilisateur.responsable:
        return
    uploaded_file = st.file_uploader(
        "Charger un PDF multimodal",
        type=["pdf"]
    )

    if uploaded_file is None:
        return

    name = uploaded_file.name

    # Réinitialiser le formulaire si le PDF change

    key = (
        hashlib.sha256(
            uploaded_file.getbuffer()
        ).hexdigest()
        + name
    )

    # Métadonnées

    document_id = st.text_input(
        "Identifiant du document",
        value=default_id(name),
        key="id_" + key,
        max_chars=100
    ).strip()

    version = st.text_input(
        "Version du document",
        value="v1.0",
        key="version_" + key,
        max_chars=40
    ).strip()

    equipment = st.text_input(
        "Type d'équipement",
        placeholder="Ex. Circulateur",
        key="type_" + key,
        max_chars=120
    ).strip()

    st.text(f"📄 Document : {name}")
    ocr = st.selectbox(
        "Lecture OCR · français et anglais", list(MODES),
        format_func=MODES.get, key="ocr_" + key,
        help="Automatique détecte les scans. Toutes les pages relit aussi les PDF "
             "dont la couche de texte est incorrecte. Le traitement reste local.",
    )
    groupe = st.selectbox(
        "Accès au document", ["techniciens", "responsables"],
        format_func=lambda g: "Techniciens et responsables" if g == "techniciens"
        else "Responsables uniquement", key="groupe_" + key,
    )

    pair = (document_id, version)

    exists = pair in documents

    replace = False

    # Vérification des doublons

    if exists:
        st.warning(
            f"Version déjà indexée : "
            f"{documents[pair][0]} "
            f"({document_id}, {version})."
        )

        generation = st.session_state.get(
            "generation",
            0
        )

        replace = st.checkbox(
            "Remplacer uniquement cette version",
            key=(
                f"replace_{key}_{document_id}_"
                f"{version}_{generation}"
            )
        )

    # Bouton d'indexation

    if not st.button(
        "Indexer le PDF dans PGVector",
        width="stretch",
        disabled=exists and not replace
    ):
        return

    # Validation des champs

    if not document_id or not version or not equipment:
        st.warning(
            "Remplissez les trois champs "
            "avant l'indexation."
        )

        return

    # Indexation

    try:
        with st.spinner(
            "Extraction du PDF et indexation…"
        ), TemporaryDirectory() as tmp:
            path = Path(tmp) / "document.pdf"

            path.write_bytes(
                uploaded_file.getbuffer()
            )

            counts = index_pdf(
                utilisateur=utilisateur,
                ocr=ocr,
                groupe=groupe,
                pdf_path=str(path),
                clip_model=get_clip_model(),
                document_id=document_id,
                document_name=name,
                document_version=version,
                equipment_type=equipment,
                replace_existing=replace
            )

    except psycopg2.Error:
        st.error(
            "Échec PostgreSQL. Vérifiez la connexion, "
            "le schéma sql/schema.sql et les vecteurs CLIP et BGE-M3."
        )

    except (
        pymupdf.FileDataError,
        pymupdf.EmptyFileError
    ):
        st.error("PDF vide ou illisible.")

    except ValueError as error:
        st.error(str(error))

    except (OSError, RuntimeError):
        st.error(
            "Vérifiez le fichier PDF, le dossier "
            "extracted_images et la disponibilité de CLIP."
        )

    else:
        st.session_state["generation"] = (
            st.session_state.get("generation", 0) + 1
        )

        st.session_state["index_result"] = (
            pair,
            counts
        )

        st.rerun()


def barre_laterale(db_url, utilisateur):
    with st.sidebar:
        st.subheader("🛠️ MaintiDoc")

        st.text(f"{utilisateur.login} · {utilisateur.role}")
        st.button("Se déconnecter", on_click=deconnexion)
        gestion_comptes(db_url, utilisateur)

        try:
            documents = liste_documents(db_url, utilisateur)

        except (psycopg2.errors.UndefinedColumn, psycopg2.errors.UndefinedTable):
            st.error("Schéma incomplet. Exécutez le script sql/schema.sql.")
            st.stop()

        except psycopg2.OperationalError:
            st.error("Connexion PostgreSQL impossible. Vérifiez DATABASE_URL et le réseau.")
            st.stop()

        except psycopg2.Error:
            st.error("Impossible de lire les documents. Vérifiez les droits PostgreSQL.")

            st.stop()

        if utilisateur.responsable:
            st.header("📄 Document PDF")

        result = st.session_state.pop(
            "index_result",
            None
        )

        # Affichage des statistiques d'indexation

        if result:
            pair, counts = result

            st.success(
                f"✅ {pair[0]} ({pair[1]}) indexé.\n\n"
                f"📝 {counts.get('texte', 0)} passages\n\n"
                f"🔎 {counts.get('pages_ocr', 0)} page(s) avec texte reconnu par OCR\n\n"
                f"📊 {counts.get('tableau', 0)} tableaux\n\n"
                f"🖼️ {counts.get('image', 0)} images"
            )

        formulaire(documents, utilisateur)

        st.divider()

        # Sélection des documents

        st.subheader("🔎 Recherche")
        moteur = "BGE-M3" if disponible("bge") else "CLIP"
        tri = " + mMiniLM" if disponible("reranker") else ""
        st.caption(f"Texte · {moteur} + RRF{tri}  \nImages · CLIP + RRF")

        tous = "Tous les documents et versions"

        choix = {tous: None}

        for pair, (name, equipment) in documents.items():
            label = (
                f"{pair[0]} • {pair[1]} "
                f"• {equipment} • {name}"
            )

            choix[label] = pair

            if result and result[0] == pair:
                st.session_state["scope"] = label

        if st.session_state.get("scope") not in choix:
            st.session_state["scope"] = tous

        manuel = st.selectbox(
            "Manuel à interroger",
            list(choix),
            key="scope"
        )

        selection = choix[manuel]

        st.caption(
            f"{len(documents)} version(s) de document disponible(s)."
        )

        st.caption(
            "Les anciennes lignes sans métadonnées sont exclues. "
            "Réindexez ces PDF pour les interroger."
        )

        st.divider()

        st.caption(
            "ℹ️ MaintiDoc fournit une aide documentaire. "
            "Le technicien habilité conserve la responsabilité "
            "de l'intervention."
        )

    if not documents:
        st.info("Aucun manuel accessible. " + (
            "Indexez un PDF dans la barre latérale." if utilisateur.responsable
            else "Contactez votre responsable."
        ))
        st.stop()


    return selection


def afficher_sources(sources, db_url, utilisateur, bornes=()):
    verifier_sources(db_url, utilisateur, sources)
    st.subheader("📚 Sources retrouvées")

    for i, source in enumerate(
        sources,
        start=1
    ):
        st.text(
            f"[S{i}] {reference(source)}"
        )
        if source["element_id"].startswith("ocr_"):
            st.caption("Texte reconnu par OCR. Vérifiez les chiffres et les unités sur le PDF.")

        # Affichage des images

        if source["type"] == "image":
            path = (
                IMAGE_DIR.parent / (source["chemin"] or "")
            ).resolve()

            if (
                path.is_relative_to(IMAGE_DIR.resolve())
                and path.suffix.lower() == ".png"
                and path.is_file()
            ):
                st.image(
                    str(path),
                    caption=f"[S{i}] • Page {source['page']}",
                    width="content"
                )

            else:
                st.info("Image indisponible.")

        # Affichage des tableaux

        if source["type"] == "tableau":
            st.markdown(source["contenu"])

        else:
            lignes = [
                {"Caractéristique": titre, "Minimum": f"{mini} {unite}",
                 "Maximum": f"{maxi} {unite}"}
                for preuve, titre, mini, maxi, unite in bornes if preuve == source
            ]
            titres = [ligne["Caractéristique"] for ligne in lignes]
            if not lignes:
                lignes = [
                    {"Clignotements": nombre, "Défaut": libelle}
                    for nombre, defauts in tableaux.lignes_defauts(source).items()
                    for libelle in defauts
                ]
            if lignes:
                image = tableaux.tableau_original(source, titres)
                if image:
                    st.image(image, caption=f"Tableau original [S{i}] • Page {source['page']}")
                else:
                    st.caption(f"Tableau reconstitué à partir de l’extrait [S{i}]")
                    st.table(lignes)

            with st.expander(
                f"Voir le contenu de [S{i}]"
            ):
                st.text(source["contenu"])


def afficher_reponse_tableau(question, sources, db_url, utilisateur):
    nombre = tableaux.nombre_clignotements(question)
    if nombre is not None and not re.search(
        r"\b(?:rouge|jaune|orange|vert|bleu|blanc)\b", question, re.I
    ):
        preuves = [s for s in sources if tableaux.lignes_defauts(s)]
        if preuves:
            signal = f"{nombre} clignotement" + ("s" if nombre != 1 else "")
            for i, preuve in enumerate(preuves, 1):
                defauts = tableaux.lignes_defauts(preuve).get(nombre, [])
                if len(defauts) == 1:
                    st.text(f"{signal} — {defauts[0]} [S{i}] (page {preuve['page']}).")
                else:
                    st.info(f"{signal} — aucune correspondance unique dans [S{i}].")
            afficher_sources(preuves, db_url, utilisateur)
            st.stop()

    bornes = tableaux.extraire_bornes(question, sources)
    if bornes:
        preuves = []
        for source, titre, minimum, maximum, unite in bornes:
            if source not in preuves:
                preuves.append(source)
            numero = preuves.index(source) + 1
            st.text(
                f"{titre} — minimum {minimum} {unite}, maximum {maximum} {unite} "
                f"[S{numero}] (page {source['page']})."
            )
        afficher_sources(preuves, db_url, utilisateur, bornes)
        st.stop()
