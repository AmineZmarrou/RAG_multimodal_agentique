"""Lancement Streamlit et orchestration des étapes d'une question."""
import os
from functools import partial, lru_cache

import httpx
import psycopg2
import streamlit as st
from ollama import ResponseError

from .config import LLM_MODEL
from .classement import encoder_bge
from .auth.interface import session, deconnexion
from .generation import construire_contexte, generer, citations_valides
from .interface import (
    afficher_reponse_tableau, afficher_sources, barre_laterale, get_clip_model,
)
from .outils import demande_affichage_image, routeur_agentique_langchain
from .recherche import rechercher_sources

def main():
    st.set_page_config(
        page_title="MaintiDoc — Assistant RAG multimodal",
        page_icon="🛠️",
        layout="wide"
    )

    st.title("🛠️ MaintiDoc")

    st.markdown(
        "**Assistant RAG multimodal pour la maintenance**"
    )

    st.caption(
        "LlamaIndex • Recherche hybride • PostgreSQL avec pgvector "
        "• LangChain • Qwen"
    )


    db_url = os.getenv("DATABASE_URL")

    if not db_url:
        st.error(
            "Définissez DATABASE_URL dans le terminal "
            "avant de lancer Streamlit."
        )

        st.stop()


    try:
        utilisateur = session(db_url)
        espace(db_url, utilisateur)
    except PermissionError:
        deconnexion()
        st.error("Accès refusé ou session expirée. Reconnectez-vous.")
    except psycopg2.errors.UndefinedTable:
        st.error("Initialisez les comptes depuis le terminal avec python -m maintidoc.auth.")
    except psycopg2.Error:
        st.error("Service PostgreSQL indisponible. Réessayez ultérieurement.")


def espace(db_url, utilisateur):
    selection = barre_laterale(db_url, utilisateur)

    question = st.chat_input(
        "Posez votre question en français sur le manuel "
        "(texte, tableaux ou figures)…"
    )


    if question:
        with st.chat_message("user"):
            st.text(question)

        with st.chat_message("assistant"):
            sources = []

            vus = set()

            # Recherche des sources

            try:
                with st.spinner(
                    "Recherche dans les documents…"
                ):
                    recherche = partial(
                        rechercher_sources, db_url=db_url, selection=selection,
                        modele=get_clip_model, utilisateur=utilisateur,
                        encoder=lru_cache(maxsize=1)(encoder_bge),
                    )
                    outils = routeur_agentique_langchain(question, recherche)
                    for outil in outils:
                        st.caption(
                            f"🛠️ Outil appelé : {outil.name}"
                        )

                        resultats = outil.invoke({
                            "requete": question
                        })

                        for source in resultats:
                            # Éviter les doublons

                            cle = (
                                source["document_id"],
                                source["version"],
                                source["element_id"]
                            )

                            if cle not in vus:
                                sources.append(source)

                                vus.add(cle)

            except psycopg2.Error:
                st.error(
                    "La recherche a échoué. "
                    "Vérifiez PostgreSQL et pgvector."
                )

                st.stop()

            if not sources:
                st.info(
                    "Aucune source retrouvée. "
                    "Vérifiez le manuel sélectionné."
                )

                st.stop()

            # Streamlit affiche les fichiers et leurs références sans génération.
            if demande_affichage_image(question):
                afficher_sources(sources, db_url, utilisateur)
                st.stop()

            if [outil.name for outil in outils] == ["chercher_tableaux"]:
                afficher_reponse_tableau(question, sources, db_url, utilisateur)

            contexte = construire_contexte(sources)
            try:
                answer = st.write_stream(generer(question, contexte))
                if not citations_valides(answer, sources):
                    st.warning(
                        "⚠️ Références absentes ou inconnues. "
                        "Vérifiez les extraits ci-dessous."
                    )

            except (
                ConnectionError,
                httpx.HTTPError
            ):
                st.warning(
                    "Ollama est inaccessible. "
                    "Vérifiez le service local et le modèle "
                    f"{LLM_MODEL}."
                )

            except (
                ResponseError,
                ValueError,
                RuntimeError
            ) as error:
                st.warning(
                    f"Génération indisponible "
                    f"({type(error).__name__}). "
                    "Consultez les sources."
                )


            afficher_sources(sources, db_url, utilisateur)

            with st.expander(
                "🔍 Voir les passages transmis à Qwen"
            ):
                st.text(contexte)
