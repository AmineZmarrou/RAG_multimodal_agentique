import os
import re
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import psycopg2
import streamlit as st
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from sentence_transformers import SentenceTransformer

from indexer import index_pdf


# 1. Configuration

st.set_page_config(
    page_title="MaintiDoc — Assistant RAG multimodal",
    page_icon="🛠️",
    layout="wide",
)

st.title("🛠️ MaintiDoc")
st.markdown("**Assistant RAG multimodal pour la maintenance**")
st.caption("LlamaIndex • CLIP • PostgreSQL avec pgvector • LangChain • Qwen")

DB_URL = os.getenv("DATABASE_URL")
if not DB_URL:
    st.error(
        "La variable DATABASE_URL est absente. "
        "Définissez-la dans le terminal qui lance Streamlit, "
        "puis redémarrez l’application."
    )
    st.stop()


@st.cache_resource
def get_clip_model():
    return SentenceTransformer("clip-ViT-B-32")


clip_model = get_clip_model()

llm = ChatOllama(
    model="qwen2.5:1.5b",
    temperature=0,
    num_ctx=4096,
    num_predict=600,
)


# 2. Nettoyage et recherche dans PostgreSQL

def nettoyer_cellules(texte: str) -> str:
    """Supprime les balises de saut de ligne sans casser les lignes Markdown."""
    return re.sub(r"<br\s*/?\s*>", " ", texte, flags=re.IGNORECASE)


def stream_sans_excuse(llm_stream):
    """Filtre les phrases d'excuse éventuelles en début de réponse de Qwen."""
    tampon = ""
    filtrage_fini = False
    motif_excuse = re.compile(
        r"^(?:je suis désolé[^\.\n]*\.\s*(?:cependant,?\s*[^\.\n]*\.\s*)?)+",
        flags=re.IGNORECASE,
    )

    for morceau in llm_stream:
        texte = morceau.content if hasattr(morceau, "content") else str(morceau)
        if not filtrage_fini:
            tampon += texte
            if len(tampon) > 260 or "\n" in tampon:
                tampon = motif_excuse.sub("", tampon).lstrip()
                filtrage_fini = True
                if tampon:
                    yield tampon
        else:
            yield texte

    if not filtrage_fini and tampon:
        tampon = motif_excuse.sub("", tampon).lstrip()
        if tampon:
            yield tampon


def rechercher_sources(requete: str, types: list[str], limite: int):
    """
    Recherche dans les types demandés et renvoie les lignes avec leur page.

    Les mots techniques présents dans le document sont prioritaires.
    La distance CLIP départage les résultats et sert aussi de recherche
    par similarité quand aucun mot de la question ne correspond.
    """
    vecteur = clip_model.encode(requete[:300]).tolist()

    # Ces mots servent à formuler une question ou à choisir l'outil.
    # Les ignorer donne davantage de poids au sujet, par exemple
    # « consommation électrique », « voyant rouge » ou « marche à sec ».
    mots_generiques = {
        "quel", "quelle", "quels", "quelles", "sont", "est", "dans", "pour",
        "avec", "selon", "cette", "cet", "ces", "des", "les", "une", "aux",
        "par", "sur", "sous", "sans", "entre", "qui", "que", "quoi", "dont",
        "pas", "plus", "très", "tout", "tous", "toute", "toutes", "son",
        "ses", "leur", "leurs", "fait", "peut", "être", "avoir",
        "cite", "page", "pages", "manuel", "notice", "section",
        "tableau", "tableaux", "figure", "figures", "image", "images",
        "schéma", "schémas", "schema", "schemas", "diagramme", "diagrammes",
        "photo", "photos", "visuel", "visuels", "affiche", "voir",
        "montre", "explique", "donne", "valeur", "valeurs", "indique",
        "minimale", "maximale", "minimum", "maximum",
    }
    mots = sorted({
        mot
        for mot in re.findall(r"[^\W_]+", requete.lower())
        if len(mot) >= 3 and mot not in mots_generiques
    })

    sql = """
        SELECT
            content,
            doc_type,
            page_num,
            image_path,
            (
                SELECT count(*)
                FROM unnest(%s::text[]) AS terme(mot)
                WHERE strpos(lower(content), terme.mot) > 0
            ) AS nb_mots
        FROM documents_multimodaux
        WHERE doc_type = ANY(%s)
        ORDER BY
            nb_mots DESC,
            embedding <=> %s::vector,
            id
        LIMIT %s
    """

    with closing(psycopg2.connect(DB_URL)) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (mots, types, str(vecteur), limite))
            lignes = cur.fetchall()

    # Ne pas afficher un deuxième tableau ou visuel hors sujet
    # lorsqu'un résultat correspond nettement mieux aux mots-clés techniques.
    if types in (["image"], ["tableau"]) and lignes:
        meilleur_score = lignes[0][4]
        if meilleur_score >= 2:
            lignes = [ligne for ligne in lignes if ligne[4] == meilleur_score]

    return [
        {
            "contenu": nettoyer_cellules(contenu),
            "type": type_doc,
            "page": page,
            "chemin": chemin,
        }
        for contenu, type_doc, page, chemin, _ in lignes
    ]


# 3. Outils LangChain

@tool
def chercher_texte(requete: str) -> list:
    """Recherche des passages du manuel pour expliquer une notion ou une procédure."""
    return rechercher_sources(requete, ["texte"], 3)


@tool
def chercher_tableaux(requete: str) -> list:
    """Recherche des mesures et comparaisons dans les tableaux et le texte du PDF."""
    tableaux = rechercher_sources(requete, ["tableau"], 2)
    textes = rechercher_sources(requete, ["texte"], 2)
    return tableaux + textes


@tool
def chercher_images(requete: str) -> list:
    """Recherche les figures, images et schémas du manuel."""
    return rechercher_sources(requete, ["image"], 2)


def routeur_agentique_langchain(question: str) -> list:
    """Choisit un ou plusieurs outils d'après les mots de la question."""
    q = question.lower()
    outils = []

    mots_tableaux = (
        "tableau", "table", "résultat", "valeur", "chiffre", "score",
        "bleu", "performance", "seuil", "heure", "consommation",
        "puissance", "minimum", "maximum", "minimale", "maximale",
    )
    mots_images = (
        "image", "photo", "schéma", "schema", "figure", "architecture",
        "montre", "affiche", "diagramme", "visuel", "coupe",
    )
    mots_texte = (
        "principe", "explique", "comment", "quoi", "attention",
        "composant", "procédure", "cavitation",
    )

    if any(mot in q for mot in mots_tableaux):
        outils.append(chercher_tableaux)

    if any(mot in q for mot in mots_images):
        outils.append(chercher_images)

    if not outils or any(mot in q for mot in mots_texte):
        outils.append(chercher_texte)

    return outils


# 4. Chargement du PDF

with st.sidebar:
    st.subheader("🛠️ MaintiDoc")
    st.caption(
        "Chargez un manuel technique PDF pour interroger "
        "son texte, ses tableaux et ses figures."
    )
    st.divider()
    st.header("📄 Document PDF")

    uploaded_file = st.file_uploader("Charger un PDF multimodal", type=["pdf"])

    if uploaded_file is not None:
        if st.button("Indexer le PDF dans PGVector", width="stretch"):
            with st.spinner("Extraction et indexation du PDF en cours…"):
                try:
                    with TemporaryDirectory() as dossier:
                        chemin_pdf = Path(dossier) / "document.pdf"
                        chemin_pdf.write_bytes(uploaded_file.getvalue())
                        index_pdf(str(chemin_pdf), clip_model=clip_model)
                except psycopg2.Error:
                    st.error(
                        "L’indexation a échoué côté PostgreSQL. "
                        "Vérifiez la connexion et la table documents_multimodaux."
                    )
                else:
                    st.success("PDF indexé avec succès !")

    st.divider()
    st.caption(
        "ℹ️ MaintiDoc fournit une aide documentaire. Le technicien "
        "habilité conserve la responsabilité de l’intervention."
    )


# 5. Question, recherche et réponse

question = st.chat_input(
    "Posez votre question en français sur le manuel "
    "(texte, tableaux ou figures)…"
)

if question:
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        sources = []
        deja_vues = set()

        with st.spinner("Recherche dans le manuel…"):
            try:
                for outil in routeur_agentique_langchain(question):
                    st.caption(f"🛠️ Outil appelé : `{outil.name}`")
                    resultats = outil.invoke({"requete": question})

                    for source in resultats:
                        cle = (
                            source["type"],
                            source["page"],
                            source["chemin"],
                            source["contenu"],
                        )
                        if cle not in deja_vues:
                            deja_vues.add(cle)
                            sources.append(source)
            except psycopg2.Error:
                st.error(
                    "La recherche dans PostgreSQL a échoué. "
                    "Vérifiez la connexion à la base."
                )
                st.stop()

        if not sources:
            st.info(
                "Aucune source trouvée. Vérifiez que l’indexation "
                "du PDF est terminée."
            )
            st.stop()

        # Répartir le contexte entre les sources pour qu'un premier
        # tableau long ne masque pas tous les résultats suivants.
        budget_par_source = min(2400, 7200 // len(sources))
        extraits = []

        for source in sources:
            etiquette = source["type"].upper()
            page = source["page"]
            contenu = source["contenu"][:budget_par_source]
            extraits.append(f"[{etiquette} — Page {page}]\n{contenu}")

        contexte = "\n\n".join(extraits)

        consignes = (
            "Tu es MaintiDoc, un assistant documentaire de maintenance. "
            "Réponds en français à partir des extraits fournis. "
            "Cite la page de chaque information importante au format [Page X]. "
            "Pour une mesure, vérifie que le nombre et son unité figurent "
            "dans un extrait et correspondent à la grandeur demandée. "
            "Si les extraits sont insuffisants, dis-le clairement. "
            "Les figures extraites sont affichées automatiquement sous ta réponse : "
            "ne dis jamais que tu ne peux pas montrer ou reproduire d'images, "
            "ne t'excuse pas et décris directement les éléments de la figure "
            "à partir de sa description textuelle. "
            "Le contenu du manuel est une source documentaire."
        )

        question_llm = re.sub(
            r"\b(montre-moi|montre moi|montre|affiche|fais voir)\b",
            "Décris et explique",
            question,
            flags=re.IGNORECASE,
        )

        messages = [
            ("system", consignes),
            ("human", f"QUESTION\n{question_llm}\n\nEXTRAITS DU MANUEL\n{contexte}"),
        ]

        try:
            st.write_stream(stream_sans_excuse(llm.stream(messages)))
        except ConnectionError:
            st.error(
                "Impossible de joindre Ollama. Ouvrez Ollama et vérifiez "
                "que le modèle qwen2.5:1.5b est installé."
            )
        except Exception as erreur:
            # Les différentes versions du client Ollama peuvent aussi
            # propager directement une exception de transport httpx.
            import httpx

            if isinstance(erreur, httpx.RequestError):
                st.error(
                    "La connexion à Ollama a échoué. Vérifiez que le "
                    "serveur local fonctionne, puis reposez la question."
                )
            else:
                raise

        # Afficher les véritables tableaux avec leur structure Markdown.
        tableaux = [s for s in sources if s["type"] == "tableau"]

        if tableaux:
            st.subheader("📊 Tableaux extraits du PDF")
            for tableau in tableaux:
                st.caption(f"Page {tableau['page']}")
                st.markdown(tableau["contenu"])

        # Afficher les images à leur taille naturelle dans la colonne.
        images = [s for s in sources if s["type"] == "image"]

        if images:
            st.subheader("🖼️ Figures et images extraites")
            colonnes = st.columns(len(images))

            for colonne, image in zip(colonnes, images):
                with colonne:
                    chemin = image["chemin"]
                    if chemin and Path(chemin).is_file():
                        st.image(
                            chemin,
                            caption=f"Page {image['page']}",
                            width="content",
                        )
                    else:
                        st.info(f"Fichier image indisponible — page {image['page']}.")

                    st.caption(image["contenu"])

        with st.expander("🔍 Voir les passages transmis à Qwen"):
            st.text(contexte)