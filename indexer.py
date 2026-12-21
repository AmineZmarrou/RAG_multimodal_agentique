import os
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf
import psycopg2
from PIL import Image
from sentence_transformers import SentenceTransformer, util
from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter


PDF_PATH = "attention is all you need.pdf"
IMAGE_DIR = Path("extracted_images")
CLIP_MODEL_NAME = "clip-ViT-B-32"

CANDIDATE_LABELS = [
    "diagramme d'architecture réseau ou système",
    "schéma technique de maintenance mécanique",
    "graphique de performance et courbes de résultats",
    "matrice d'attention ou visualisation mathématique",
    "tableau de données numériques",
    "photo d'équipement ou de composant",
    "panneau de commande avec boutons ou voyants lumineux",
]

INSERT_DOCUMENT = """
    INSERT INTO documents_multimodaux
        (content, doc_type, page_num, image_path, embedding)
    VALUES (%s, %s, %s, %s, %s::vector)
"""


def extract_local_context(page, bbox):
    """Extrait le texte situé autour d'une figure dans la même colonne."""
    y_min = max(0.0, bbox.y0 - 120.0)
    y_max = min(page.rect.height, bbox.y1 + 160.0)
    x_min = bbox.x0 - 25.0
    x_max = bbox.x1 + 25.0

    blocks = []
    for block in page.get_text("blocks"):
        if block[6] != 0:
            continue
        if block[3] < y_min or block[1] > y_max:
            continue
        if block[2] < x_min or block[0] > x_max:
            continue
        text = " ".join(block[4].split())
        if not text:
            continue
        is_page_number = text.isdigit() and (
            block[1] > page.rect.height - 45 or block[3] < 35
        )
        if is_page_number:
            continue
        blocks.append((block[1], block[0], text))

    blocks.sort()
    return " ".join(text for _, _, text in blocks)


def extract_vector_figures(page, raster_rects, table_bboxes):
    """Détecte les schémas vectoriels de la page hors tableaux et images déjà extraites."""
    non_rules = [
        d
        for d in page.get_drawings()
        if not (
            (d["rect"].height <= 2.5 and d["rect"].width > 100)
            or (d["rect"].width <= 2.5 and d["rect"].height > 100)
        )
    ]
    if not non_rules:
        return []

    figures = []
    for cluster in page.cluster_drawings(
        drawings=non_rules, x_tolerance=10, y_tolerance=8
    ):
        rect = pymupdf.Rect(cluster)
        if rect.width < 50 or rect.height < 50:
            continue

        area = max(rect.get_area(), 1.0)
        if any(
            (rect & tb).get_area() / area > 0.30 for tb in table_bboxes
        ):
            continue
        if any(
            (rect & rr).get_area() / area > 0.50 for rr in raster_rects
        ):
            continue

        padded = (rect + (-18, -8, 18, 8)) & page.rect
        if padded.width >= 50 and padded.height >= 50:
            figures.append(padded)

    return figures


def describe_image_with_clip(
    clip_model, label_embeddings, image_path, page_text, page_num, local_text=""
):
    """Calcule le vecteur visuel et lui associe le contexte local de la page."""
    with Image.open(image_path) as image:
        # Un fond blanc permet de représenter la transparence pour CLIP.
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, "white")
        background.paste(rgba, mask=rgba.getchannel("A"))
        image_embedding = clip_model.encode(
            background, convert_to_tensor=True
        )

    scores = util.cos_sim(image_embedding, label_embeddings)[0]
    best_label = CANDIDATE_LABELS[int(scores.argmax().item())]

    figure_lines = [
        line.strip()
        for line in page_text.splitlines()
        if line.lstrip().lower().startswith(
            ("figure ", "fig.", "fig ", "schéma ")
        )
    ]
    context = local_text or " ".join(figure_lines) or " ".join(page_text.split())
    description = (
        f"Image page {page_num}. Catégorie estimée par CLIP : {best_label}."
    )
    if context:
        description += f" Texte de la page : {context[:700]}"

    return description, image_embedding.tolist()


def index_pdf(pdf_path, clip_model=None):
    """Indexe le texte, les tableaux et les images d'un PDF dans PGVector."""
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        raise RuntimeError(
            "DATABASE_URL est absente. Configure la connexion PostgreSQL "
            "dans le terminal qui lance Streamlit."
        )

    if clip_model is None:
        print("Chargement du modèle CLIP...")
        clip_model = SentenceTransformer(CLIP_MODEL_NAME)

    label_embeddings = clip_model.encode(
        CANDIDATE_LABELS, convert_to_tensor=True
    )
    splitter = SentenceSplitter(chunk_size=350, chunk_overlap=40)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    # Chaque indexation écrit dans son propre dossier. Une tentative qui
    # échoue ne remplace donc pas les images du dernier PDF indexé.
    from uuid import uuid4

    image_batch = IMAGE_DIR / uuid4().hex

    with pymupdf.open(pdf_path) as doc, closing(psycopg2.connect(db_url)) as conn:
        print(f"Analyse de '{pdf_path}' ({len(doc)} pages)...")

        # Préparer les fichiers avant de publier leurs chemins dans la base.
        with TemporaryDirectory(dir=IMAGE_DIR) as temp_dir:
            staging_dir = Path(temp_dir)
            with conn, conn.cursor() as cur:
                cur.execute("TRUNCATE TABLE documents_multimodaux")

                for page_index, page in enumerate(doc):
                    page_num = page_index + 1
                    page_text = page.get_text("text")

                    # A. Texte : découpage en passages avec LlamaIndex
                    if page_text.strip():
                        document = Document(
                            text=page_text, metadata={"page": page_num}
                        )
                        nodes = splitter.get_nodes_from_documents([document])

                        for node in nodes:
                            chunk = node.get_content()
                            embedding = clip_model.encode(chunk[:300]).tolist()
                            cur.execute(
                                INSERT_DOCUMENT,
                                (chunk, "texte", page_num, None, str(embedding)),
                            )

                    # B. Tableaux : extraction au format Markdown
                    detected_tables = page.find_tables().tables
                    table_bboxes = [pymupdf.Rect(t.bbox) for t in detected_tables]
                    for table_index, table in enumerate(
                        detected_tables, start=1
                    ):
                        markdown = table.to_markdown()
                        if not markdown or not markdown.strip():
                            continue

                        embedding = clip_model.encode(markdown[:300]).tolist()
                        cur.execute(
                            INSERT_DOCUMENT,
                            (markdown, "tableau", page_num, None, str(embedding)),
                        )
                        print(f"  [Page {page_num}] Tableau {table_index} indexé.")

                    # C. Images matricielles et schémas vectoriels : extraction en PNG
                    page_images = page.get_images(full=True)
                    raster_rects_by_xref = {}
                    all_raster_rects = []
                    for image_info in page_images:
                        xref = image_info[0]
                        rects = page.get_image_rects(xref)
                        if rects:
                            raster_rects_by_xref[xref] = rects[0]
                            all_raster_rects.extend(rects)

                    for image_index, image_info in enumerate(
                        page_images, start=1
                    ):
                        xref = image_info[0]
                        pix = pymupdf.Pixmap(doc, xref)

                        # Ignorer les masques seuls et les très petites icônes.
                        if pix.colorspace is None:
                            continue
                        if pix.width < 50 or pix.height < 50:
                            continue

                        img_rect = raster_rects_by_xref.get(xref)
                        if img_rect is not None:
                            img_area = max(img_rect.get_area(), 1.0)
                            is_sub_image = any(
                                other != img_rect
                                and other.get_area() > img_area
                                and (img_rect & other).get_area() / img_area > 0.85
                                for other in all_raster_rects
                            )
                            if is_sub_image:
                                continue

                        # PNG accepte le RVB et les niveaux de gris.
                        # Les images CMJN sont d'abord converties en RVB.
                        if pix.colorspace.n > 3:
                            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)

                        # Certains PDF stockent la transparence séparément.
                        mask_xref = image_info[1]
                        if mask_xref and not pix.alpha:
                            mask = pymupdf.Pixmap(doc, mask_xref)
                            if (mask.width, mask.height) == (pix.width, pix.height):
                                pix = pymupdf.Pixmap(pix, mask)

                        filename = f"page_{page_num}_img_{image_index}.png"
                        staged_path = staging_dir / filename
                        pix.save(str(staged_path))

                        local_text = (
                            extract_local_context(page, img_rect)
                            if img_rect is not None
                            else ""
                        )
                        description, embedding = describe_image_with_clip(
                            clip_model,
                            label_embeddings,
                            staged_path,
                            page_text,
                            page_num,
                            local_text=local_text,
                        )

                        final_path = image_batch / filename
                        cur.execute(
                            INSERT_DOCUMENT,
                            (
                                description,
                                "image",
                                page_num,
                                str(final_path),
                                str(embedding),
                            ),
                        )
                        print(f"  [Page {page_num}] Image {image_index} indexée.")

                    for vec_index, vec_rect in enumerate(
                        extract_vector_figures(
                            page, all_raster_rects, table_bboxes
                        ),
                        start=1,
                    ):
                        filename = f"page_{page_num}_vec_{vec_index}.png"
                        staged_path = staging_dir / filename
                        page.get_pixmap(clip=vec_rect, dpi=200).save(
                            str(staged_path)
                        )

                        local_text = extract_local_context(page, vec_rect)
                        description, embedding = describe_image_with_clip(
                            clip_model,
                            label_embeddings,
                            staged_path,
                            page_text,
                            page_num,
                            local_text=local_text,
                        )

                        final_path = image_batch / filename
                        cur.execute(
                            INSERT_DOCUMENT,
                            (
                                description,
                                "image",
                                page_num,
                                str(final_path),
                                str(embedding),
                            ),
                        )
                        print(
                            f"  [Page {page_num}] Schéma vectoriel {vec_index} indexé."
                        )

                # Rendre les PNG disponibles avant la validation SQL.
                # En cas d'erreur pendant l'extraction, PostgreSQL annule
                # la transaction et conserve l'index précédent.
                image_batch.mkdir()
                for staged_path in staging_dir.iterdir():
                    staged_path.replace(image_batch / staged_path.name)

    print("✅ Indexation multimodale terminée avec succès dans PGVector !")


if __name__ == "__main__":
    index_pdf(PDF_PATH)