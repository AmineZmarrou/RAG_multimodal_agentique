"""Découpage du PDF et calcul des vecteurs CLIP."""
import pymupdf
from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from PIL import Image
from sentence_transformers import util

from .config import IMAGE_DIR
from .ocr import lire_page

CANDIDATE_LABELS = [
    "diagramme d'architecture réseau ou système",
    "schéma technique de maintenance mécanique",
    "graphique de performance et courbes de résultats",
    "matrice d'attention ou visualisation mathématique",
    "tableau de données numériques",
    "photo d'équipement ou de composant",
    "panneau de commande avec boutons ou voyants lumineux",
]


def extract_local_context(page, bbox):
    blocks = []

    for x0, y0, x1, y1, text, _, kind, *_ in page.get_text("blocks"):
        if kind != 0:
            continue

        if y1 < bbox.y0 - 120 or y0 > bbox.y1 + 160:
            continue

        if x1 < bbox.x0 - 25 or x0 > bbox.x1 + 25:
            continue

        text = " ".join(text.split())

        if not text:
            continue

        if text.isdigit() and (
            y0 > page.rect.height - 45 or y1 < 35
        ):
            continue

        blocks.append((y0, x0, text))

    return " ".join(
        text for _, _, text in sorted(blocks)
    )


def extract_vector_figures(page, raster_rects, table_bboxes):
    drawings = [
        d for d in page.get_drawings()
        if not (
            (
                d["rect"].height <= 2.5
                and d["rect"].width > 100
            )
            or (
                d["rect"].width <= 2.5
                and d["rect"].height > 100
            )
        )
    ]

    if not drawings:
        return

    for rect in page.cluster_drawings(
        drawings=drawings,
        x_tolerance=10,
        y_tolerance=8
    ):
        rect = pymupdf.Rect(rect)

        if rect.width < 50 or rect.height < 50:
            continue

        area = rect.get_area()

        # Éviter les tableaux
        if any(
            (rect & tb).get_area() > 0.30 * area
            for tb in table_bboxes
        ):
            continue

        # Éviter les images déjà extraites
        if any(
            (rect & rr).get_area() > 0.50 * area
            for rr in raster_rects
        ):
            continue

        padded = (
            rect + (-18, -8, 18, 8)
        ) & page.rect

        if padded.width >= 50 and padded.height >= 50:
            yield padded


def describe_image_with_clip(
    model,
    labels,
    path,
    text,
    number,
    local_text
):
    with Image.open(path) as image:
        rgba = image.convert("RGBA")

        rgb = Image.new(
            "RGB",
            rgba.size,
            "white"
        )

        rgb.paste(
            rgba,
            mask=rgba.getchannel("A")
        )

        vector = model.encode(
            rgb,
            convert_to_tensor=True
        )

    scores = util.cos_sim(vector, labels)[0]

    label = CANDIDATE_LABELS[
        int(scores.argmax().item())
    ]

    captions = [
        line.strip()
        for line in text.splitlines()
        if line.lstrip().lower().startswith(
            ("figure ", "fig.", "fig ", "schéma ")
        )
    ]

    context = (
        local_text
        or " ".join(captions)
        or " ".join(text.split())
    )

    description = (
        f"Image page {number}. "
        f"Catégorie estimée par CLIP : {label}."
    )

    if context:
        description += (
            f" Texte de la page : {context[:700]}"
        )

    return description, vector.tolist()


def extract_images(page, table_boxes, folder):
    images = {
        im[0]: im[1]
        for im in page.get_images(full=True)
        if im[0]
    }

    rects = {
        xref: page.get_image_rects(xref)
        for xref in images
    }

    all_rects = [
        rect
        for group in rects.values()
        for rect in group
    ]

    # A. Images matricielles

    for i, (xref, mask_xref) in enumerate(
        images.items(),
        start=1
    ):
        if not rects[xref]:
            continue

        rect = rects[xref][0]

        area = max(rect.get_area(), 1)

        if any(
            other.get_area() > area
            and (rect & other).get_area() > area * 0.85
            for other in all_rects
        ):
            continue

        pix = pymupdf.Pixmap(page.parent, xref)

        # Ignorer les petites icônes
        if pix.colorspace is None:
            continue

        if min(pix.width, pix.height) < 50:
            continue

        # Conversion CMJN vers RGB
        if pix.colorspace.n > 3:
            pix = pymupdf.Pixmap(
                pymupdf.csRGB,
                pix
            )

        # Gestion de la transparence
        if mask_xref and not pix.alpha:
            mask = pymupdf.Pixmap(
                page.parent,
                mask_xref
            )

            if (mask.width, mask.height) == (
                pix.width,
                pix.height
            ):
                pix = pymupdf.Pixmap(pix, mask)

        path = folder / (
            f"image_{page.number + 1}_{i}.png"
        )

        pix.save(str(path))

        yield path, rect

    # B. Schémas vectoriels

    for i, rect in enumerate(
        extract_vector_figures(
            page,
            all_rects,
            table_boxes
        ),
        start=1
    ):
        path = folder / (
            f"schema_{page.number + 1}_{i}.png"
        )

        page.get_pixmap(
            clip=rect,
            dpi=200
        ).save(str(path))

        yield path, rect


def extract_rows(doc, folder, batch, model, *, ocr="auto"):
    splitter = SentenceSplitter(
        chunk_size=350,
        chunk_overlap=40
    )

    labels = model.encode(
        CANDIDATE_LABELS,
        convert_to_tensor=True
    )

    for number, page in enumerate(doc, start=1):
        text, reconnu = lire_page(page, ocr)
        origine = "ocr" if reconnu else "texte"

        # --------------------------------------------------
        # A. Extraction du texte
        # --------------------------------------------------

        if text:
            nodes = splitter.get_nodes_from_documents(
                [Document(text=text)]
            )

            for i, node in enumerate(nodes, start=1):
                chunk = node.get_content().strip()

                if chunk:
                    yield (
                        chunk,
                        "texte",
                        number,
                        None,
                        model.encode(chunk[:300]).tolist(),
                        f"{origine}_{number}_{i}"
                    )

        # --------------------------------------------------
        # B. Extraction des tableaux
        # --------------------------------------------------

        tables = page.find_tables().tables

        boxes = [
            pymupdf.Rect(table.bbox)
            for table in tables
        ]

        for i, table in enumerate(tables, start=1):
            content = (
                table.to_markdown() or ""
            ).replace("\x00", " ").strip()

            if content:
                yield (
                    content,
                    "tableau",
                    number,
                    None,
                    model.encode(content[:300]).tolist(),
                    f"tableau_{number}_{i}"
                )

        # --------------------------------------------------
        # C. Extraction des images et schémas
        # --------------------------------------------------

        for path, rect in extract_images(
            page,
            boxes,
            folder
        ):
            description, vector = describe_image_with_clip(
                model,
                labels,
                path,
                text,
                number,
                extract_local_context(page, rect)
            )

            relative = (
                batch / path.name
            ).relative_to(
                IMAGE_DIR.parent
            ).as_posix()

            yield (
                description.replace("\x00", " "),
                "image",
                number,
                relative,
                vector,
                path.stem
            )
