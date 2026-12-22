"""Point d'entrée en ligne de commande pour indexer un manuel."""
import argparse
import os
from getpass import getpass

from .auth.authentication import connecter

from .indexation import index_pdf
from .ocr import MODES

def main():
    parser = argparse.ArgumentParser(
        description="Indexer un manuel PDF dans MaintiDoc"
    )

    parser.add_argument("pdf")

    parser.add_argument(
        "--id",
        dest="document_id"
    )

    parser.add_argument(
        "--version",
        default="v1.0"
    )

    parser.add_argument(
        "--equipement",
        required=True
    )

    parser.add_argument(
        "--remplacer",
        action="store_true"
    )

    parser.add_argument("--groupe", choices=["techniciens", "responsables"], default="techniciens")
    parser.add_argument("--ocr", choices=MODES, default="auto",
                        help="Reconnaissance locale du texte scanné (auto par défaut)")
    args = parser.parse_args()
    if not os.getenv("DATABASE_URL"):
        parser.error("Définissez DATABASE_URL.")
    utilisateur = connecter(os.environ["DATABASE_URL"], input("Identifiant : "), getpass())
    if not utilisateur or not utilisateur.responsable:
        parser.error("Compte responsable requis.")

    print(
        index_pdf(
            args.pdf,
            utilisateur=utilisateur,
            groupe=args.groupe,
            ocr=args.ocr,
            document_id=args.document_id,
            document_version=args.version,
            equipment_type=args.equipement,
            replace_existing=args.remplacer
        )
    )
