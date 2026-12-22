import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf

from maintidoc.config import IMAGE_DIR
from maintidoc.ocr import dossier_modeles, lire_page


def ajouter_scan(doc):
    with pymupdf.open() as original:
        texte = original.new_page(width=450, height=160)
        texte.insert_text((20, 50), "Moteur de circulation", fontsize=22)
        texte.insert_text((20, 90), "Code machine POMPE 742", fontsize=19)
        scan = doc.new_page(width=450, height=160)
        scan.insert_image(scan.rect, pixmap=texte.get_pixmap(dpi=200))
    return scan


class TestOCR(unittest.TestCase):
    def setUp(self):
        self.doc = pymupdf.open()
        self.addCleanup(self.doc.close)

    def test_texte_natif_sans_modele(self):
        page = self.doc.new_page()
        page.insert_text((40, 50), "Pompe A")
        with patch("maintidoc.ocr.dossier_modeles", side_effect=AssertionError):
            self.assertEqual(lire_page(page), ("Pompe A", False))

    def test_desactivation_et_donnees_absentes(self):
        page = ajouter_scan(self.doc)
        with tempfile.TemporaryDirectory() as vide, patch.dict(os.environ, TESSDATA_PREFIX=vide):
            self.assertEqual(lire_page(page, "off"), ("", False))
            with self.assertRaisesRegex(ValueError, "installer_ocr"):
                lire_page(page)

    def test_pdf_mixte(self):
        from maintidoc.extraction import extract_rows
        import torch

        class ModeleTest:
            def encode(self, entree, **kwargs):
                return torch.ones((len(entree), 512) if isinstance(entree, list) else 512)

        dossier_modeles()
        self.doc.new_page().insert_text((40, 50), "Page native")
        page = ajouter_scan(self.doc)
        page.insert_text((30, 145), "2")
        self.assertNotIn("POMPE", page.get_text())
        with tempfile.TemporaryDirectory() as tmp:
            rows = list(extract_rows(self.doc, Path(tmp), IMAGE_DIR / "test", ModeleTest()))
        textes = [r for r in rows if r[1] == "texte"]
        self.assertEqual([r[5] for r in textes], ["texte_1_1", "ocr_2_1"])
        self.assertIn("POMPE 742", textes[1][0])
        self.assertEqual(textes[1][2], 2)
        self.assertTrue(any(r[1] == "image" for r in rows))

    def test_mode_force(self):
        page = self.doc.new_page(width=450, height=160)
        page.insert_text((30, 50), "Pump motor 742", fontsize=24)
        texte, reconnu = lire_page(page, "force")
        self.assertTrue(reconnu)
        self.assertIn("742", texte)
