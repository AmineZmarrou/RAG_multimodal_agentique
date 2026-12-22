import unittest
from unittest.mock import Mock, patch

import pymupdf

from maintidoc.config import ROOT, IMAGE_DIR, PDF_DIR, pdf_local
from maintidoc.auth.permissions import Utilisateur
from maintidoc.generation import citations_valides
from maintidoc.outils import routeur_agentique_langchain
from maintidoc.recherche import rechercher_sources
from maintidoc.tableaux import extraire_bornes, lignes_defauts, tableau_original


class RechercheTests(unittest.TestCase):
    def test_citations(self):
        self.assertTrue(citations_valides("Réponse [S1]", [{}]))
        self.assertFalse(citations_valides("Réponse [S2]", [{}]))
        self.assertFalse(citations_valides("Réponse", [{}]))

    def test_outil_image(self):
        recherche = Mock(return_value=[])
        question = "Montre le schéma du panneau"
        outils = routeur_agentique_langchain(question, recherche)
        self.assertEqual([o.name for o in outils], ["chercher_images"])
        outils[0].invoke({"requete": question})
        recherche.assert_called_once_with(question, ["image"], 2)

    @patch("maintidoc.auth.users.psycopg2.connect")
    def test_filtrage_version(self, connexion):
        cur = connexion.return_value.cursor.return_value.__enter__.return_value
        cur.fetchall.return_value = []
        cur.fetchone.return_value = ("technicien", 1)
        modele = Mock()
        modele.encode.return_value.tolist.return_value = [1.0]
        rechercher_sources("test", ["texte"], 2, db_url="test",
                           selection=("pompe", "v2"), modele=lambda: modele, encoder=lambda q: [1.0],
                           utilisateur=Utilisateur("tech", "technicien", 1))
        sql, params = cur.execute.call_args.args
        self.assertIn("access_groups &&", sql)
        self.assertIn("FROM public.documents_multimodaux", sql)
        self.assertEqual(params[1], ["techniciens"])
        self.assertIn("document_version = %s", sql)
        self.assertEqual(params[3:5], ["pompe", "v2"])


class ManuelTests(unittest.TestCase):
    def source(self, page):
        pdf = PDF_DIR / "techniciens_de_maintenance.pdf"
        if not pdf.is_file():
            self.skipTest("Manuel Grundfos absent")
        with pymupdf.open(pdf) as doc:
            return dict(page=page, nom=pdf.name, contenu=doc[page - 1].get_text())

    def test_defauts(self):
        source = self.source(17)
        lignes = lignes_defauts(source)
        self.assertEqual(lignes[4], ["Marche à sec, arrêt"])
        self.assertEqual(lignes[1], ["Circulateur bloqué"])
        self.assertTrue(tableau_original(source))

    def test_consommation(self):
        source = self.source(18)
        resultat = extraire_bornes("Consommation électrique minimale et maximale", [source])
        self.assertEqual(resultat[0][2:], ("3", "38", "W"))
        self.assertTrue(tableau_original(source, [resultat[0][1]]))

    def test_stockage(self):
        self.assertEqual(IMAGE_DIR, ROOT / "extracted_images")
        self.assertEqual(PDF_DIR, ROOT / "data" / "pdfs")
        self.assertIsNone(pdf_local("../docs/TP7_word_embeddings_enonce.pdf"))
        self.assertIsNone(tableau_original({"nom": "../manuel.pdf"}))
