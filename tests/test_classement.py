import unittest
from unittest.mock import patch, Mock

from maintidoc.auth.permissions import Utilisateur
from maintidoc.classement import disponible, encoder_bge, fusion_rrf, reclasser
from maintidoc.recherche import rechercher_sources


class ClassementTests(unittest.TestCase):
    def test_fusion(self):
        self.assertEqual(fusion_rrf([1, 2, 1], [3, 2]), [2, 1, 3])
        self.assertEqual(fusion_rrf([], [4, 5]), [4, 5])
        self.assertEqual(fusion_rrf([], []), [])

    @patch("maintidoc.recherche.transaction")
    @patch("maintidoc.recherche.disponible", return_value=False)
    def test_repli_clip_et_fusion(self, _, transaction):
        cur = transaction.return_value.__enter__.return_value
        cur.fetchall.return_value = [
            (i, "moteur", "texte", i, None, "doc", "1", "f.pdf", str(i), "pompe",
             mots, dense, lexical)
            for i, mots, dense, lexical in [(1, 3, 16, 1), (2, 2, 2, 2), (3, 0, 1, 20)]
        ]
        clip = Mock()
        clip.return_value.encode.return_value.tolist.return_value = [0.1] * 512
        resultat = rechercher_sources("moteur", ["texte"], 2, db_url="test",
                                      selection=None, modele=clip,
                                      utilisateur=Utilisateur("tech", "technicien", 1))
        self.assertEqual([s["id"] for s in resultat], [2, 1])
        self.assertNotIn("embedding_bge", cur.execute.call_args.args[0])

    @unittest.skipUnless(disponible("bge") and disponible("reranker"), "Modèles absents")
    def test_modeles_locaux(self):
        vecteur = encoder_bge("Où est la pompe ?")
        self.assertEqual(len(vecteur), 1024)
        self.assertAlmostEqual(sum(x*x for x in vecteur), 1, places=5)
        classement = reclasser("Où est la pompe ?", [
            {"contenu": "Les bananes sont jaunes."}, {"contenu": "La pompe est dans la cave."},
        ])
        self.assertIn("cave", classement[0]["contenu"])
