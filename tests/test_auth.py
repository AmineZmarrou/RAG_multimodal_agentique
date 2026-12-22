import os
import secrets
import unittest
from unittest.mock import Mock, patch

from maintidoc.auth.authentication import hacher, verifier
from maintidoc.auth.permissions import Utilisateur, verifier_session
from maintidoc.recherche import verifier_sources


class AuthTests(unittest.TestCase):
    def test_longueur_et_nouvelle_saisie(self):
        from maintidoc.auth import __main__ as cli
        from maintidoc.auth.authentication import valider_longueur
        valider_longueur("x" * 256)
        with self.assertRaises(ValueError):
            valider_longueur("x" * 257)
        secret = secrets.token_hex(4)
        with patch.dict(os.environ, DATABASE_URL="test"), patch("builtins.input", return_value="amine"), \
                patch.object(cli, "getpass", side_effect=["x" * 7, secret, "autre", secret, secret]), \
                patch.object(cli, "premier_responsable") as creer, patch("builtins.print"):
            cli.main()
            creer.assert_called_once_with("test", "amine", secret)

    @patch("maintidoc.auth.users.psycopg2.connect")
    def test_initialisation_ignore_tables_temporaires(self, connect):
        from maintidoc.auth.users import comptes_initialises
        cur = connect.return_value.cursor.return_value.__enter__.return_value
        cur.fetchone.return_value = (False,)
        self.assertFalse(comptes_initialises("test"))
        self.assertIn("FROM public.maintidoc_users", cur.execute.call_args.args[0])

    def setUp(self):
        self.tech = Utilisateur("tech", "technicien", 1)

    def test_mot_de_passe(self):
        password = secrets.token_urlsafe(24)
        empreinte = hacher(password)
        self.assertNotEqual(empreinte, hacher(password))
        self.assertTrue(verifier(password, empreinte))
        self.assertFalse(verifier("invalide", empreinte))
        with self.assertRaises(ValueError):
            hacher("court")

    def test_session_revoquee(self):
        cur = Mock()
        for compte in [None, ("technicien", 2), ("responsable", 1)]:
            cur.fetchone.return_value = compte
            with self.assertRaises(PermissionError):
                verifier_session(cur, self.tech)

    def test_administration_refusee(self):
        cur = Mock()
        cur.fetchone.return_value = ("technicien", 1)
        with self.assertRaises(PermissionError):
            verifier_session(cur, self.tech, administration=True)

    @patch("maintidoc.auth.users.psycopg2.connect")
    def test_image_interdite(self, connect):
        cur = connect.return_value.cursor.return_value.__enter__.return_value
        cur.fetchone.return_value = ("technicien", 1)
        cur.fetchall.return_value = []
        with self.assertRaises(PermissionError):
            verifier_sources("test", self.tech, [{"id": 12}])

    @patch.dict(os.environ, DATABASE_URL="test")
    def test_indexation_refusee(self):
        from maintidoc.indexation import index_pdf
        with self.assertRaises(PermissionError):
            index_pdf("test.pdf", utilisateur=self.tech)
