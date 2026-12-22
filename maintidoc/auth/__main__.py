"""Initialisation privée depuis le terminal du serveur."""
import os
from getpass import getpass

import psycopg2

from .users import premier_responsable
from .authentication import MIN_PASSWORD, valider_longueur


def main():
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        raise SystemExit("Définissez DATABASE_URL.")
    login = input("Identifiant du premier responsable : ")
    while True:
        password = getpass(f"Mot de passe ({MIN_PASSWORD} caractères minimum) : ")
        try:
            valider_longueur(password)
        except ValueError as erreur:
            print(erreur)
            continue
        if password == getpass("Confirmez le mot de passe : "):
            break
        print("Les mots de passe diffèrent. Réessayez.")
    try:
        premier_responsable(db_url, login, password)
    except ValueError as erreur:
        raise SystemExit(str(erreur)) from None
    except psycopg2.Error:
        raise SystemExit("Initialisation impossible. Vérifiez la connexion et les droits PostgreSQL.") from None
    print("Compte créé. Vous pouvez vous connecter à MaintiDoc.")


if __name__ == "__main__":
    main()
