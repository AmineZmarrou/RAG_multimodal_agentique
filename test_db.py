"""Diagnostic manuel de la base, sans connexion lors de l’import."""
import os
from contextlib import closing

import psycopg2


def main():
    url = os.getenv("DATABASE_URL")
    if not url:
        raise SystemExit("Définissez DATABASE_URL avant de lancer le diagnostic.")
    try:
        with closing(psycopg2.connect(url)) as conn, conn.cursor() as cur:
            cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            version = cur.fetchone()
    except psycopg2.Error:
        raise SystemExit("Connexion ou requête impossible. Vérifiez DATABASE_URL et PostgreSQL.") from None
    if not version:
        raise SystemExit("Extension vector absente. Exécutez sql/schema.sql.")
    print(f"Connexion réussie. Extension vector installée (version {version[0]}).")


if __name__ == "__main__":
    main()
