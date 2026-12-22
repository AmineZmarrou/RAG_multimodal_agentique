"""Authentification locale avec limitation des tentatives par compte."""
import hashlib
import hmac
import secrets
from contextlib import closing

import psycopg2

from .permissions import Utilisateur

MIN_PASSWORD = 8
MAX_PASSWORD = 256


def valider_longueur(password):
    if len(password) < MIN_PASSWORD:
        raise ValueError(f"Le mot de passe doit contenir au moins {MIN_PASSWORD} caractères.")
    if len(password) > MAX_PASSWORD:
        raise ValueError(f"Le mot de passe dépasse {MAX_PASSWORD} caractères.")


def _derive(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=2**17, r=8, p=1,
                          maxmem=192 * 1024**2, dklen=32)


def hacher(password):
    valider_longueur(password)
    salt = secrets.token_bytes(16)
    return f"scrypt-v1${salt.hex()}${_derive(password, salt).hex()}"


def verifier(password, empreinte):
    version, salt, valeur = empreinte.split("$")
    return version == "scrypt-v1" and hmac.compare_digest(
        _derive(password, bytes.fromhex(salt)), bytes.fromhex(valeur)
    )


def connecter(db_url, login, password):
    login = login.strip().lower()
    if len(password) > MAX_PASSWORD or len(login) > 64:
        return None
    with closing(psycopg2.connect(db_url)) as conn, conn, conn.cursor() as cur:
        cur.execute(
            """SELECT password_hash, role, revision FROM public.maintidoc_users
               WHERE login = %s AND active
               AND (locked_until IS NULL OR locked_until <= now()) FOR UPDATE""",
            (login,),
        )
        row = cur.fetchone()
        if not row:
            _derive(password, bytes(16))
            return None
        if not verifier(password, row[0]):
            cur.execute(
                """UPDATE public.maintidoc_users
                   SET failures = (failures + 1) %% 5,
                       locked_until = CASE WHEN failures >= 4
                           THEN now() + interval '5 minutes' END
                   WHERE login = %s""", (login,),
            )
            return None
        cur.execute("UPDATE public.maintidoc_users SET failures=0, locked_until=NULL WHERE login=%s",
                    (login,))
        return Utilisateur(login, row[1], row[2])
