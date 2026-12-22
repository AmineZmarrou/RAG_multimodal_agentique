import re
from contextlib import closing, contextmanager

import psycopg2

from .authentication import hacher
from .permissions import verifier_session


@contextmanager
def transaction(db_url, utilisateur, administration=True):
    with closing(psycopg2.connect(db_url)) as conn, conn, conn.cursor() as cur:
        verifier_session(cur, utilisateur, administration=administration)
        yield cur


def _inserer(cur, login, password, role):
    login = login.strip().lower()
    if not re.fullmatch(r"[a-z0-9_.-]{3,64}", login):
        raise ValueError("Identifiant de 3 à 64 caractères parmi a-z, 0-9, point, tiret et _.")
    if role not in ("technicien", "responsable"):
        raise ValueError("Rôle invalide.")
    cur.execute(
        """INSERT INTO public.maintidoc_users (login, password_hash, role)
           VALUES (%s,%s,%s) ON CONFLICT (login) DO NOTHING""",
        (login, hacher(password), role),
    )
    if not cur.rowcount:
        raise ValueError("Identifiant déjà utilisé.")


def comptes_initialises(db_url):
    with closing(psycopg2.connect(db_url)) as conn, conn.cursor() as cur:
        cur.execute("SELECT EXISTS (SELECT 1 FROM public.maintidoc_users)")
        return cur.fetchone()[0]


def premier_responsable(db_url, login, password):
    from ..config import ROOT

    with closing(psycopg2.connect(db_url)) as conn, conn, conn.cursor() as cur:
        cur.execute((ROOT / "sql/users.sql").read_text(encoding="utf8"))
        cur.execute("LOCK TABLE public.maintidoc_users IN EXCLUSIVE MODE")
        cur.execute("SELECT 1 FROM public.maintidoc_users LIMIT 1")
        if cur.fetchone():
            raise ValueError("Initialisation déjà effectuée. Utilisez la gestion des comptes.")
        _inserer(cur, login, password, "responsable")


def comptes(db_url, utilisateur):
    with transaction(db_url, utilisateur) as cur:
        cur.execute("SELECT login, role, active FROM public.maintidoc_users ORDER BY login")
        return cur.fetchall()


def creer(db_url, utilisateur, login, password, role):
    with transaction(db_url, utilisateur) as cur:
        _inserer(cur, login, password, role)


def changer_statut(db_url, utilisateur, login, actif):
    if login == utilisateur.login:
        raise ValueError("Vous ne pouvez pas désactiver votre propre compte.")
    with transaction(db_url, utilisateur) as cur:
        cur.execute("""UPDATE public.maintidoc_users SET active=%s, revision=revision+1
                       WHERE login=%s""", (actif, login))
