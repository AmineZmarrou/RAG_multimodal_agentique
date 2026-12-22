from dataclasses import dataclass


@dataclass(frozen=True)
class Utilisateur:
    login: str
    role: str
    revision: int

    @property
    def responsable(self):
        return self.role == "responsable"

    @property
    def groupes(self):
        if self.responsable:
            return ["techniciens", "responsables"]
        if self.role == "technicien":
            return ["techniciens"]
        return []


def verifier_session(cur, utilisateur, *, administration=False):
    """Revalider les droits dans la transaction qui accède aux données."""
    cur.execute(
        """SELECT role, revision FROM public.maintidoc_users
           WHERE login = %s AND active FOR SHARE""",
        (utilisateur.login,),
    )
    if (cur.fetchone() != (utilisateur.role, utilisateur.revision)
            or not utilisateur.groupes or (administration and not utilisateur.responsable)):
        raise PermissionError("Session expirée ou droits insuffisants.")
