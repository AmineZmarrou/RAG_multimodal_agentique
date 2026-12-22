"""Fusion par rang et inférence locale des modèles de recherche."""
from collections import defaultdict
from functools import lru_cache
from threading import RLock

import numpy as np

from .installer_recherche import DOSSIER, MODELES


def fusion_rrf(*listes, k=60):
    scores = defaultdict(float)
    for liste in listes:
        for rang, identifiant in enumerate(dict.fromkeys(liste), 1):
            scores[identifiant] += 1 / (k + rang)
    return sorted(scores, key=scores.get, reverse=True)


def disponible(nom):
    return all((DOSSIER / nom / fichier).is_file()
               for fichier in ("tokenizer.json", MODELES[nom][2]))


_verrou = RLock()


@lru_cache(maxsize=2)
def _modele(nom):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    dossier = DOSSIER / nom
    tokenizer = Tokenizer.from_file(str(dossier / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=512)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.enable_cpu_mem_arena = False
    session = ort.InferenceSession(str(dossier / MODELES[nom][2]), options,
                                   providers=["CPUExecutionProvider"])
    return tokenizer, session


def _calcul(nom, texte, paire=None):
    with _verrou:
        tokenizer, session = _modele(nom)
        entree = tokenizer.encode(texte[:12000], paire[:12000] if paire else None)
        valeurs = {"input_ids": entree.ids, "attention_mask": entree.attention_mask,
                   "token_type_ids": entree.type_ids}
        inputs = {i.name: np.asarray([valeurs[i.name]], dtype=np.int64)
                  for i in session.get_inputs()}
        return session.run(None, inputs)[0]


def encoder_bge(texte):
    sortie = _calcul("bge", texte)
    vecteur = sortie[0, 0] if sortie.ndim == 3 else sortie[0]
    norme = np.linalg.norm(vecteur)
    if vecteur.shape != (1024,) or not np.isfinite(norme) or norme == 0:
        raise ValueError("Vecteur BGE-M3 invalide.")
    return (vecteur / norme).tolist()


def reclasser(question, candidats):
    """Évaluer chaque paire question/passage sans envoyer de données au réseau."""
    notes = [
        dict(s, score_tri=float(_calcul("reranker", question, s["contenu"])[0, 0]))
        for s in candidats
    ]
    return sorted(notes, key=lambda s: s["score_tri"], reverse=True)
