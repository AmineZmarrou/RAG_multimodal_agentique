import time

import streamlit as st

from .authentication import connecter, MIN_PASSWORD, MAX_PASSWORD
from .users import changer_statut, comptes, comptes_initialises, creer, transaction


def deconnexion():
    st.session_state.clear()


def session(db_url):
    utilisateur = st.session_state.get("utilisateur")
    if utilisateur and time.monotonic() - st.session_state.get("activite", 0) < 1800:
        with transaction(db_url, utilisateur, administration=False):
            pass
        st.session_state.activite = time.monotonic()
        return utilisateur
    if utilisateur:
        deconnexion()
    if not comptes_initialises(db_url):
        st.subheader("Première connexion")
        st.info("Aucun compte créé. Dans PowerShell, depuis le dossier du projet, "
                "exécutez cette commande pour créer le premier responsable.")
        st.code(r".\.venv\Scripts\python.exe -m maintidoc.auth", language="powershell")
        st.caption(f"Choisissez un identifiant et un mot de passe d’au moins {MIN_PASSWORD} caractères.")
        st.button("Actualiser après la création du compte")
        st.stop()
    with st.form("connexion", clear_on_submit=True):
        st.subheader("Connexion")
        login = st.text_input("Identifiant", max_chars=64)
        password = st.text_input("Mot de passe", type="password", max_chars=MAX_PASSWORD)
        valider = st.form_submit_button("Se connecter", type="primary")
    if valider:
        utilisateur = connecter(db_url, login, password)
        if utilisateur:
            st.session_state.utilisateur = utilisateur
            st.session_state.activite = time.monotonic()
            st.rerun()
        st.error("Connexion refusée. Vérifiez vos identifiants ou réessayez plus tard.")
    st.stop()


def gestion_comptes(db_url, utilisateur):
    if not utilisateur.responsable:
        return
    with st.expander("Gestion des comptes"):
        with st.form("creation", clear_on_submit=True):
            login = st.text_input("Nouvel identifiant", max_chars=64)
            password = st.text_input("Mot de passe initial", type="password",
                                     help=f"{MIN_PASSWORD} caractères minimum", max_chars=MAX_PASSWORD)
            role = st.selectbox("Rôle", ["technicien", "responsable"])
            if st.form_submit_button("Créer le compte"):
                try:
                    creer(db_url, utilisateur, login, password, role)
                    st.success("Compte créé.")
                except ValueError as erreur:
                    st.error(str(erreur))
        for nom, role, actif in comptes(db_url, utilisateur):
            st.text(f"{nom} · {role} · {'actif' if actif else 'inactif'}")
            if nom != utilisateur.login and st.button(
                "Désactiver" if actif else "Réactiver", key=f"statut_{nom}_{actif}"
            ):
                changer_statut(db_url, utilisateur, nom, not actif)
                st.rerun()
