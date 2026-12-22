# MaintiDoc — Assistant RAG multimodal pour la maintenance

MaintiDoc permet à un technicien de charger un PDF, de poser une question en français et de vérifier la réponse en consultant les pages, tableaux et figures retrouvés. Ce dépôt correspond à la première étape du projet. Il inclut l’article *Attention Is All You Need* comme document de démonstration.

## Architecture du dépôt

Les commandes se lancent depuis la racine du projet.

```text
app.py                   Lanceur Streamlit
indexer.py               Lanceur d’indexation des PDF
data/pdfs/               Originaux du corpus documentaire
docs/                    Cahier des charges et énoncé du TP
test_db.py               Diagnostic de la connexion et de pgvector
tableaux.py              Compatibilité avec les anciens imports
maintidoc/
    application.py       Déroulement d’une question dans Streamlit
    cli.py               Options de la commande d’indexation
    config.py            Chemins et modèles
    auth/                Connexion, sessions, gestion des comptes et permissions
    extraction.py        Texte, tableaux, images et vecteurs CLIP
    ocr.py               Détection et lecture des pages scannées
    installer_ocr.py     Installation et vérification des modèles de langue
    indexation.py        Validation et écriture transactionnelle des versions
    recherche.py         Lecture PostgreSQL, filtrage et classement hybride
    classement.py        Fusion RRF et inférence locale BGE-M3 et mMiniLM
    installer_recherche.py  Installation des modèles de recherche quantifiés
    outils.py            Routage et outils LangChain
    generation.py        Contexte, appel à Qwen et contrôle des codes de citation
    tableaux.py          Lecture des valeurs et aperçu du tableau original
    interface.py         Formulaire, sélection des manuels et affichage des sources
sql/schema.sql           Création ou mise à niveau de la base
sql/users.sql            Table des comptes MaintiDoc
tests/                   Tests de régression hors ligne
requirements.txt         Versions des dépendances directes
extracted_images/        Images référencées par les enregistrements PostgreSQL
```

Le module `maintidoc.interface` fournit le modèle CLIP mis en cache par Streamlit. Chaque recherche reçoit le modèle et la sélection du manuel pour la question en cours. L’indexation en ligne de commande fonctionne indépendamment de Streamlit.

Conservez les PDF originaux dans `data/pdfs/` sous leur nom d’indexation pour les aperçus des tableaux. Le chargement Streamlit utilise une copie temporaire. Les tests des pages 17 et 18 utilisent [le manuel Grundfos](data/pdfs/techniciens_de_maintenance.pdf) et sont ignorés si ce manuel manque. Les images restent dans `extracted_images/` pour préserver les liens enregistrés dans PostgreSQL.

Pour indexer un nouveau manuel depuis PowerShell, après configuration de la base, adaptez cette commande au nom du fichier et au type d’équipement.

```powershell
.\.venv\Scripts\python.exe indexer.py ".\data\pdfs\manuel.pdf" --equipement "Circulateur"
```

Pour lancer les tests sans connexion à PostgreSQL ni à Ollama, utilisez PowerShell.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Fonctionnement

1. **Extraction** — `maintidoc/extraction.py` utilise PyMuPDF pour lire le texte, détecter les tableaux et extraire les images du PDF. LlamaIndex découpe le texte en passages.
2. **Indexation** — CLIP calcule les vecteurs de 512 dimensions. BGE-M3 ajoute un vecteur de 1 024 dimensions aux passages, y compris ceux issus de l’OCR, et aux tableaux. Les deux colonnes sont distinctes dans PostgreSQL.
3. **Traitement des images** — Pour chaque image, CLIP sélectionne une catégorie. Le programme la complète avec une légende ou un extrait de la page. La recherche utilise le vecteur visuel et renvoie la description associée.
4. **Recherche** — Dans `maintidoc/outils.py`, un routeur par mots-clés sélectionne un ou plusieurs outils LangChain parmi `chercher_texte`, `chercher_tableaux` et `chercher_images`. Par exemple, « score BLEU » déclenche la recherche dans les tableaux.
5. **Réponse** — Qwen 2.5, exécuté localement via Ollama, reçoit la question et le contexte retrouvé. Streamlit affiche la réponse progressivement. L’utilisateur peut ouvrir les passages bruts pour vérifier les citations.

## Installation sous Windows

Prévoir Python 3.11, Git, Ollama et une base PostgreSQL avec l’extension pgvector. Les commandes ci-dessous utilisent PowerShell et Docker pour la base locale. Si vous disposez déjà d’une base compatible, passez directement à la création de la table.

### 1. Télécharger le projet et installer les dépendances

```powershell
git clone https://github.com/AmineZmarrou/RAG_multimodal_agentique.git
cd RAG_multimodal_agentique
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m maintidoc.installer_ocr
.\.venv\Scripts\python.exe -m maintidoc.installer_recherche
```

L’installateur OCR récupère les modèles français et anglais de [Tesseract tessdata_fast 4.1.0](https://github.com/tesseract-ocr/tessdata_fast/tree/4.1.0) dans `data/tessdata/` et vérifie leurs empreintes SHA-256. PyMuPDF effectue ensuite la reconnaissance localement. Si `TESSDATA_PREFIX` est définie, elle doit désigner le dossier contenant `fra.traineddata` et `eng.traineddata`.

L’installateur de recherche télécharge environ 720 Mo dans `data/modeles/` pour [BGE-M3](https://huggingface.co/Xenova/bge-m3) et [mMiniLM multilingue](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1). Les modèles ONNX quantifiés s’exécutent sur le processeur. Les révisions sont fixées dans `installer_recherche.py`. Les questions et les documents restent hors des téléchargements.

#### Classement des résultats

Chaque recherche filtre les groupes et la version avant de classer les candidats. Elle fusionne les 12 premiers résultats lexicaux et vectoriels par Reciprocal Rank Fusion (RRF, k = 60) pour chaque type de source demandé. BGE-M3 traite les textes et tableaux, CLIP les images. Pour le texte et les tableaux, mMiniLM reclasse jusqu’à huit candidats par recherche. Les nombres de clignotements identifiés dans le tableau des défauts sont prioritaires. Le modèle de reclassement est préentraîné, sans adaptation au corpus.

Si les modèles sont absents, la recherche peut utiliser CLIP et la fusion RRF seule. Sur une ancienne installation, appliquez [sql/schema.sql](sql/schema.sql) avant toute nouvelle indexation. Après installation de BGE-M3, les passages dont `embedding_bge` est vide restent accessibles par mots-clés. Réindexez les versions concernées pour compléter leurs vecteurs.

### 2. Créer la base de démonstration

**Avec Neon**, ouvrez l’éditeur SQL de votre propre base et exécutez le contenu de [sql/schema.sql](sql/schema.sql). Passez ensuite à la section 3.

**Avec Docker Desktop**, utilisez le moteur Linux. Dans PowerShell, récupérez sa plateforme et testez le démarrage de l’image pgvector avant de connecter le volume de données.

```powershell
$platform = docker version --format '{{.Server.Os}}/{{.Server.Arch}}'
docker pull --platform $platform pgvector/pgvector:pg16
docker run --rm --platform $platform pgvector/pgvector:pg16 postgres --version
```

Continuez si le test affiche la version de PostgreSQL. Si un ancien conteneur nommé `maintidoc-db` est arrêté avec `exec format error`, conservez-le sous un autre nom avant de recréer le service :

```powershell
docker rename maintidoc-db maintidoc-db-ancien
```

Remplacez `MOT_DE_PASSE_LOCAL` par votre mot de passe. Avec un volume déjà initialisé, utilisez le mot de passe existant.

```powershell
docker run --name maintidoc-db --platform $platform -e POSTGRES_PASSWORD=MOT_DE_PASSE_LOCAL -e POSTGRES_DB=maintidoc -p 127.0.0.1:5432:5432 -v maintidoc-pg:/var/lib/postgresql/data -d pgvector/pgvector:pg16
docker exec maintidoc-db pg_isready -U postgres -d maintidoc
```

Lorsque PostgreSQL affiche `accepting connections`, ouvrez sa console avec `docker exec -it maintidoc-db psql -U postgres -d maintidoc`. Si le test de l’image échoue encore, utilisez le parcours Neon ci-dessus pour poursuivre le projet.

Dans `psql`, copiez et exécutez le contenu de [sql/schema.sql](sql/schema.sql).

Cette mise à jour conserve les anciennes lignes. Pour rendre un ancien manuel visible au groupe `techniciens`, réindexez son PDF avec les métadonnées demandées. Vérifiez que ce groupe est autorisé à le consulter.

Dans `psql`, saisissez `\q` pour revenir à PowerShell.

### 3. Configurer la connexion

Les trois scripts lisent la variable d’environnement `DATABASE_URL`. Définissez-la dans le même terminal que Streamlit.

Le mot de passe Neon précédemment publié doit être renouvelé par le propriétaire du dépôt. Conservez le nouvel identifiant en dehors du code.

Dans le terminal PowerShell qui servira au lancement, configurez votre base et vérifiez la connexion.

```powershell
$env:DATABASE_URL = "postgresql://postgres:MOT_DE_PASSE_LOCAL@localhost:5432/maintidoc"
.\.venv\Scripts\python.exe test_db.py
```

Avec Neon, utilisez votre propre chaîne de connexion à la place de l’adresse locale. Le script affiche la version de l’extension `vector` si la connexion aboutit.

### 4. Initialiser le premier responsable

Une fois `DATABASE_URL` configurée, exécutez cette commande depuis le terminal du serveur. Elle crée la table des comptes si nécessaire et accepte uniquement le tout premier responsable.

```powershell
.\.venv\Scripts\python.exe -m maintidoc.auth
```

Saisissez un identifiant de 3 à 64 caractères (lettres latines sans accent, chiffres, point, tiret ou soulignement) et un mot de passe de 8 caractères minimum pour cette démonstration locale. La saisie du mot de passe est masquée. PostgreSQL conserve une empreinte scrypt avec un sel aléatoire. Après cinq échecs consécutifs, le compte est bloqué pendant cinq minutes.

| Action | Technicien | Responsable |
|---|---|---|
| Interroger les documents et voir les sources du groupe `techniciens` | Oui | Oui |
| Consulter les documents du groupe `responsables` | Non | Oui |
| Indexer ou remplacer une version avec les mêmes droits | Non | Oui |
| Créer, désactiver ou réactiver un autre compte | Non | Oui |

Après connexion, ouvrez **Gestion des comptes** dans la barre latérale pour créer un technicien. La désactivation invalide ses sessions à la prochaine vérification. La session expire après 30 minutes d’inactivité, au prochain échange avec le serveur. Utilisez **Se déconnecter** avant de quitter un poste partagé.

L’indexeur en ligne de commande demande aussi des identifiants de responsable. Ajoutez `--groupe responsables` pour restreindre le document. Le groupe par défaut est `techniciens`. Les droits existants restent inchangés.

Cette version est destinée à la démonstration locale. Les contrôles sont appliqués dans l’application. Réservez l’accès direct aux fichiers, à PostgreSQL et au terminal du serveur aux administrateurs de confiance. Ne publiez pas le serveur Streamlit ni les URL des médias sur Internet.

### 5. Démarrer Ollama et Streamlit

Ouvrez Ollama. Si le service est arrêté, exécutez `ollama serve` dans un deuxième terminal. Dans le terminal du projet, lancez ensuite :

```powershell
ollama pull qwen2.5:1.5b
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Ouvrez l’adresse affichée par Streamlit, généralement <http://localhost:8501>. Le premier chargement de CLIP nécessite une connexion Internet.

## Tester un PDF scanné

Connectez-vous comme responsable, chargez [demo_ocr.pdf](data/pdfs/demo_ocr.pdf), saisissez « Pompe » et conservez le mode automatique. Après indexation, sélectionnez ce document et demandez « Quel est le code machine de la pompe ? ». Une page OCR doit être comptabilisée et la source `ocr_1_1` doit contenir `POMPE 742`.

| Mode Streamlit | Option de l’indexeur | Usage |
|---|---|---|
| Automatique | `--ocr auto` | Conserve le texte natif et lit les pages sans texte, à texte corrompu ou avec une grande image et peu de texte. |
| Toutes les pages | `--ocr force` | Relit chaque page, y compris quand la couche de texte existante est incorrecte. |
| Désactivé | `--ocr off` | Utilise uniquement le texte natif pour les passages. |

Les passages OCR sont recherchés comme du texte et conservent la page, la version et les groupes autorisés. Vérifiez les valeurs techniques sur le scan original. L’OCR peut confondre des caractères et mélanger les colonnes d’un tableau. Pour traiter un scan déjà indexé, réindexez uniquement sa version avec l’OCR actif.

## Tester MaintiDoc avec la borne Eaton Green Motion DC 22

1. Téléchargez le [manuel d’utilisation Eaton Green Motion DC 22 en français (PDF)](https://www.eaton.com/content/dam/eaton/products/emobility/ev-charging/green-motion-dc-22-en-us/eaton-green-motion-dc-22-user-manual-fr-fr.pdf).
2. Chargez ce PDF dans la barre latérale de Streamlit, indiquez « Borne de recharge » comme type d’équipement et cliquez sur **Indexer le PDF dans PGVector**.
3. Après confirmation, posez les questions une par une. Vérifiez l’outil affiché dans Streamlit et comparez chaque résultat à la référence du manuel.

| Recherche | Question à poser | Résultat attendu et référence |
| --- | --- | --- |
| Texte (`chercher_texte`) | Où se trouve le voyant LED de la borne Eaton Green Motion DC 22 ? Cite la page du manuel. | Sur la porte avant. Ouvrez les passages bruts et vérifiez la section 5.1, page 10. |
| Image (`chercher_images`) | Montre la figure 1 de la borne Green Motion DC 22. | Comparez l’illustration renvoyée à la figure 1 du PDF. Vérifiez visuellement que les deux représentent la même vue de la borne. |
| Tableau (`chercher_tableaux`) | Selon le tableau 2, que signifie un voyant orange qui clignote lentement ? | Une mise à jour est en cours. Vérifiez la ligne orange du tableau 2, page 10. |
| Tableau (`chercher_tableaux`) | D’après le tableau 2, que signifie un voyant bleu qui clignote lentement, puis devient fixe ? | Le véhicule est d’abord en charge, puis sa charge est terminée. Vérifiez les deux lignes correspondantes du tableau 2, page 10. |

Si aucun tableau n’a été détecté, l’outil peut afficher un passage textuel sous l’intitulé « tableau ». Les figures extraites sont enregistrées dans `extracted_images/`. Ce dossier doit rester accessible à l’application.

## Tester MaintiDoc avec le circulateur Grundfos UPSe

[Télécharger la notice d’installation et de fonctionnement du circulateur Grundfos UPSe (PDF en français)](https://api.grundfos.com/literature/Grundfosliterature-6860251.pdf)

Sélectionnez `techniciens_de_maintenance.pdf` (25 pages) dans Streamlit. Conservez l’identifiant `techniciens_de_maintenance` et la version `v1.0`, indiquez « Circulateur Grundfos UPSe » comme type d’équipement et cliquez sur **Indexer le PDF dans PGVector**. Attendez la confirmation puis vérifiez le manuel sélectionné.

| Recherche | Question à poser | Résultat attendu et référence |
| --- | --- | --- |
| Texte (`chercher_texte`) | Que signifie le symbole rouge sur le panneau du circulateur UPSe et que fait le circulateur ? Cite la page. | Le rouge signale une alarme et le circulateur s’arrête. Section 11.1, page 17. |
| Texte (`chercher_texte`) | Quelle est la procédure pour purger l'air du circulateur UPSe ? Cite la page. | Régler le mode de régulation sur circulateur de zone, réglage III, puis laisser tourner 15 minutes (sans marche à sec). Section 7.1, page 11. |
| Texte (`chercher_texte`) | Comment modifier la position du boîtier de commande du circulateur UPSe ? Cite la page. | Mettre hors pression, retirer les quatre vis et tourner la tête (par gradations de 90° en position F ou 180° en position FR). Section 5.2, page 9. |
| Image (`chercher_images`) | Montre le schéma du panneau de commande du circulateur UPSe. | Comparez l’image affichée à l’illustration de la section 8.1, page 12 (repères 1 à 5). |
| Image (`chercher_images`) | Montre le schéma d'avertissement et d'alarme sur le panneau de commande. | Affiche la figure `TM082502` comparant le voyant jaune (avertissement) et rouge (alarme). Section 11.1, page 17. |
| Tableau (`chercher_tableaux`) | Selon le tableau des caractéristiques techniques, quelles sont les valeurs minimale et maximale de consommation électrique ? | La consommation approximative va de 3 W à 38 W. Section 12, page 18. |
| Tableau (`chercher_tableaux`) | Selon le tableau des défauts de fonctionnement, que signifie 4 clignotements ? | Marche à sec, arrêt (1 clignotement : circulateur bloqué ; 2 : sous-tension ; 3 : dysfonctionnement électrique). Tableau de la page 17. |

**Scénario de diagnostic à copier dans MaintiDoc**

> Le symbole d’alarme clignote quatre fois en rouge et le circulateur s’arrête. Quel défaut la notice associe-t-elle à ce signal ? Cite la section et la page.

**Réponse attendue.** La notice associe ce signal à la **marche à sec** (section **11.2**, page **17**). Pour vérifier la réponse, ouvrez les passages bruts et cherchez la mention des quatre clignotements. Sur la même page, la section 11.3 associe un seul clignotement rouge à un circulateur bloqué.

## Périmètre du prototype

Le prototype indexe un PDF à la fois. La recherche peut couvrir tous les manuels visibles ou une version précise. Seul le remplacement explicitement confirmé d’une version existante réécrit ses entrées. Le choix des outils repose sur des règles par mots-clés. Chaque question utilise son propre contexte.

Pour démontrer l’usage en maintenance, chargez un manuel contenant une procédure, un schéma de panneau et un tableau de voyants. Le scénario complet prévu par le sujet ajoutera l’analyse d’une photo envoyée par le technicien, la consultation des interventions via MCP et la préparation d’un ticket dont la création exigera une validation humaine. Le fine-tuning, les clients Telegram ou Discord et le déploiement font également partie des étapes suivantes.

MaintiDoc fournit une aide documentaire. Le technicien habilité conserve la responsabilité de l’intervention et l’application ne pilote aucun équipement.

