
# Puls-Events — Chatbot de recommandation culturelle avec RAG

Projet 9 du parcours Data Scientist — OpenClassrooms.

## Présentation du projet

Puls-Events est un prototype de chatbot permettant de rechercher des événements culturels à Paris à partir des données OpenAgenda.

L'utilisateur peut poser une question en langage naturel, par exemple : « Quels concerts sont prévus à Paris ? ». Le système retrouve les événements pertinents et génère une réponse accompagnée des informations disponibles et de leurs sources.

Le projet repose sur une architecture RAG (*Retrieval-Augmented Generation*) qui combine une recherche documentaire vectorielle avec un modèle de langage. L'objectif est de produire des recommandations fondées sur les événements présents dans les données, plutôt que sur les seules connaissances du modèle.

## 1. Configuration de l'environnement et choix techniques

Le développement a été réalisé en Python 3.12 avec un environnement virtuel pour isoler les dépendances.

| Technologie | Utilisation |
|---|---|
| Python 3.12 | Développement du projet |
| Pandas | Traitement des données OpenAgenda |
| Sentence Transformers / MiniLM | Génération des embeddings |
| FAISS | Indexation et recherche vectorielle |
| LangChain | Organisation de la chaîne RAG |
| Mistral AI | Classification des questions et génération des réponses |
| FastAPI / Pydantic | API REST et validation des entrées |
| Streamlit | Interface de démonstration |
| Docker Compose | Exécution de l'API dans un conteneur |
| Pytest | Tests unitaires |

Le modèle d'embeddings utilisé est `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`. Il produit des vecteurs de 384 dimensions et fonctionne localement sur CPU.

J'ai retenu ce modèle pour sa prise en charge du français et son coût d'utilisation réduit. Le modèle de génération est `mistral-small-latest`, appelé à distance via l'API Mistral.

## 2. Collecte et prétraitement des données OpenAgenda

Les événements proviennent d'OpenAgenda, via l'API utilisée par le projet.

Le prétraitement consiste à nettoyer les descriptions, traiter les champs manquants, conserver les événements concernant Paris et préparer les informations nécessaires à la recherche : titre, description, lieu, dates et URL.

Les scripts principaux sont :

- `docs-rag-agent/src/fetch_openagenda.py`
- `docs-rag-agent/src/preprocess_openagenda.py`

Les données sont enregistrées dans :

- `docs-rag-agent/data/raw/openagenda_api.csv`
- `docs-rag-agent/data/processed/openagenda_clean.csv`

### Volumes du projet

| Indicateur | Résultat |
|---|---:|
| Événements collectés | 11 756 |
| Événements après nettoyage | 11 718 |
| Chunks créés | 38 171 |
| Dimensions des embeddings | 384 |
| Vecteurs FAISS | 38 171 |

Ces chiffres correspondent à l'exécution documentée. Ils doivent être revérifiés si les données sont remplacées ou si l'index est reconstruit.

Pour contrôler le nombre de lignes du CSV :

```bash
python -c "import pandas as pd; print(len(pd.read_csv('docs-rag-agent/data/processed/openagenda_clean.csv')))"
```

## 3. Construction de l'index FAISS

Les descriptions des événements sont découpées en segments de texte avec `RecursiveCharacterTextSplitter`.

Paramètres utilisés :

- `chunk_size=500`
- `chunk_overlap=100`

Le chevauchement permet de conserver une partie du contexte entre les segments.

Chaque chunk est transformé en vecteur avec MiniLM, puis enregistré dans FAISS avec les métadonnées permettant de retrouver l'événement.

Le script de construction est :

`docs-rag-agent/src/build_faiss_index.py`

Pour reconstruire l'index :

```bash
cd docs-rag-agent
python src/build_faiss_index.py
cd ..
```

L'index est sauvegardé dans `docs-rag-agent/data/faiss_index/`, avec les fichiers `index.faiss` et `index.pkl`.

Le même modèle MiniLM est utilisé pour les descriptions et les questions. Cela permet de comparer des vecteurs compatibles.

Lors de la recherche, FAISS récupère jusqu'à 100 chunks candidats. Le service retire les doublons, filtre les événements terminés et conserve jusqu'à cinq événements pour construire la réponse.

## 4. Intégration de LangChain et fonctionnement du RAG

La logique du chatbot se trouve dans `docs-rag-agent/src/rag_service.py`.

Avant la recherche FAISS, une chaîne LangChain transmet la question à Mistral afin d'identifier son intention.

| Catégorie | Traitement |
|---|---|
| `EVENEMENT` | Recherche FAISS et génération d'une recommandation |
| `CONFIRMATION` | Réponse de clarification |
| `HORS_SUJET` | Redirection sans recherche d'événements |

Mistral réalise la classification, LangChain organise l'appel au modèle et Python détermine le traitement à effectuer.

Pour une question culturelle, le déroulement est le suivant :

```text
Question utilisateur
       |
       v
Streamlit
       |
       v
FastAPI - POST /ask
       |
       v
Classification Mistral
       |
       +---- Hors sujet / Confirmation
       |              |
       |       Réponse adaptée
       |
       +---- Événement culturel
                      |
                      v
              Embedding MiniLM
                      |
                      v
              Recherche FAISS
                      |
                      v
              Filtrage des résultats
                      |
                      v
              Contexte OpenAgenda
                      |
                      v
              Génération Mistral
                      |
                      v
              Réponse et sources
```

Le prompt demande à Mistral de s'appuyer sur les informations récupérées et d'éviter l'invention d'événements, de lieux ou de dates.

### Diagramme UML

Le diagramme de séquence décrit les échanges entre Streamlit, FastAPI, RAGService, MiniLM, FAISS et Mistral.

[Consulter le diagramme UML](docs-rag-agent/docs/diagramme_sequence_rag.md)

## 5. Création de l'API FastAPI

L'API est développée dans `docs-rag-agent/src/api.py`.

Elle permet d'interroger le RAG indépendamment de Streamlit. Pydantic assure la validation des requêtes et des clés distinctes protègent les opérations utilisateur et administrateur.

| Méthode | Route | Fonction |
|---|---|---|
| GET | `/health` | Vérification du fonctionnement de l'API |
| POST | `/ask` | Question au chatbot et récupération des sources |
| POST | `/rebuild` | Reconstruction et rechargement de l'index FAISS |

La route `/ask` nécessite `RAG_API_KEY` et la route `/rebuild` nécessite `RAG_ADMIN_KEY`.

`/rebuild` reconstruit l'index à partir du CSV nettoyé existant. Il ne télécharge pas automatiquement de nouvelles données OpenAgenda.

Documentation Swagger :

[http://127.0.0.1:8001/docs](http://127.0.0.1:8001/docs)

## 6. Installation et déploiement

### Prérequis

- Python 3.12
- Git
- Docker Desktop
- Connexion Internet
- Clé API Mistral valide

### Créer l'environnement Python

Depuis PowerShell :

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
```

Depuis Git Bash, pour activer l'environnement :

```bash
source .venv/Scripts/activate
```

Les dépendances sont définies dans `pyproject.toml`.

### Variables d'environnement

Créer `.env` à la racine du projet :

```dotenv
MISTRAL_API_KEY=VOTRE_CLE_MISTRAL
MISTRAL_MODEL=mistral-small-latest
RAG_API_KEY=VOTRE_CLE_UTILISATEUR
RAG_ADMIN_KEY=VOTRE_CLE_ADMIN
RAG_API_URL=http://127.0.0.1:8001
STREAMLIT_DEMO_MODE=false
```

Créer également `.env.docker` :

```dotenv
MISTRAL_API_KEY=VOTRE_CLE_MISTRAL
MISTRAL_MODEL=mistral-small-latest
RAG_API_KEY=VOTRE_CLE_UTILISATEUR
RAG_ADMIN_KEY=VOTRE_CLE_ADMIN
```

Les clés utilisateur et administrateur doivent être différentes. Les fichiers d'environnement ne doivent pas être publiés sur GitHub.

### Démarrer l'API avec Docker

Démarrer Docker Desktop puis exécuter :

```bash
docker compose up -d --build
docker compose ps
docker compose logs --tail=30
```

Vérifier l'API :

```bash
curl http://127.0.0.1:8001/health
```

Résultat attendu :

```json
{"status":"ok"}
```

Après modification du code intégré dans l'image :

```bash
docker compose up -d --build --force-recreate
```

Pour arrêter le conteneur :

```bash
docker compose down
```

### Démarrer Streamlit

Dans un second terminal avec l'environnement virtuel activé :

```bash
python -m streamlit run docs-rag-agent/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Interface :

[http://127.0.0.1:8501](http://127.0.0.1:8501)

Dans cette version du projet, Streamlit est lancé séparément de Docker. Il communique avec l'API FastAPI par HTTP.

Le paramètre `STREAMLIT_DEMO_MODE=false` permet d'utiliser le vrai système RAG plutôt que le mode simulé.

## 7. Tests et évaluation du chatbot

### Jeu de cinq questions annotées

Pour évaluer le système, j'ai constitué un jeu de cinq questions comportant trois recherches d'événements et deux demandes hors sujet.

Chaque question dispose d'une réponse de référence définie à partir des données ou du comportement attendu.

| Test | Question | Objectif |
|---|---|---|
| T01 | Quels détails peux-tu donner sur le concert de Chloé à l’Olympia à Paris ? | Vérifier le titre, le lieu, la date et la source |
| T02 | Où et quand a lieu MEUTE au Zénith de Paris ? | Vérifier le lieu et la date |
| T03 | Peux-tu me présenter l’exposition Édouard Boubat, Carnets d’Amérique à Paris ? | Vérifier les informations de l'exposition |
| T04 | Quelle est la capitale du Japon ? | Vérifier le traitement hors sujet |
| T05 | Peux-tu me donner une recette de gâteau au chocolat ? | Vérifier le traitement hors sujet |

Le jeu de données se trouve dans `evaluation/test_dataset.json`.

### Métriques utilisées

#### Exact Match

L'Exact Match compare la réponse générée à sa réponse de référence après normalisation du texte.

Il vaut 1 lorsque les réponses correspondent exactement et 0 dans le cas contraire.

Cette métrique est stricte et ne tient pas compte des reformulations.

#### Similarité sémantique

Les réponses et leurs références sont transformées en vecteurs avec MiniLM. La similarité cosinus mesure leur proximité de sens.

Cette mesure ne garantit pas que toutes les informations soient exactes.

#### Contrôles métier

Les tests vérifient également les informations attendues pour les événements ainsi que l'absence de sources pour les questions hors sujet.

Une vérification humaine permet ensuite d'examiner les réponses et leurs éventuelles imprécisions.

### Résultats obtenus

| Test | Exact Match | Similarité cosinus | Validation humaine |
|---|---:|---:|---|
| T01 — Chloé | 0 | 0,819 | CORRECTE |
| T02 — MEUTE | 0 | 0,665 | CORRECTE |
| T03 — Édouard Boubat | 0 | 0,765 | CORRECTE |
| T04 — Japon | 0 | 0,992 | CORRECTE |
| T05 — Recette | 0 | 0,992 | CORRECTE |

| Indicateur | Résultat |
|---|---:|
| Exact Match moyen | **0,000** |
| Similarité moyenne sur cinq questions | **0,847** |
| Similarité moyenne sur les trois questions culturelles | **0,749** |
| Contrôles métier automatisés | **5/5** |
| Réponses validées après vérification humaine | **5/5** |

L'Exact Match reste nul car aucune réponse n'est formulée exactement comme sa référence. Cela ne signifie pas que toutes les réponses sont incorrectes.

La similarité globale de 0,847 est influencée par les deux questions hors sujet dont les réponses sont presque identiques aux références. Pour les trois questions culturelles, la moyenne est de 0,749.

Les réponses ont également été vérifiées à partir des données OpenAgenda.

Pour T02, les données indiquent un concert MEUTE au Zénith Paris - La Villette le 15 mai 2027, avec un début à 18 h UTC et une fin à 21 h UTC.

Pour T03, la description OpenAgenda confirme les références au Bicentenaire de la Photographie et à la photographie humaniste d'après-guerre.

Les cinq réponses ont été jugées correctes après cette vérification. Il s'agit d'une révision des verdicts humains : **les scores automatiques de l'exécution conservée n'ont pas été modifiés**.

Ces résultats concernent seulement cinq questions. Ils ne constituent pas une garantie de fiabilité générale du chatbot.

### Fichiers d'évaluation

| Fichier | Utilisation |
|---|---|
| `evaluation/test_dataset.json` | Questions et réponses de référence |
| `evaluation/metrics.py` | Calcul des métriques |
| `evaluation/test_metrics.py` | Tests unitaires |
| `evaluation/evaluate_rag.py` | Exécution des cinq questions et calcul des scores |
| `evaluation/annotations_manuelles.csv` | Première évaluation humaine |
| `evaluation/annotations_manuelles_validees.csv` | Verdicts après vérification |
| `evaluation/results/evaluation_reference.csv` | Résultats initiaux conservés |
| `evaluation/results/evaluation_reference_revisee.csv` | Résultats avec verdicts révisés |
| `evaluation/results/evaluation_results.csv` | Résultats de la dernière exécution |

Pour lancer les tests unitaires :

```bash
python -m pytest evaluation/test_metrics.py -q
```

Pour lancer l'évaluation sur l'API :

```bash
python evaluation/evaluate_rag.py --url http://127.0.0.1:8001
```

Cette commande effectue des appels à Mistral qui peuvent être facturés.

Une nouvelle exécution peut produire d'autres réponses. Les annotations humaines doivent alors être réexaminées avant de présenter un nouveau bilan.

### Limites de l'évaluation

Le jeu de cinq questions permet une première vérification reproductible, mais reste limité.

L'Exact Match ne reconnaît pas les reformulations. La similarité sémantique ne garantit pas l'exactitude des dates ou des lieux. Les contrôles métier vérifient certains éléments attendus, sans mesurer complètement la fidélité des réponses aux chunks récupérés.

Une amélioration serait d'élargir le jeu de tests et d'utiliser des métriques RAGAS comme la *faithfulness*, la *response relevancy* et la *context precision*.

Aucun score RAGAS n'a encore été calculé dans ce projet.

## 8. Organisation du projet

```text
Projet9_systeme_rag/
├── docs-rag-agent/
│   ├── data/
│   │   ├── raw/
│   │   ├── processed/
│   │   └── faiss_index/
│   ├── docs/
│   │   └── diagramme_sequence_rag.md
│   ├── src/
│   │   ├── fetch_openagenda.py
│   │   ├── preprocess_openagenda.py
│   │   ├── build_faiss_index.py
│   │   ├── search_events.py
│   │   ├── rag_service.py
│   │   └── api.py
│   ├── tests/
│   └── streamlit_app.py
├── evaluation/
│   ├── test_dataset.json
│   ├── metrics.py
│   ├── test_metrics.py
│   ├── evaluate_rag.py
│   ├── integrer_annotations.py
│   ├── annotations_manuelles.csv
│   ├── annotations_manuelles_validees.csv
│   └── results/
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── .gitignore
└── README.md
```

## 9. Limites et perspectives

Le prototype reste dépendant de la qualité et de l'actualité des données OpenAgenda.

Les principales limites concernent la vérification des séances à une date précise, les événements complets ou annulés, l'actualisation des données et la couverture encore réduite du jeu d'évaluation.

Le chatbot ne conserve pas l'historique des conversations. Chaque question est traitée indépendamment.

Les prochaines améliorations seraient d'automatiser la mise à jour des événements, d'améliorer les filtres temporels et d'élargir l'évaluation à davantage de questions.

## Conclusion

Ce projet m'a permis de construire un système de recommandation culturelle reposant sur une recherche vectorielle et un modèle de langage.

Les données OpenAgenda sont préparées et indexées avec MiniLM et FAISS. LangChain organise le traitement des questions et Mistral génère les réponses. FastAPI expose les fonctionnalités et Docker permet de lancer le service dans un environnement reproductible.

L'évaluation réalisée sur cinq questions montre que le système répond correctement aux cas vérifiés, tout en soulignant les limites des métriques automatiques et la nécessité d'une vérification des informations métier.

## Liens utiles

- [Repository GitHub](https://github.com/jasonniba/puls-events-rag)
- [Diagramme UML](docs-rag-agent/docs/diagramme_sequence_rag.md)
- [Swagger - documentation de l'API](http://127.0.0.1:8001/docs)
- [Streamlit - interface du chatbot](http://127.0.0.1:8501)

Les adresses Swagger et Streamlit sont locales et nécessitent que les services soient démarrés sur l'ordinateur utilisé.
