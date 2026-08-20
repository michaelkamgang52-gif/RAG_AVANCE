# RAG_AVANCE — Système RAG pour l'analyse de documents scientifiques

## 1. Présentation du projet

**RAG_AVANCE** est un système avancé de **Retrieval-Augmented Generation (RAG)** développé en Python 3.11+ pour l'analyse intelligente de documents scientifiques, notamment dans les domaines de l'**IoMT (Internet of Medical Things)** et de la **sécurité**.

Le système combine plusieurs techniques de recherche et de génération :

- recherche sémantique dense ;
- recherche lexicale BM25 ;
- fusion des résultats par **Reciprocal Rank Fusion (RRF)** ;
- reranking par **Cross-Encoder** ;
- génération de réponses avec un LLM hébergé sur **Groq Cloud** ;
- génération de réponses strictement basées sur les documents retrouvés ;
- référencement des sources utilisées dans les réponses.

L'objectif principal est de fournir des réponses **pertinentes, traçables et fortement contraintes par les documents disponibles**, tout en limitant les risques d'hallucination du modèle.

---

# 2. Architecture générale

```text
                         ┌─────────────────────┐
                         │   Documents PDF     │
                         │  Articles scientifiques
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │     ingest.py       │
                         │                     │
                         │ Chargement           │
                         │ Découpage            │
                         │ Embeddings            │
                         │ Métadonnées           │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │   Chroma Vector DB  │
                         └──────────┬──────────┘
                                    │
                    ┌───────────────┴───────────────┐
                    │                               │
                    ▼                               ▼
          ┌──────────────────┐            ┌──────────────────┐
          │ Recherche Dense  │            │ Recherche BM25   │
          │ E5 + Chroma      │            │ Recherche Sparse  │
          └────────┬─────────┘            └────────┬─────────┘
                   │                               │
                   └───────────────┬───────────────┘
                                   ▼
                         ┌─────────────────────┐
                         │        RRF          │
                         │ Fusion des résultats│
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │    Cross-Encoder    │
                         │ BGE Reranker        │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │  Top 5 passages     │
                         │     pertinents      │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │      answer.py      │
                         │ Construction prompt │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │      Groq Cloud     │
                         │  openai/gpt-oss-120b│
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │ Réponse sourcée    │
                         └─────────────────────┘

3. Structure du projet

RAG_AVANCE/
│
├── data/
│   └── *.pdf
│
├── db/
│   └── Chroma Vector Store
│
├── .env
├── .gitignore
│
├── config.py
├── ingest.py
├── search.py
├── answer.py
│
└── README.md

Description des composants
Élément	Rôle
data/	Contient les documents PDF à analyser
db/	Stockage persistant de la base vectorielle Chroma
.env	Variables d'environnement et clés API
.gitignore	Protection des fichiers sensibles et fichiers locaux
config.py	Configuration globale du projet
ingest.py	Pipeline d'ingestion et d'indexation
search.py	Moteur de recherche hybride et reranking
answer.py	Génération des réponses avec Groq
README.md	Documentation du projet
4. Pipeline d'ingestion — ingest.py

Le fichier ingest.py constitue le point d'entrée des documents dans le système RAG.

4.1 Chargement des documents

Le système utilise :

PyPDFDirectoryLoader

pour charger automatiquement les documents PDF présents dans le répertoire data/.

Un mécanisme de fallback utilisant :

UnstructuredFileLoader

est prévu pour permettre une récupération lorsque le chargement standard rencontre des difficultés.

4.2 Découpage des documents

Les documents sont découpés en passages à l'aide de :

RecursiveCharacterTextSplitter

Configuration actuelle :

chunk_size    = 512
chunk_overlap = 100

Le découpage prend également en compte certaines structures caractéristiques des articles scientifiques :

Abstract ;
sections numérotées ;
paragraphes ;
phrases.

Cette stratégie permet de conserver autant que possible la structure sémantique des documents.

4.3 Génération des embeddings

Le modèle utilisé est :

intfloat/multilingual-e5-base

Les passages sont indexés avec le préfixe :

passage:

Cette convention est conservée afin de respecter le fonctionnement attendu par le modèle E5.

4.4 Stockage vectoriel

Les embeddings sont stockés dans :

Chroma

La base vectorielle est persistante et située dans :

db/

Elle permet de retrouver rapidement les passages sémantiquement proches d'une question.

4.5 Gestion des métadonnées

Chaque passage conserve notamment des informations permettant de retrouver son origine :

fichier
section_id
page

Ces métadonnées sont essentielles pour la traçabilité des réponses générées.

5. Recherche hybride — search.py

Le moteur de recherche repose sur deux approches complémentaires.

Recherche hybride
       │
       ├───────────────┐
       │               │
       ▼               ▼
Recherche dense    Recherche sparse
       │               │
       ▼               ▼
    Chroma            BM25
       │               │
       └───────┬───────┘
               ▼
              RRF
               │
               ▼
          Cross-Encoder
               │
               ▼
          Top 5 passages
5.1 Recherche sémantique

La recherche dense utilise la base Chroma et les embeddings E5.

Configuration :

TOP_K_SEMANTIC = 20

Les requêtes sont préfixées par :

query:

Exemple conceptuel :

query: security in IoMT

Le préfixe query: doit être conservé afin de rester cohérent avec le format utilisé lors de l'indexation.

6. Recherche lexicale BM25

La seconde branche utilise :

BM25Retriever

Elle permet notamment de retrouver des documents à partir :

de mots-clés ;
de termes techniques ;
de métriques ;
de chaînes exactes ;
de formulations précises.

Configuration :

TOP_K_BM25 = 20

Cette approche complète la recherche sémantique en permettant de mieux capturer certaines correspondances lexicales.

7. Fusion des résultats avec RRF

Les résultats provenant de la recherche dense et de BM25 sont fusionnés avec :

Reciprocal Rank Fusion (RRF)

Paramètre :

RRF_K = 60

Les deux méthodes disposent actuellement d'un poids équivalent :

[0.5, 0.5]

L'objectif est de combiner les avantages :

Recherche sémantique
        +
Recherche lexicale
        ↓
Résultats plus robustes
8. Reranking par Cross-Encoder

Après la fusion RRF, les passages candidats sont réévalués par un Cross-Encoder :

BAAI/bge-reranker-base

Le modèle analyse directement la relation entre :

Question ↔ Passage

afin d'obtenir un classement plus précis.

Le système conserve finalement :

TOP_K_FINAL = 5

passages.

20 Dense
   +
20 BM25
   ↓
RRF
   ↓
Cross-Encoder
   ↓
5 passages finaux
9. Génération des réponses — answer.py

Le fichier answer.py constitue la couche de génération.

Il reçoit :

Question utilisateur
        +
Top 5 passages récupérés
        +
Métadonnées des documents

puis construit le contexte envoyé au LLM.

10. Modèle de langage

La génération est réalisée via Groq Cloud.

Le projet utilise le SDK officiel Groq et le modèle :

openai/gpt-oss-120b

La clé API est stockée dans le fichier .env.


11. Politique ZÉRO INVENTION

Une contrainte fondamentale du système est appliquée au niveau du prompt.

Le modèle doit répondre uniquement à partir du contexte récupéré.

Il lui est explicitement demandé :

ZÉRO INVENTION

Si les documents récupérés ne contiennent pas explicitement la réponse, le système doit retourner :

Je n'ai pas trouvé d'information pertinente dans les documents fournis.

Cette stratégie vise à limiter les hallucinations et à empêcher le modèle de compléter une information absente par ses connaissances générales.

12. Traçabilité des sources

Chaque passage récupéré est accompagné de ses métadonnées.

Le contexte transmis au modèle peut ainsi contenir des références du type :

[Nom du fichier, Section, Page]

La réponse générée doit pouvoir être reliée aux documents utilisés.

Exemple de référence attendue :

[article_security.pdf, Section 3, Page 7]

Cette fonctionnalité est particulièrement importante pour les applications scientifiques où la vérification de la source est essentielle.

13. Flux complet d'une requête

Lorsqu'un utilisateur pose une question :

Question utilisateur
        │
        ▼
Recherche Dense
        │
        ├──────────────┐
        │              │
        ▼              ▼
     Chroma           BM25
        │              │
        └──────┬───────┘
               ▼
              RRF
               │
               ▼
        Cross-Encoder
               │
               ▼
        Top 5 passages
               │
               ▼
      Construction contexte
               │
               ▼
        Prompt strict
               │
               ▼
          Groq Cloud
               │
               ▼
       Réponse générée
               │
               ▼
     Réponse avec sources
14. Variables d'environnement

Le projet utilise notamment :

GROQ_API_KEY=.........

Le fichier .env est volontairement exclu du dépôt Git grâce au .gitignore.

Exemple de .gitignore :

.env
.venv/
__pycache__/
db/
*.pyc
15. Principes d'architecture

Le projet respecte plusieurs principes importants.

Séparation des responsabilités

Chaque composant possède une responsabilité précise :

ingest.py
    ↓
Indexation


search.py
    ↓
Recherche + Fusion + Reranking


answer.py
    ↓
Génération


config.py
    ↓
Configuration

Cette séparation facilite la maintenance et l'évolution du système.

16. Contraintes à respecter lors des modifications

Toute modification future du projet doit respecter les règles suivantes.

16. Recherche indépendante du LLM

search.py doit rester indépendant du modèle de génération.

Aucun paramètre spécifique à Groq ou à un autre LLM ne doit être introduit dans le moteur de recherche.

search.py
     ↓
Résultats pertinents
     ↓
answer.py
     ↓
LLM

17. Technologies utilisées
Domaine	Technologie
Langage	Python 3.11+
RAG	LangChain
Vector Store	Chroma
Embeddings	intfloat/multilingual-e5-base
Recherche sparse	BM25
Fusion	RRF
Reranking	BAAI/bge-reranker-base
LLM	openai/gpt-oss-120b
Infrastructure LLM	Groq Cloud
Documents	PDF
Configuration	python-dotenv
18. Résultat du projet

Le projet aboutit à un système RAG capable de :

charger des articles scientifiques ;
découper les documents en passages ;
générer leurs représentations vectorielles ;
stocker les embeddings dans Chroma ;
effectuer simultanément une recherche dense et BM25 ;
fusionner les résultats avec RRF ;
reranker les passages avec un Cross-Encoder ;
sélectionner les cinq passages les plus pertinents ;
construire un contexte documenté ;
interroger un LLM via Groq ;
produire une réponse en français ;
référencer les sources utilisées ;
refuser de générer une réponse lorsque l'information n'est pas présente dans les documents.
19. Principe fondamental

Le système suit la chaîne :

DOCUMENTS
    ↓
INGESTION
    ↓
EMBEDDINGS
    ↓
CHROMA
    ↓
RECHERCHE HYBRIDE
    ↓
RRF
    ↓
CROSS-ENCODER
    ↓
TOP 5 PASSAGES
    ↓
CONTEXTE SOURCÉ
    ↓
GROQ
    ↓
RÉPONSE

L'objectif final est de construire un système RAG fiable, traçable et orienté production, dans lequel la génération du modèle est strictement conditionnée par les informations effectivement retrouvées dans la base documentaire.

