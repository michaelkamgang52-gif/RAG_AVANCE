import os
import re
import torch  # Déplacé en haut pour éviter les erreurs d'initialisation globale
from concurrent.futures import ThreadPoolExecutor

from langchain_community.document_loaders import PyPDFDirectoryLoader, UnstructuredFileLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

DATA_DIR = "data/"
DB_DIR = "db/"
BATCH_SIZE = 200  # Réduit pour éviter les problèmes de mémoire

def ensure_dirs():
    for folder in [DATA_DIR, DB_DIR]:
        if not os.path.exists(folder):
            os.makedirs(folder)

def load_documents():
    print(" Étape 1 : Chargement des articles scientifiques PDF...")
    try:
        # Essayer d'abord avec PyPDFLoader (plus rapide)
        loader = PyPDFDirectoryLoader(DATA_DIR)
        docs = loader.load()
        if not docs:
            raise ValueError("Aucun document chargé avec PyPDFLoader.")
    except Exception as e:
        # Si échec, utiliser UnstructuredFileLoader (gère l'OCR)
        print(f" Passage à UnstructuredFileLoader pour l'OCR... (Raison : {e})")
        loader = UnstructuredFileLoader(DATA_DIR, mode="elements")
        docs = loader.load()

    print(f" {len(docs)} pages extraites.")
    return docs

def enrich_metadata(docs):
    """Enrichit les métadonnées pour des articles scientifiques."""
    for doc in docs:
        source = doc.metadata.get("source", "")
        filename = os.path.basename(source)
        
        # Extrait le premier groupe de chiffres (ex: l'ID Arxiv 2302.04439 ou l'ID 3555776)
        match = re.search(r"(\d{4,})", filename)
        doc.metadata["document_id"] = match.group(1) if match else filename
        doc.metadata["fichier"] = filename
    return docs

def split_documents(docs):
    print("\n Étape 2 : Découpage en morceaux (chunks)...")
    # Séparateurs adaptés aux structures d'articles scientifiques (Abstract, Sections, Paragraphs)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=512,
        chunk_overlap=100,
        separators=["\n\nAbstract", "\n\n1. ", "\n\n2. ", "\n\n3. ", "\n\nReferences", "\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    # Extraire une section ou un en-tête s'il existe
    for chunk in chunks:
        match = re.search(r"(?:Section|SECTION|\b\d\.\d?)\s*([A-Za-z ]+)", chunk.page_content)
        if match:
            chunk.metadata["section_id"] = match.group(0).strip()
        else:
            chunk.metadata["section_id"] = "General"

    print(f" {len(chunks)} morceaux créés.")
    return chunks

def add_e5_prefix(chunks):
    for chunk in chunks:
        if not chunk.page_content.startswith("passage: "):
            chunk.page_content = "passage: " + chunk.page_content
    return chunks

def build_vectorstore(chunks, emb):
    print("\n Étape 4 : Construction et persistance de la base vectorielle...")
    db = Chroma.from_documents(
        documents=chunks,
        embedding=emb,
        collection_name="contrats",  # Laissez "contrats" si votre fichier search.py cible ce nom précis
        persist_directory=DB_DIR,
    )
    return db

def main():
    ensure_dirs()

    docs = load_documents()
    if not docs:
        print(" Aucun document trouvé. Fin du processus.")
        return

    docs = enrich_metadata(docs)
    chunks = split_documents(docs)
    chunks = add_e5_prefix(chunks)

    print("\n Étape 3 : Initialisation du modèle d'embedding...")
    emb = HuggingFaceEmbeddings(
        model_name="intfloat/multilingual-e5-base",
        model_kwargs={"device": "cuda" if torch.cuda.is_available() else "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    build_vectorstore(chunks, emb)

    print(f"\n Indexation terminée avec succès dans '{DB_DIR}' !")
    print(
        "ℹ  Au moment de la recherche, préfixez les questions par 'query: ' "
        "avant de les passer à l'embedding, pour rester cohérent avec l'indexation."
    )

if __name__ == "__main__":
    main()
