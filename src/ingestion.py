# src/ingestion.py
import json
import time
from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions
import requests

# ==================== CONFIG ====================
DATA_FILE = Path("data/arxiv/arxiv-metadata-oai-snapshot.json")
PROCESSED_DIR = Path("processed")           # Nouveau !
CHROMA_PATH = Path("vector_db")
COLLECTION_NAME = "arxiv_papers"
CHUNK_SIZE = 500
OVERLAP = 50
EMBEDDING_MODEL = "nomic-embed-text"
MAX_PAPERS = 100
CATEGORIES = ["cs.", "stat.", "physics."]

# ================================================

def wait_for_ollama():
    print("Connexion à Ollama...", end="")
    for _ in range(30):
        try:
            resp = requests.get("http://localhost:11434/api/tags", timeout=2)
            if resp.status_code == 200:
                models = resp.json().get("models", [])
                print(f"\nOllama OK ! {len(models)} modèle(s)")
                return True
        except:
            print(".", end="", flush=True)
            time.sleep(2)
    print("\nERREUR : Ollama non démarré → lancez `ollama serve`")
    return False

def check_embedding_model():
    try:
        resp = requests.post(
            "http://localhost:11434/api/embeddings",
            json={"model": EMBEDDING_MODEL, "prompt": "test"},
            timeout=5
        )
        if resp.status_code == 200:
            print(f"Embedding OK : {EMBEDDING_MODEL}")
            return True
    except:
        pass
    print(f"Modèle manquant → ollama pull {EMBEDDING_MODEL}")
    return False

def safe_str(value, default=""):
    return str(value).strip() if value and str(value).strip() else default

def safe_int(value, default=0):
    try:
        return int(value) if value else default
    except:
        return default

def parse_authors(authors_parsed):
    if not authors_parsed or not isinstance(authors_parsed, list):
        return ""
    authors = []
    for author in authors_parsed[:3]:
        if not isinstance(author, list) or len(author) < 2:
            continue
        last = safe_str(author[0])
        first = safe_str(author[1])
        if not last:
            continue
        initial = first[0] + "." if first else ""
        authors.append(f"{last} {initial}".strip())
    return ", ".join(authors) if authors else ""

def extract_from_oai_line(line):
    try:
        data = json.loads(line)
        categories = safe_str(data.get("categories"))
        if not any(cat in categories for cat in CATEGORIES):
            return None

        title = safe_str(data.get("title")).replace("\n", " ")
        abstract = safe_str(data.get("abstract")).replace("\n", " ")
        full_text = f"{title}\n\n{abstract}".strip()
        if len(full_text) < 50:
            return None

        return full_text, data
    except:
        return None

def chunk_text(text):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i + CHUNK_SIZE])
        chunks.append(chunk)
        i += CHUNK_SIZE - OVERLAP
    return chunks

def save_chunk(paper_dir, chunk_id, text, metadata):
    """Sauvegarde le chunk + métadonnées"""
    chunk_path = paper_dir / f"chunk_{chunk_id}.txt"
    meta_path = paper_dir / f"chunk_{chunk_id}_meta.json"

    chunk_path.write_text(text, encoding="utf-8")
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

def ingest_oai_snapshot():
    print("Démarrage de l'ingestion...\n")

    if not DATA_FILE.exists():
        print(f"Fichier manquant : {DATA_FILE}")
        print("→ Téléchargez : https://www.kaggle.com/datasets/Cornell-University/arxiv")
        return

    if not wait_for_ollama() or not check_embedding_model():
        return

    # === Créer les dossiers ===
    PROCESSED_DIR.mkdir(exist_ok=True)
    CHROMA_PATH.mkdir(exist_ok=True)

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    embedding_fn = embedding_functions.OllamaEmbeddingFunction(
        model_name=EMBEDDING_MODEL,
        url="http://localhost:11434"
    )
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn
    )
    print(f"Collection prête : {COLLECTION_NAME}\n")

    processed = indexed = 0
    with open(DATA_FILE, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f):
            if processed >= MAX_PAPERS:
                break

            result = extract_from_oai_line(line)
            if not result:
                continue

            full_text, metadata = result
            paper_id = safe_str(metadata.get("id"), f"unknown_{line_num}")
            paper_dir = PROCESSED_DIR / paper_id
            paper_dir.mkdir(exist_ok=True)

            # Sauvegarde du texte complet
            (paper_dir / "full_text.txt").write_text(full_text, encoding="utf-8")
            (paper_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

            chunks = chunk_text(full_text)
            version = metadata.get("versions", [{}])[0]
            year = safe_str(version.get("created", ""), "")[:4]

            for i, chunk in enumerate(chunks):
                doc_id = f"{paper_id}_chunk_{i}"
                meta = {
                    "paper_id": paper_id,
                    "title": safe_str(metadata.get("title", ""), "")[:200],
                    "authors": parse_authors(metadata.get("authors_parsed")),
                    "categories": safe_str(metadata.get("categories", "")),
                    "year": safe_int(year, 0),
                    "doi": safe_str(metadata.get("doi", "")),
                    "chunk_id": i,
                    "source": "arxiv",
                    "chunk_text": chunk[:200] + "..."  # preview
                }

                # Sauvegarde locale
                save_chunk(paper_dir, i, chunk, meta)

                # Indexation
                try:
                    collection.add(
                        ids=[doc_id],
                        documents=[chunk],
                        metadatas=[meta]
                    )
                    indexed += 1
                except Exception as e:
                    print(f"Erreur chunk {doc_id}: {e}")

            processed += 1
            if processed % 10 == 0:
                print(f"Traité : {processed} | Indexé : {indexed} chunks | Dossier : {paper_dir}")

            time.sleep(0.05)

    print(f"\nINGESTION TERMINÉE !")
    print(f"{processed} articles → {indexed} chunks indexés")
    print(f"Chunks nettoyés → {PROCESSED_DIR.resolve()}")
    print(f"Base vectorielle → {CHROMA_PATH.resolve()}")

if __name__ == "__main__":
    ingest_oai_snapshot()