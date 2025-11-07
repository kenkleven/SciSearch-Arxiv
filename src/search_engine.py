# src/search_engine.py
import chromadb
import ollama
from rank_bm25 import BM25Okapi
from typing import List, Tuple, Dict, Any, Set, Optional
import numpy as np

class HybridSearchEngine:
    def __init__(self, chroma_path: str = "vector_db", collection_name: str = "arxiv_papers"):
        self.client = chromadb.PersistentClient(path=chroma_path)
        self.collection = self.client.get_collection(name=collection_name)
        self.documents = self._load_documents()
        self.bm25 = BM25Okapi([doc for _, doc, _ in self.documents])

    # -------------------------------------------------
    def _load_documents(self) -> List[Tuple[str, str, Dict[str, Any]]]:
        """Charge (id, texte, métadonnées) depuis Chroma."""
        try:
            results = self.collection.get(include=["documents", "metadatas"])
            return [
                (doc_id, document, metadata)
                for doc_id, document, metadata in zip(
                    results["ids"], results["documents"], results["metadatas"]
                )
            ]
        except Exception as e:
            print(f"[Load Documents] Erreur : {e}")
            return []

    # -------------------------------------------------
    def expand_query(self, query: str) -> List[str]:
        """Reformule la requête avec Gemma."""
        prompt = f"""Reformule cette requête scientifique en 3 variantes plus précises et techniques.
Réponds UNIQUEMENT avec les 3 requêtes, une par ligne, sans numérotation :

{query}"""
        try:
            result = ollama.generate(model="gemma:2b", prompt=prompt)
            if not isinstance(result, dict):
                return [query]
            text = result.get("response", "").strip()
            variants = [
                line.strip() for line in text.split("\n")
                if line.strip() and len(line.strip()) > 10
            ][:3]
            return [query] + variants
        except Exception as e:
            print(f"[Query Expansion] Erreur : {e}")
            return [query]

    # -------------------------------------------------
    def get_facets(self) -> Dict[str, List[Any]]:
        """Récupère les facettes dynamiques."""
        try:
            results = self.collection.get(include=["metadatas"])
            metas = results["metadatas"]
        except Exception as e:
            print(f"[Facets] Erreur : {e}")
            return {"years": [], "categories": [], "authors": []}

        years: Set[int] = set()
        categories: Set[str] = set()
        authors: Set[str] = set()

        for meta in metas:
            if not isinstance(meta, dict):
                continue

            # Année
            y = meta.get("year")
            if isinstance(y, int) and y >= 1900:
                years.add(y)

            # Catégories
            c = meta.get("categories", "")
            if isinstance(c, str):
                categories.update([cat for cat in c.split() if cat.startswith(("cs.", "stat.", "physics."))])

            # Auteurs
            a = meta.get("authors", "")
            if isinstance(a, str):
                authors.update([auth.strip() for auth in a.split(",") if auth.strip()][:2])

        return {
            "years": sorted(years, reverse=True),
            "categories": sorted(categories),
            "authors": sorted(authors)
        }

    # -------------------------------------------------
    def search(
        self,
        query: str,
        top_k: int = 10,
        alpha: float = 0.7,
        filters: Optional[Dict[str, List]] = None
    ) -> List[Tuple[str, Dict[str, Any]]]:
        """
        Recherche hybride : sémantique (Chroma) + lexicale (BM25)
        Retourne [(doc_id, result_dict), ...]
        """
        filters = filters or {}
        expanded_queries = self.expand_query(query)

        # Scores sémantiques
        semantic_scores = {}
        for q in expanded_queries:
            try:
                results = self.collection.query(
                    query_texts=[q],
                    n_results=top_k,
                    where=self._build_where(filters)
                )
                for doc_id, dist in zip(results["ids"][0], results["distances"][0]):
                    semantic_scores[doc_id] = min(semantic_scores.get(doc_id, 1.0), dist)
            except:
                continue

        # Scores BM25
        bm25_scores = np.zeros(len(self.documents))
        for q in expanded_queries:
            scores = self.bm25.get_scores(q.split())
            bm25_scores = np.maximum(bm25_scores, scores)
        bm25_norm = (bm25_scores - bm25_scores.min()) / (bm25_scores.max() - bm25_scores.min() + 1e-8)

        # Fusion
        final_scores = {}
        for i, (doc_id, _, _) in enumerate(self.documents):
            sem_score = 1 - semantic_scores.get(doc_id, 1.0)  # distance → similarité
            bm25_score = bm25_norm[i]
            final_scores[doc_id] = alpha * sem_score + (1 - alpha) * bm25_score

        # Top K
        ranked_ids = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        results = []
        for doc_id, _ in ranked_ids:
            try:
                res = self.collection.get(ids=[doc_id], include=["documents", "metadatas"])
                results.append((doc_id, {
                    "document": res["documents"][0],
                    "metadata": res["metadatas"][0]
                }))
            except:
                continue
        return results

    # -------------------------------------------------
    def _build_where(self, filters: Dict[str, List]) -> Dict:
        """Construit la clause WHERE pour Chroma."""
        where = {}
        if filters.get("year"):
            where["year"] = {"$in": filters["year"]}
        if filters.get("categories"):
            where["categories"] = {"$in": filters["categories"]}
        if filters.get("authors"):
            where["authors"] = {"$in": filters["authors"]}
        return where if where else {}