import streamlit as st
import pandas as pd
import plotly.express as px
import networkx as nx
import matplotlib.pyplot as plt
from pathlib import Path

from src.search_engine import HybridSearchEngine
from src.synthesis import synthesize_results

st.set_page_config(page_title="SciSearch", layout="wide", page_icon="magnifying glass")
st.title("SciSearch : Moteur de Recherche Sémantique pour arXiv")

@st.cache_resource
def load_engine():
    return HybridSearchEngine()

engine = load_engine()

# --- Sidebar ---
with st.sidebar:
    st.header("Filtres")
    query = st.text_input("Recherche", placeholder="ex: attention mechanism")
    alpha = st.slider("Poids sémantique", 0.0, 1.0, 0.7, 0.05)
    top_k = st.selectbox("Résultats", [5, 10, 20], index=1)

    selected_years = []
    selected_cats = []
    selected_authors = []

    if query:
        with st.spinner("Chargement des facettes..."):
            facets = engine.get_facets()
        
        col1, col2 = st.columns(2)
        with col1:
            years = facets["years"][:20]
            selected_years = st.multiselect("Année", options=years, default=years[:3])
        with col2:
            cats = facets["categories"][:10]
            selected_cats = st.multiselect("Catégorie", options=cats, default=cats[:2])

        authors = facets["authors"][:15]
        selected_authors = st.multiselect("Auteur", options=authors)

    st.divider()
    st.caption("SciSearch v2 • 100% Local • Open Source")

# --- Recherche ---
if query:
    with st.spinner("Recherche hybride..."):
        results = engine.search(
            query=query,
            top_k=top_k,
            alpha=alpha,
            filters={
                "year": selected_years,
                "categories": selected_cats,
                "authors": selected_authors
            }
        )

    if not results:
        st.warning("Aucun résultat.")
    else:
        st.success(f"{len(results)} résultats")

        tab1, tab2, tab3, tab4 = st.tabs(["Résultats", "Synthèse", "Tendances", "Réseau"])

        with tab1:
            with st.expander("Synthèse (Gemma)", expanded=True):
                texts = [r["document"] for _, r in results]
                summary = synthesize_results(texts)
                st.write(summary)

            for doc_id, res in results:
                m = res["metadata"]
                with st.expander(f"**{m.get('title', 'Sans titre')[:100]}**"):
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.write(res["document"][:1000] + "...")
                    with col2:
                        st.caption(f"Année: {m.get('year', '?')}")
                        st.caption(f"Auteurs: {m.get('authors', '?')}")
                        if m.get("doi"):
                            st.markdown(f"[DOI](https://doi.org/{m['doi']})")

                    bibtex = f"""@article{{{m.get('paper_id', 'unknown')},
  title={{{m.get('title', '')}}},
  author={{{m.get('authors', '')}}},
  year={{{m.get('year', '')}}}
}}"""
                    st.code(bibtex, language="bibtex")

        with tab2:
            st.write(summary)

        with tab3:
            df = pd.DataFrame([
                {"year": r["metadata"].get("year"), "title": r["metadata"].get("title")}
                for _, r in results if r["metadata"].get("year")
            ])
            if not df.empty:
                fig = px.histogram(df, x="year", title="Distribution par année")
                st.plotly_chart(fig, use_container_width=True)

        with tab4:
            G = nx.Graph()
            for _, r in results:
                authors = [a.strip() for a in r["metadata"].get("authors", "").split(",") if a.strip()]
                for i in range(len(authors)):
                    for j in range(i+1, len(authors)):
                        G.add_edge(authors[i], authors[j])
            if len(G.nodes) > 1:
                fig, ax = plt.subplots(figsize=(8, 5))
                nx.draw(G, with_labels=True, node_color="lightblue", node_size=600, font_size=8, ax=ax)
                st.pyplot(fig)
            else:
                st.info("Pas de co-auteurs.")