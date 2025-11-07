def plot_keyword_trends():
    # À implémenter avec date d'extraction
    pass

def plot_coauthor_network():
    G = nx.Graph()
    # Extraire auteurs des métadonnées
    # G.add_edges_from(cooccurrences)
    fig, ax = plt.subplots()
    nx.draw(G, with_labels=True, node_size=500, font_size=8)
    st.pyplot(fig)