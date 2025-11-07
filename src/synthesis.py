# src/synthesis.py
import ollama

def synthesize_results(texts):
    context = "\n\n".join(texts[:3])  # 3 premiers chunks
    prompt = f"""Résume en 3 phrases les idées principales de ces extraits scientifiques :

{context}"""
    try:
        result = ollama.generate(model="gemma:2b", prompt=prompt)
        return result.get("response", "Synthèse non disponible.")
    except:
        return "Erreur de synthèse."