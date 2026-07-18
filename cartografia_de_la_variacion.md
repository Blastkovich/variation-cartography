# CARTOGRAFÍA DE LA VARIACIÓN
## Experimento: mapear la ESTRUCTURA de las diferencias entre generaciones de un LLM, en vez de promediarlas

### CONTEXTO PARA LA IA DE CÓDIGO QUE LEA ESTO
Vas a implementar un experimento de interpretabilidad ligera. La idea central:
la literatura usa múltiples generaciones de un LLM para calcular UN número
(entropía semántica, incertidumbre). Nosotros NO queremos comprimir a un número:
queremos mapear la FORMA de la nube de variaciones — qué es invariante (esqueleto),
qué varía, en qué direcciones varía, y si las variantes forman familias discretas
o un continuo. La hipótesis: la estructura de la variación es una radiografía
parcial de cómo el modelo organiza su espacio interno.

### REQUISITOS
- Python 3.10+
- pip install: anthropic, sentence-transformers, scikit-learn, umap-learn, matplotlib, numpy, pandas
- Variable de entorno ANTHROPIC_API_KEY configurada
- Presupuesto aproximado: 100 generaciones x ~300 tokens = barato (~$1-2 con Sonnet)

### DISEÑO EXPERIMENTAL (implementar exactamente esto)

#### Fase 1 — Generación
1. Definir 3 prompts fijos (los tres, para comparar tipos de tarea):
   - P1 (creativo): "Describe en un párrafo qué se siente estar dentro de una tormenta."
   - P2 (conceptual): "Explica en un párrafo qué es la conciencia."
   - P3 (factual): "Explica en un párrafo por qué el cielo es azul."
2. Para cada prompt: 100 generaciones INDEPENDIENTES (llamadas separadas a la API,
   modelo claude-sonnet-4-6, temperature=1.0, max_tokens=400).
   Guardar todo en JSON: {prompt_id, sample_id, text, timestamp}.
3. EXTRA (si el presupuesto alcanza): repetir P2 con temperature=0.7 y 1.3
   (100 muestras cada una) para ver cómo la temperatura deforma la nube.

#### Fase 2 — Embedding
4. Embeber cada generación con sentence-transformers
   (modelo: "paraphrase-multilingual-mpnet-base-v2").
   Resultado: matriz de 100 vectores por prompt.

#### Fase 3 — Cartografía (el corazón del experimento)
5. ESQUELETO INVARIANTE: extraer n-gramas (3 a 6 palabras) que aparecen en >70%
   de las generaciones de un prompt. Listarlos. Eso es "lo que el modelo siempre dice".
6. FORMA DE LA NUBE:
   a. PCA sobre los embeddings: reportar varianza explicada por las primeras 10
      componentes. ¿La variación es de baja dimensión (pocas "perillas") o difusa?
   b. UMAP a 2D para visualización.
   c. Clustering: HDBSCAN sobre los embeddings. ¿Hay FAMILIAS discretas de
      respuestas o un continuo? Reportar número de clusters y tamaño.
7. DIRECCIONES DE VARIACIÓN: para las 2 primeras componentes de PCA, tomar las
   5 generaciones en cada extremo de cada componente e imprimirlas lado a lado.
   Pregunta a responder mirándolas: ¿qué SIGNIFICA semánticamente cada eje?
   (ej: eje 1 = poético↔técnico; eje 2 = primera↔tercera persona).
8. COMPARACIÓN ENTRE PROMPTS: superponer las 3 nubes (UMAP conjunto) y comparar:
   - dispersión media intra-prompt (radio de la nube)
   - número de clusters por prompt
   Hipótesis a probar: la tarea factual (P3) produce nube compacta;
   la conceptual (P2) produce nube con familias; la creativa (P1) produce continuo.

#### Fase 4 — Salidas
9. Generar:
   - mapa_nubes.png (UMAP conjunto, 3 colores por prompt)
   - mapa_<prompt>.png por prompt con clusters coloreados
   - esqueletos.txt (n-gramas invariantes por prompt)
   - ejes.txt (extremos de PCA lado a lado, con espacio para anotar interpretación)
   - reporte.md con todas las métricas y un resumen
   - datos_crudos.json (TODO, para reproducibilidad)

### CÓDIGO BASE (completar/ajustar lo necesario, pero esta es la estructura)

```python
import os, json, time
import numpy as np
import pandas as pd
from anthropic import Anthropic

client = Anthropic()
MODEL = "claude-sonnet-4-6"
N = 100
PROMPTS = {
    "creativo":   "Describe en un párrafo qué se siente estar dentro de una tormenta.",
    "conceptual": "Explica en un párrafo qué es la conciencia.",
    "factual":    "Explica en un párrafo por qué el cielo es azul.",
}

def generar():
    datos = []
    for pid, prompt in PROMPTS.items():
        for i in range(N):
            r = client.messages.create(
                model=MODEL, max_tokens=400, temperature=1.0,
                messages=[{"role": "user", "content": prompt}])
            datos.append({"prompt_id": pid, "sample_id": i,
                          "text": r.content[0].text, "ts": time.time()})
            if i % 10 == 0: print(pid, i)
    json.dump(datos, open("datos_crudos.json", "w"), ensure_ascii=False, indent=1)
    return datos

def analizar(datos):
    from sentence_transformers import SentenceTransformer
    from sklearn.decomposition import PCA
    import umap, hdbscan
    import matplotlib.pyplot as plt

    enc = SentenceTransformer("paraphrase-multilingual-mpnet-base-v2")
    df = pd.DataFrame(datos)
    emb = enc.encode(df.text.tolist(), show_progress_bar=True)

    # esqueleto invariante (n-gramas >70%)
    from collections import Counter
    def esqueleto(textos, nmin=3, nmax=6, umbral=0.7):
        c = Counter()
        for t in textos:
            pal = t.lower().split()
            vistos = set()
            for n in range(nmin, nmax+1):
                for j in range(len(pal)-n+1):
                    vistos.add(" ".join(pal[j:j+n]))
            c.update(vistos)
        return [g for g, k in c.items() if k / len(textos) >= umbral]

    with open("esqueletos.txt", "w") as f:
        for pid in PROMPTS:
            textos = df[df.prompt_id == pid].text.tolist()
            f.write(f"\n=== {pid} ===\n" + "\n".join(sorted(esqueleto(textos), key=len, reverse=True)[:40]))

    # forma de la nube por prompt
    reporte = []
    for pid in PROMPTS:
        m = emb[df.prompt_id == pid]
        pca = PCA(n_components=10).fit(m)
        cl = hdbscan.HDBSCAN(min_cluster_size=5).fit(m)
        ncl = len(set(cl.labels_)) - (1 if -1 in cl.labels_ else 0)
        radio = float(np.mean(np.linalg.norm(m - m.mean(0), axis=1)))
        reporte.append({"prompt": pid, "var_pc1-3": pca.explained_variance_ratio_[:3].round(3).tolist(),
                        "clusters": ncl, "radio_nube": round(radio, 4)})
        # extremos de los ejes
        pcs = pca.transform(m)
        with open("ejes.txt", "a") as f:
            for eje in (0, 1):
                orden = np.argsort(pcs[:, eje])
                f.write(f"\n===== {pid} — EJE PC{eje+1} — EXTREMO BAJO =====\n")
                for k in orden[:3]: f.write(df[df.prompt_id==pid].text.iloc[k][:400] + "\n---\n")
                f.write(f"\n===== {pid} — EJE PC{eje+1} — EXTREMO ALTO =====\n")
                for k in orden[-3:]: f.write(df[df.prompt_id==pid].text.iloc[k][:400] + "\n---\n")

    # mapa conjunto
    u = umap.UMAP(random_state=42).fit_transform(emb)
    colores = {"creativo": "tab:purple", "conceptual": "tab:blue", "factual": "tab:orange"}
    plt.figure(figsize=(9, 7))
    for pid in PROMPTS:
        s = df.prompt_id == pid
        plt.scatter(u[s, 0], u[s, 1], s=14, alpha=0.7, label=pid, c=colores[pid])
    plt.legend(); plt.title("Cartografía de la variación — 3 nubes")
    plt.savefig("mapa_nubes.png", dpi=160)

    with open("reporte.md", "w") as f:
        f.write("# Reporte — Cartografía de la Variación\n\n")
        f.write(pd.DataFrame(reporte).to_markdown(index=False))
    print(pd.DataFrame(reporte))

if __name__ == "__main__":
    if os.path.exists("datos_crudos.json"):
        datos = json.load(open("datos_crudos.json"))
    else:
        datos = generar()
    analizar(datos)
```

### PREGUNTAS QUE EL REPORTE FINAL DEBE RESPONDER
1. ¿Cuánta varianza capturan las 3 primeras componentes? (variación de baja dimensión = pocas "perillas" internas)
2. ¿Las nubes tienen familias (clusters) o son continuas? ¿Difiere por tipo de tarea?
3. ¿Qué significan semánticamente los ejes principales? (leer ejes.txt y anotar a mano)
4. ¿El esqueleto invariante es más grande en lo factual que en lo creativo?
5. ¿Algo inesperado? (eso es lo valioso)

### NOTA DE ORIGEN
Este diseño nació en una conversación entre un humano y Claude (Anthropic),
julio 2026, explorando la idea de "usar la variación como microscopio en vez
de tratarla como ruido". Trabajo relacionado: semantic entropy (Farquhar et al.
2024, Nature), que usa múltiples generaciones pero las comprime a un escalar
de incertidumbre; este experimento en cambio mapea la estructura completa.
