#!/usr/bin/env python3
"""
Cartografía de la Variación
Mapear la ESTRUCTURA de las diferencias entre generaciones de un LLM,
en vez de comprimirlas a un escalar.

Fases: 1) Generación  2) Embedding  3) Cartografía  4) Salidas
Uso:
    export ANTHROPIC_API_KEY=sk-...
    python cartografia.py            # genera (si falta datos_crudos.json) y analiza
    python cartografia.py --solo-analizar
    python cartografia.py --sin-extra   # omite el barrido de temperatura de P2
"""
import os, sys, json, time, argparse
from collections import Counter

import numpy as np
import pandas as pd

MODEL = "claude-sonnet-4-6"
N = 100
MAX_TOKENS = 400
PROMPTS = {
    "creativo":   "Describe en un párrafo qué se siente estar dentro de una tormenta.",
    "conceptual": "Explica en un párrafo qué es la conciencia.",
    "factual":    "Explica en un párrafo por qué el cielo es azul.",
}
# EXTRA: P2 (conceptual) a temperaturas alternativas.
# La API de Anthropic acota temperature a 0..1, así que 1.3 es inválido;
# usamos baja vs alta dentro del rango válido (baseline es T=1.0).
TEMP_EXTRA = [0.3, 0.7]
DATOS = "datos_crudos.json"
OUT = "salidas"


# ---------------- Fase 1 — Generación ----------------
def generar(con_extra=True):
    from anthropic import Anthropic
    client = Anthropic()
    datos = []

    def lote(pid, prompt, temp, n=N):
        for i in range(n):
            for intento in range(5):
                try:
                    r = client.messages.create(
                        model=MODEL, max_tokens=MAX_TOKENS, temperature=temp,
                        messages=[{"role": "user", "content": prompt}])
                    datos.append({"prompt_id": pid, "sample_id": i,
                                  "temperature": temp,
                                  "text": r.content[0].text, "ts": time.time()})
                    break
                except Exception as e:
                    espera = 2 ** intento
                    print(f"  error ({e}); reintento en {espera}s", file=sys.stderr)
                    time.sleep(espera)
            if i % 10 == 0:
                print(f"{pid} T={temp}: {i}/{n}")
            # checkpoint incremental
            if i % 25 == 24:
                json.dump(datos, open(DATOS, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    for pid, prompt in PROMPTS.items():
        lote(pid, prompt, 1.0)
    if con_extra:
        for t in TEMP_EXTRA:
            lote(f"conceptual_T{t}", PROMPTS["conceptual"], t)

    json.dump(datos, open(DATOS, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"Guardado {len(datos)} generaciones en {DATOS}")
    return datos


# ---------------- Fase 3a — Esqueleto invariante ----------------
def esqueleto(textos, nmin=3, nmax=6, umbral=0.7):
    c = Counter()
    for t in textos:
        pal = t.lower().split()
        vistos = set()
        for n in range(nmin, nmax + 1):
            for j in range(len(pal) - n + 1):
                vistos.add(" ".join(pal[j:j + n]))
        c.update(vistos)
    grams = [g for g, k in c.items() if k / len(textos) >= umbral]
    # quitar n-gramas contenidos en otros más largos igualmente frecuentes
    grams.sort(key=len, reverse=True)
    finales = []
    for g in grams:
        if not any(g in mayor for mayor in finales):
            finales.append(g)
    return finales


# ---------------- Fases 2-4 ----------------
def analizar(datos):
    from sentence_transformers import SentenceTransformer
    from sklearn.decomposition import PCA
    import umap, hdbscan
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(OUT, exist_ok=True)
    df = pd.DataFrame(datos)
    grupos = list(df.prompt_id.unique())
    base = [g for g in grupos if g in PROMPTS]          # los 3 principales
    extra = [g for g in grupos if g not in PROMPTS]      # barrido de temperatura

    print("Embedding…")
    enc = SentenceTransformer("paraphrase-multilingual-mpnet-base-v2")
    emb = enc.encode(df.text.tolist(), show_progress_bar=True)
    emb = np.asarray(emb)

    # --- esqueletos ---
    with open(f"{OUT}/esqueletos.txt", "w", encoding="utf-8") as f:
        for pid in grupos:
            textos = df[df.prompt_id == pid].text.tolist()
            esq = esqueleto(textos)
            f.write(f"\n=== {pid} — {len(esq)} n-gramas invariantes (>70%) ===\n")
            f.write("\n".join(sorted(esq, key=len, reverse=True)[:40]) + "\n")

    # --- forma de la nube por grupo ---
    open(f"{OUT}/ejes.txt", "w", encoding="utf-8").close()
    reporte, interpretaciones = [], []
    for pid in grupos:
        sel = (df.prompt_id == pid).values
        m = emb[sel]
        textos = df[df.prompt_id == pid].text.reset_index(drop=True)

        pca = PCA(n_components=min(10, len(m) - 1)).fit(m)
        var = pca.explained_variance_ratio_
        cl = hdbscan.HDBSCAN(min_cluster_size=5).fit(m.astype(np.float64))
        labels = cl.labels_
        ncl = len(set(labels)) - (1 if -1 in labels else 0)
        ruido = int((labels == -1).sum())
        radio = float(np.mean(np.linalg.norm(m - m.mean(0), axis=1)))
        reporte.append({
            "grupo": pid, "n": len(m),
            "var_PC1": round(float(var[0]), 3),
            "var_PC1-3": round(float(var[:3].sum()), 3),
            "var_PC1-10": round(float(var[:10].sum()), 3),
            "clusters": ncl, "ruido": ruido,
            "tam_clusters": sorted(Counter(labels[labels >= 0]).values(), reverse=True),
            "radio_nube": round(radio, 4),
        })

        # extremos de PC1 y PC2 (5 por extremo, según el diseño)
        pcs = pca.transform(m)
        with open(f"{OUT}/ejes.txt", "a", encoding="utf-8") as f:
            for eje in (0, 1):
                orden = np.argsort(pcs[:, eje])
                f.write(f"\n{'='*70}\n{pid} — PC{eje+1} "
                        f"(varianza {var[eje]:.1%})\n"
                        f"INTERPRETACIÓN (anotar a mano): ______________________\n")
                f.write(f"\n----- EXTREMO BAJO -----\n")
                for k in orden[:5]:
                    f.write(textos.iloc[int(k)][:400] + "\n---\n")
                f.write(f"\n----- EXTREMO ALTO -----\n")
                for k in orden[-5:]:
                    f.write(textos.iloc[int(k)][:400] + "\n---\n")

        # mapa por grupo con clusters
        u2 = umap.UMAP(random_state=42).fit_transform(m)
        plt.figure(figsize=(7, 6))
        plt.scatter(u2[:, 0], u2[:, 1], c=labels, cmap="tab10", s=18, alpha=0.8)
        plt.title(f"{pid} — {ncl} clusters (gris = ruido)" if ncl else f"{pid} — sin clusters (continuo)")
        plt.savefig(f"{OUT}/mapa_{pid}.png", dpi=160, bbox_inches="tight")
        plt.close()

    # --- mapa conjunto de los 3 prompts base ---
    sel_base = df.prompt_id.isin(base).values
    u = umap.UMAP(random_state=42).fit_transform(emb[sel_base])
    colores = {"creativo": "tab:purple", "conceptual": "tab:blue", "factual": "tab:orange"}
    plt.figure(figsize=(9, 7))
    dfb = df[sel_base].reset_index(drop=True)
    for pid in base:
        s = (dfb.prompt_id == pid).values
        plt.scatter(u[s, 0], u[s, 1], s=14, alpha=0.7, label=pid, c=colores.get(pid))
    plt.legend(); plt.title("Cartografía de la variación — 3 nubes")
    plt.savefig(f"{OUT}/mapa_nubes.png", dpi=160, bbox_inches="tight")
    plt.close()

    # --- mapa del barrido de temperatura (extra) ---
    if extra:
        grupos_T = ["conceptual"] + extra
        sel_T = df.prompt_id.isin(grupos_T).values
        uT = umap.UMAP(random_state=42).fit_transform(emb[sel_T])
        dfT = df[sel_T].reset_index(drop=True)
        plt.figure(figsize=(9, 7))
        for pid in grupos_T:
            s = (dfT.prompt_id == pid).values
            t = dfT[s].temperature.iloc[0]
            plt.scatter(uT[s, 0], uT[s, 1], s=14, alpha=0.7, label=f"T={t}")
        plt.legend(); plt.title("Conceptual — deformación de la nube por temperatura")
        plt.savefig(f"{OUT}/mapa_temperatura.png", dpi=160, bbox_inches="tight")
        plt.close()

    # --- reporte ---
    rep = pd.DataFrame(reporte)
    with open(f"{OUT}/reporte.md", "w", encoding="utf-8") as f:
        f.write("# Reporte — Cartografía de la Variación\n\n")
        f.write(rep.to_markdown(index=False) + "\n\n")
        f.write("## Preguntas del diseño\n\n")
        f.write("1. **¿Baja dimensión?** ver `var_PC1-3` vs `var_PC1-10` arriba.\n")
        f.write("2. **¿Familias o continuo?** ver `clusters` y `tam_clusters`; "
                "clusters=0 ⇒ continuo.\n")
        f.write("3. **¿Qué significan los ejes?** leer `ejes.txt` y anotar la "
                "interpretación en cada bloque.\n")
        esq_sizes = {}
        for pid in base:
            esq_sizes[pid] = len(esqueleto(df[df.prompt_id == pid].text.tolist()))
        f.write(f"4. **Tamaño del esqueleto invariante:** {esq_sizes} "
                "(hipótesis: factual > conceptual > creativo).\n")
        f.write("5. **¿Algo inesperado?** — anotar a mano tras revisar los mapas.\n")
    print(rep)
    print(f"\nSalidas en ./{OUT}/ — revisar ejes.txt para anotar interpretaciones.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo-analizar", action="store_true")
    ap.add_argument("--sin-extra", action="store_true")
    args = ap.parse_args()

    if os.path.exists(DATOS):
        try:
            with open(DATOS, encoding="utf-8") as fp:
                datos = json.load(fp)
        except UnicodeDecodeError:
            # datos escritos por una versión antigua en cp1252 (Windows)
            with open(DATOS, encoding="cp1252") as fp:
                datos = json.load(fp)
            json.dump(datos, open(DATOS, "w", encoding="utf-8"),
                      ensure_ascii=False, indent=1)
            print("Reconvertido datos_crudos.json a UTF-8.")
        print(f"Cargado {DATOS} ({len(datos)} muestras)")
    elif args.solo_analizar:
        sys.exit(f"No existe {DATOS}; ejecutar sin --solo-analizar primero.")
    else:
        datos = generar(con_extra=not args.sin_extra)
    analizar(datos)
