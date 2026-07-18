# Reporte — Cartografía de la Variación

| grupo           |   n |   var_PC1 |   var_PC1-3 |   var_PC1-10 |   clusters |   ruido | tam_clusters   |   radio_nube |
|:----------------|----:|----------:|------------:|-------------:|-----------:|--------:|:---------------|-------------:|
| creativo        | 100 |     0.164 |       0.398 |        0.715 |          0 |     100 | []             |       0.4058 |
| conceptual      | 100 |     0.225 |       0.471 |        0.754 |          2 |      75 | [17, 8]        |       0.5714 |
| factual         | 100 |     0.302 |       0.563 |        0.858 |          2 |       6 | [83, 11]       |       0.1348 |
| conceptual_T0.7 | 100 |     0.232 |       0.458 |        0.748 |          3 |      45 | [41, 7, 7]     |       0.5399 |

## Preguntas del diseño

1. **¿Baja dimensión?** ver `var_PC1-3` vs `var_PC1-10` arriba.
2. **¿Familias o continuo?** ver `clusters` y `tam_clusters`; clusters=0 ⇒ continuo.
3. **¿Qué significan los ejes?** leer `ejes.txt` y anotar la interpretación en cada bloque.
4. **Tamaño del esqueleto invariante:** {'creativo': 17, 'conceptual': 13, 'factual': 64} (hipótesis: factual > conceptual > creativo).
5. **¿Algo inesperado?** — anotar a mano tras revisar los mapas.
