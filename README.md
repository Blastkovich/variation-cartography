# Cartography of Variation

**Mapping the structure of LLM output variation instead of averaging it away.**

When a large language model is sampled repeatedly on the same prompt, the resulting variation is typically treated as noise to be averaged away, or compressed into a single uncertainty scalar (e.g., semantic entropy, Farquhar et al. 2024). This project takes the opposite approach: it treats variation as signal. By generating 100 independent completions per prompt across three task types (creative, conceptual, factual), embedding them, and mapping the full structure of their differences — invariant skeletons, principal axes of variation, cluster families versus continua — we ask what the *shape* of a model's output cloud reveals about how it organizes its internal space. The working hypothesis: the geometry of variation is a partial X-ray of representational structure, readable without access to weights.

**Initial results:** the shape of variation depends on task type — factual prompts produce echoes (radius 0.135, one dominant answer plus a "long-form" branch), creative prompts produce a clusterless continuum, and conceptual prompts produce discrete schools organized around canonical anchors (Nagel vs. Chalmers). Temperature (1.0→0.7) barely deformed the clouds (~5%), suggesting variation structure is intrinsic rather than sampling noise.

![Three clouds](mapa_nubes.png)

## Reproduce
```
pip install -r requirements.txt
export ANTHROPIC_API_KEY="your-key"
python cartografia.py
```

Outputs: `reporte.md`, `esqueletos.txt` (invariant n-grams), `ejes.txt` (PCA axis extremes), and all cluster maps.

## Cite

DOI: [10.5281/zenodo.21421788](https://doi.org/10.5281/zenodo.21421788)

Author: Alejandro Peñuela, July 2026.
Conceptual design developed in conversation with Claude (Anthropic), July 2026.
