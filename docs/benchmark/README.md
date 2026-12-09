# NeDO vs Blender's cloth: speed and quality

Five scenes, simple to complex, 60 frames (2 s) each. Made with `tools/bench_vs_blender.py` on one laptop:
Intel i9-11980HK (8 cores, 16 threads) for Blender's cloth, RTX 3080 Laptop GPU for NeDO. Blender 5.3.

![Last frame of each scene: Blender, Blender HQ, NeDO NVIDIA CUDA, NeDO WebGPU](all.png)

Rows from the top: drape_small, drape_large, table, two_layers, pile.

## Speed (seconds for the whole bake)

| Scene | Cloth vertices | Blender | Blender HQ | NeDO CUDA | NeDO WebGPU |
|---|---|---|---|---|---|
| drape_small: 1 cloth on a sphere | 1,681 | 3.2 | 10.9 | **2.3** | 5.6 |
| drape_large: the same, 10x finer | 16,641 | 38.5 | 137.9 | **7.5** | 21.8 |
| table: cloth over a round table | 4,225 | 5.2 | 17.7 | **2.6** | 6.2 |
| two_layers: 2 cloths on a sphere | 8,450 | 10.0 | 34.8 | **4.3** | 11.3 |
| pile: cloth on 4 objects | 9,409 | 11.9 | 35.4 | **3.5** | 10.1 |

NeDO times include starting the solver process (about 1.5 s), so small scenes understate its speed.

## Quality (worst value over every 5th frame)

| Scene | Method | Self crossings | Stretch p99 / max | Vertices > 1 mm in a collider |
|---|---|---|---|---|
| drape_small | Blender / HQ | 17 / 2 | 1.12 / 1.38 · 1.01 / 1.04 | 0 / 0 |
| | NeDO CUDA / WebGPU | 11 / 6 | 1.12 / 1.18 · 1.12 / 1.17 | 0 / 0 |
| drape_large | Blender / HQ | 155 / 0 | 1.21 / 1.90 · 1.07 / 1.20 | 0 / 0 |
| | NeDO CUDA / WebGPU | 4 / 4 | 1.11 / 1.25 · 1.11 / 1.17 | 0 / 0 |
| table | Blender / HQ | 59 / 0 | 1.25 / 1.62 · 1.04 / 1.10 | 0 / 0 |
| | NeDO CUDA / WebGPU | 6 / 3 | 1.09 / 1.17 · 1.10 / 1.16 | 0 / 0 |
| two_layers | Blender / HQ | **16,388 / 12,238** | 1.13 / 1.51 · 1.02 / 1.11 | 0 / 0 |
| | NeDO CUDA / WebGPU | 29 / 12 | 1.12 / 1.18 · 1.12 / 1.19 | 0 / 0 |
| pile | Blender / HQ | 368 / 2 | 1.33 / 4.09 · 1.03 / 2.43 | 94 / 10 |
| | NeDO CUDA / WebGPU | 9 / 8 | 1.19 / 1.93 · 1.19 / 1.93 | 11 / 8 |

- **Self crossings:** pairs of cloth triangles that cut through each other (touching layers can add a few).
- **Stretch:** edge length / rest length. 1.10 = 10% longer.
- **In a collider:** in the pile, all methods have a few vertices 33–45 mm "inside". These are at the cone tip
  and the torus, where the nearest-face test is not exact, so compare the counts, not the depth.

## Settings

- **Blender:** the default cloth (Cotton: quality 5, mass 0.3 kg per vertex), self collision on, collision
  distance 5 mm, self distance 3 mm. Blender's default self distance (15 mm) is larger than the edges of these
  cloths (8–25 mm) and crumples them, so it was lowered.
- **Blender HQ:** the same, plus quality 15, collision quality 5, tension / compression / shear stiffness 80.
- **NeDO:** the add-on defaults (Default material: stretch 10, bend 0.001; 10 substeps, 15 iterations).
- The materials are not the same physical cloth: Blender HQ is stiffer (less stretch) than NeDO's Default.

## What it shows

- **Speed:** NeDO on CUDA is 1.4–5x faster than Blender's default cloth and 4–18x faster than Blender HQ.
  The gap grows with the vertex count. NeDO on WebGPU is about as fast as Blender's default and 2–6x faster
  than Blender HQ.
- **Contacts:** with two layers, Blender's cloth (both settings) lets the layers go through each other
  (12,000–16,000 crossing pairs); NeDO keeps them apart. Blender's default also has many self crossings on
  the fine and complex cloths, and HQ fixes that at 3–4x the time.
- **Look:** Blender's cloth has a fine "pebbly" ripple on every surface (self-collision noise at these
  distances); NeDO's surfaces are smooth.
- **Stretch:** Blender HQ stretches least because its springs were set stiffer; NeDO's Default material
  stretches about 10% (p99), the same as Blender's default.
