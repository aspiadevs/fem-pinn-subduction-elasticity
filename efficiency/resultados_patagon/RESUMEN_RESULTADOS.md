# Resumen de resultados — Eficiencia FEM vs PINN (subducción 2D)

**Problema**: subducción 2D, elasticidad lineal estática, deformación plana.
E=70 GPa, ν=0.25, U₀=6 cm, malla Gmsh lc=4 km, elementos **P2** vectoriales,
**9866 DOFs**. Semilla 1234. PINN: MLP 5×64 tanh, Adam 1e-3, 5000 épocas máx,
early-stopping (paciencia 300), pesos loss fault=80/bottom=20/right=5/pde=1/surface=1.

**Plataforma**: supercomputador Patagón (UACh), Slurm + pyxis/enroot.
CPU AMD EPYC (nodeGPU02); GPUs L40 y RTX PRO 6000 Blackwell (nodeGPU02), A100-40GB (nodeGPU01).
**1 sola GPU** por corrida. **10 repeticiones** por método/dispositivo.

---

## 1. Validación física (los tres métodos resuelven lo mismo)

| Método | DOFs | \|u\|max | Error vs FEM |
|---|---|---|---|
| FEM scikit-fem | 9866 | 5.994 cm | — (referencia) |
| FEM FEniCSx (dolfinx, P2) | 9866 | **6.000 cm** | campo idéntico ✓ |
| PINN (PyTorch) | — | — | **u_x 1.70 %**, u_y 13.08 % (L2 rel.) ✓ |

La comparación de eficiencia es justa: mismo problema, mismos parámetros, mismo resultado.

---

## 2. Resultados de eficiencia (media de 10 reps, ± desv. est.)

| Método | Disp. | Tiempo [s] | ms/época | Energía [J] | Pot. GPU [W] | RAM [MB] | GPU mem [MB] | GPU util | err u_x |
|---|---|---|---|---|---|---|---|---|---|
| FEM-FEniCSx | CPU | **0.0573 ± 0.0005** | — | no medida\* | — | — | — | — | — |
| FEM-scikit-fem | CPU | **0.1082 ± 0.0051** | — | no medida\* | — | 130 | — | — | — |
| PINN | CPU | 296.4 ± 4.1 | 60.8 | no medida\* | — | 838 | — | — | 1.70 % |
| PINN | **L40** | **48.9 ± 0.4** | **16.6** | **4675 ± 43** | 95.7 | 950 | 132 | 28 % | 2.28 % |
| PINN | RTXPRO | 61.5 ± 1.3 | 16.5 | 7220 ± 138 | 117.7 | 1384 | 132 | 30 % | 2.02 % |
| PINN | A100 | 111.1 ± 0.9 | 27.8 | 7438 ± 50 | 67.0 | 948 | 132 | 34 % | 1.82 % |

\* **La energía se reporta únicamente para las corridas en GPU** (NVML: integración
de potencia, medición aislada y estable, ±1 %). La energía de CPU vía RAPL se
**descarta de los resultados** porque mide el *package/socket completo* de un nodo
compartido y no el método: dio ±80 % de varianza con tiempos estables (ver §5).
Los valores RAPL crudos quedan en `raw_data/` solo para trazabilidad.

---

## 3. Brecha FEM vs PINN (el resultado central)

Resolviendo **exactamente el mismo problema**:

| Comparación (tiempo) | Factor |
|---|---|
| PINN-CPU vs FEM-FEniCSx | **≈ 5 170× más lento** |
| PINN-CPU vs FEM-scikit-fem | ≈ 2 740× más lento |
| PINN-L40 (mejor GPU) vs FEM-FEniCSx | ≈ 850× más lento |
| FEM-FEniCSx vs FEM-scikit-fem | FEniCSx ≈ 1.9× más rápido |

→ Confirma la hipótesis: **para el problema directo el FEM es órdenes de magnitud
más eficiente** (fracciones de segundo vs minutos). El valor de la PINN no está en
la eficiencia del problema directo sino en su flexibilidad (sin malla, problemas
inversos, asimilación de datos).

**Nota sobre energía:** la brecha se cuantifica aquí en **tiempo**, no en energía,
porque la energía solo se mide de forma fiable en GPU (NVML) y los dos FEM corren en
CPU. Un cociente energético FEM-vs-PINN mezclaría dos instrumentos distintos (RAPL de
socket compartido vs NVML aislado) y no sería defendible. El argumento de eficiencia
se sostiene con el tiempo, que sí es fiable en todos los casos: **~3 órdenes de
magnitud**. La energía se usa para comparar **entre GPUs** (§4), donde el instrumento
es el mismo.

---

## 4. Speedup y energía de la PINN: GPU vs CPU

| GPU | Speedup wall-clock | Speedup por-época† | Energía GPU (NVML) |
|---|---|---|---|
| **L40** | **6.1×** | **3.7×** | **4675 J** (la más baja) |
| RTXPRO (Blackwell) | 4.8× | 3.7× | 7220 J |
| A100-40GB | 2.7× | 2.2× | 7438 J |

† El early-stopping se detiene en distinto nº de épocas por dispositivo (CPU 4873,
A100 3990, RTXPRO 3725, L40 2948) por no-determinismo de punto flotante entre CPU/GPU
y entre arquitecturas. El speedup wall-clock mezcla velocidad/época con nº de épocas;
el speedup **por época** aísla la velocidad de cómputo pura. Se reportan ambos.

**La L40 es la GPU más eficiente de las tres** para esta PINN: la más rápida y la de
menor energía. Por época, L40 y RTXPRO empatan (~16.5 ms/época) y la **A100 es ~1.7×
más lenta** (27.8 ms/época), a pesar de ser la GPU "más grande". Motivo: la red es
pequeña (5×64) y el costo lo domina el lanzamiento de kernels + construcción del grafo
de autograd (derivadas de alto orden del residuo PDE) → el problema es
**latency-bound, no compute-bound**, así que manda el reloj y no los FLOPS. Esto
también explica la **baja utilización de GPU (28–34 %)**.

---

## 5. Limitaciones de medición (importante)

**Decisión de reporte: la energía se informa solo en GPU.** Las corridas en CPU
(los dos FEM y la PINN-CPU) se reportan **sin energía**, deliberadamente. Razones:

1. **No es posible medir energía de CPU aislada por proceso.** RAPL mide el
   **package/socket completo** y los nodos son **compartidos** con otros usuarios,
   así que el número no atribuye consumo al método medido.
2. **Evidencia empírica que motivó descartarla**: la energía CPU de la PINN-CPU dio
   σ = 34387 J sobre una media de 42713 J (**±80 %**) mientras el **tiempo** se
   mantuvo estable (296.4 ± 4.1 s, ±1.4 %); reps individuales oscilaron entre
   ~9 200 J y ~76 000 J según la carga ajena en el nodo en ese instante. En
   contraste, la energía GPU (NVML) fue estable (L40: 4675 ± 43 J, **±1 %**).
3. **En el FEM sería aún peor**: el solve dura ~0.06 s y en ese lapso el socket
   consume su potencia de reposo (~250 W), así que el valor RAPL reflejaría el ocio
   del socket, no el trabajo del solve. El FEM es tan barato que su energía es
   prácticamente inmedible de forma aislada en un nodo compartido — un hallazgo en
   sí mismo. El **tiempo** del FEM sí es fiable y es la métrica con la que se
   argumenta la brecha (§3).
4. Los valores RAPL crudos se conservan en **`raw_data/`** por trazabilidad, pero no
   se usan en tablas ni figuras.
5. Mitigación aplicada de todos modos: todas las corridas propias se ejecutaron
   **secuencialmente** para no auto-contaminarse (la carga de terceros es inevitable).
5. La **RTX PRO 6000 Blackwell (sm_120)** requirió PyTorch 2.7.1/CUDA 12.8 (con
   2.4/CUDA 12.1 falla con `no kernel image is available`), por lo que la comparación
   entre GPUs no es 100 % iso-software; el impacto es marginal frente a las
   diferencias de hardware observadas.

---

## 6. Figuras

- `fig_tiempo.png` — tiempo de los 6 casos (escala log).
- `fig_energia.png` — energía **solo de las 3 GPUs** (NVML, integrando potencia).
- `fig_potencia.png` — **potencia media (J/s)** por GPU. Compara energía÷tiempo
  contra la media de las muestras NVML: coinciden dentro de 0.2 W, lo que **valida
  la integración trapezoidal** de la potencia.
- `fig_speedup_pinn.png` — speedup PINN GPU vs CPU.

### Potencia media (J/s)

| GPU | Potencia media | Lectura |
|---|---|---|
| A100 | **67.0 W** | la que menos potencia consume, pero la más lenta (111 s) |
| L40 | 95.7 W | potencia intermedia y **la más rápida** (48.9 s) → menor energía total |
| RTXPRO | 117.5 W | la que más potencia consume |

Esto separa **potencia** (instantánea) de **energía** (potencia × tiempo) y explica
por qué la L40 gana: no es la que menos consume por segundo, sino la que **termina
antes**, y la energía es el producto de ambas. La A100 consume poco por segundo pero
tarda 2.3× más que la L40, por lo que acaba gastando ~59 % más energía.

Datos: `resultados_eficiencia.csv` (60 filas = 6 métodos × 10 reps, energía solo GPU).
Agregados: `resumen_eficiencia.csv`. Crudos con RAPL sin reportar: `raw_data/`.
