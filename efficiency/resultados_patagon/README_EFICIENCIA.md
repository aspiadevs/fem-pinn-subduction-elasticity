# Comparación de eficiencia: FEM-FEniCSx vs FEM-scikit-fem vs PINN

Comparación del **costo computacional** (tiempo y **energía** como métricas
prioritarias; RAM y utilización como secundarias) de resolver el **mismo**
problema de subducción 2D (elasticidad lineal, deformación plana, P2) por tres
vías, en el supercomputador **Patagón** (UACh).

- **FEM-FEniCSx** (dolfinx) — CPU
- **FEM-scikit-fem** — CPU
- **PINN** (PyTorch) — **GPU** (L40, A100, RTX PRO 6000 Blackwell) **y CPU**

Todas usan los parámetros fijos de `CONTEXTO_PATAGON.md` §3 y semilla `1234`.

---

## 1. Archivos

| Archivo | Rol |
|---|---|
| `modelo.py` | FEM (scikit-fem) y PINN (PyTorch) en funciones limpias, sin efectos al importar. |
| `fenics_subduccion.py` | FEM P2 con FEniCSx/dolfinx, instrumentado (imagen dolfinx). |
| `medicion.py` | `Monitor` (context manager): tiempo, energía GPU (NVML), RAM, utilización (y RAPL crudo, no reportado). Esquema del CSV. |
| `benchmark.py` | Corre FEM-skfem o PINN (CPU/GPU) instrumentado y agrega filas al CSV. |
| `graficar.py` | Consolida el CSV, calcula media±std y genera las figuras. |
| `run_fem_skfem.sbatch`, `run_fem_fenicsx.sbatch`, `run_pinn_cpu.sbatch`, `run_pinn_gpu.sbatch` | Jobs Slurm (solo Patagón). |
| `run_all_sequential.sh` | Driver que corre las 6 mediciones **secuencialmente** (solo Patagón). |
| `malla.msh` | Malla precomputada (lc=4 km). Se lee con `meshio`, evita depender de gmsh. |
| `requirements_benchmark.txt` | Dependencias para correr en un PC normal (pip/venv). |
| `resultados_eficiencia.csv` | Una fila por método/dispositivo/repetición (energía solo GPU). |
| `resumen_eficiencia.csv` | Media±std por método/dispositivo. |
| `RESUMEN_RESULTADOS.md` | Resumen ejecutivo de resultados, para compartir. |
| `fig_tiempo.png`, `fig_energia.png`, `fig_speedup_pinn.png` | Figuras. |
| `raw_data/res_*.csv` | Datos crudos por corrida, incluyendo el RAPL **no reportado**. |

---

## 2. Entorno de Patagón (verificado)

- Slurm + pyxis/enroot, **sin conda**. Contenedores con mount explícito del home.
- **Nodos y particiones** (jul 2026):
  - `cpu`, `L40` (default), `A4000`, `RTXPRO` → **mismo nodo físico `nodeGPU02`** (AMD EPYC, GPUs L40 / A4000 / RTX PRO 6000 Blackwell).
  - `AI` → `nodeGPU01` (AMD EPYC, 8× A100-40GB).
- **Imágenes**: `dolfinx/dolfinx:stable` (FEM-FEniCSx); `pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime` (scikit-fem + PINN en CPU/L40/A100, con `pip install scikit-fem gmsh meshio nvidia-ml-py psutil matplotlib pandas`).
  - **RTXPRO (RTX PRO 6000 Blackwell, sm_120)** requiere una imagen con CUDA ≥12.8:
    se usó `pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime`. PyTorch 2.4/cu12.1 falla
    con `no kernel image is available for execution on the device` en Blackwell.
- **1 sola GPU** por corrida (`--gpus=1`).
- Comando base:
  ```
  srun -p <part> [--gpus=1] --mpi=none \
       --container-image=<img> --container-name=<alias> \
       --container-mounts=/home/jmaureira:/home/jmaureira \
       --container-workdir=${PWD} bash -c "..."
  ```

### Cómo reproducir
```bash
# todo secuencial (recomendado para energía limpia), 10 repeticiones:
bash run_all_sequential.sh 10
# o por separado:
sbatch run_fem_skfem.sbatch 10
sbatch run_fem_fenicsx.sbatch 10
sbatch run_pinn_cpu.sbatch 10
sbatch -p L40    run_pinn_gpu.sbatch L40    10
sbatch -p RTXPRO run_pinn_gpu.sbatch RTXPRO 10
sbatch -p AI     run_pinn_gpu.sbatch A100   10
# consolidar y graficar (en el contenedor pytorch):
python graficar.py resultados_eficiencia.csv
```

---

## 3. Metodología de medición

- **Tiempo**: `time.perf_counter()` de extremo a extremo del **ensamblaje + solve**
  (FEM) o del **entrenamiento completo** (PINN). En GPU se hace
  `torch.cuda.synchronize()` antes del tiempo final. El mallado (I/O de Gmsh) se
  excluye por igual en ambos FEM.
- **Energía GPU**: **NVML** (`nvmlDeviceGetPowerUsage`, mW) muestreado cada 50 ms
  en un hilo e **integrado en el tiempo** (regla del trapecio) → Joules. Aislada
  por GPU y fiable.
- **Energía CPU**: se **mide** vía RAPL (`/sys/class/powercap/intel-rapl:*/energy_uj`,
  delta del contador con manejo de wrap-around) y se guarda en `raw_data/`, pero
  **NO se reporta en los resultados** por no ser atribuible al proceso (ver §6).
  `medicion.py` la sigue capturando para quien quiera inspeccionarla.
- **RAM**: pico de RSS del árbol de procesos (`psutil`) y `ru_maxrss`.
- **GPU mem**: `torch.cuda.max_memory_allocated`.
- **Utilización**: CPU% (`psutil`) y GPU% (`nvmlDeviceGetUtilizationRates`), media y máx.
- **Repeticiones**: 10 por método/dispositivo; se reporta media ± desviación.

---

## 4. Validación física (obligatoria, superada)

| Método | DOFs | \|u\|max | Nota |
|---|---|---|---|
| FEM-scikit-fem | 9866 | **5.994 cm** | referencia |
| FEM-FEniCSx (P2) | 9866 | **6.000 cm** | mismo campo, DOFs idénticos ✓ |
| PINN vs FEM | — | — | error rel. L2 `u_x ≈ 1.7 %`, `u_y ≈ 13 %` (pesos fault=80/base=20) ✓ |

Los tres métodos resuelven el mismo problema con el mismo resultado físico → la
comparación de eficiencia es justa.

---

## 5. Resultados

Media de **10 repeticiones** por método/dispositivo (fecha: 2026-07-23; nodeGPU02
para CPU/L40/RTXPRO, nodeGPU01 para A100). `±` = desviación estándar.

| Método | Disp. | Tiempo [s] | ms/época | Energía [J] | Pot. GPU [W] | RAM [MB] | GPU mem [MB] | GPU util | err u_x | err u_y |
|---|---|---|---|---|---|---|---|---|---|---|
| FEM-FEniCSx | CPU | **0.057 ± 0.001** | — | no medida\* | — | — | — | — | — | — |
| FEM-scikit-fem | CPU | **0.108 ± 0.005** | — | no medida\* | — | 130 | — | — | — | — |
| PINN | CPU | 296.4 ± 4.1 | 60.8 | no medida\* | — | 838 | — | — | 1.70 % | 13.08 % |
| PINN | **L40** | **48.9 ± 0.4** | **16.6** | **4675 ± 43** | 95.7 | 950 | 132 | 28 % | 2.28 % | 12.70 % |
| PINN | RTXPRO | 61.5 ± 1.3 | 16.5 | 7220 ± 138 | 117.7 | 1384 | 132 | 30 % | 2.02 % | 12.93 % |
| PINN | A100 | 111.1 ± 0.9 | 27.8 | 7438 ± 50 | 67.0 | 948 | 132 | 34 % | 1.82 % | 12.81 % |

\* **La energía se reporta solo en GPU** (NVML, aislada y estable a ±1 %). En CPU se
omite deliberadamente: RAPL mide el *package/socket completo* de un nodo compartido y
dio ±80 % de varianza con tiempos estables (ver §6). Crudos en `raw_data/`.

### Speedup y energía de la PINN: GPU vs CPU

| GPU | Speedup wall-clock | Speedup por-época† | Energía GPU (NVML) |
|---|---|---|---|
| **L40** | **6.1×** | **3.7×** | **4675 J** (la más baja) |
| RTXPRO | 4.8× | 3.7× | 7220 J |
| A100 | 2.7× | 2.2× | 7438 J |

† El early-stopping se detiene en distinto número de épocas por dispositivo
(CPU 4873, A100 3990, RTXPRO 3725, L40 2948) por no-determinismo de punto flotante
entre CPU/GPU y entre arquitecturas. El **speedup wall-clock** (métrica pedida)
mezcla velocidad por época con nº de épocas; el **speedup por-época** aísla la
velocidad de cómputo pura. Ambos se reportan por honestidad.

**No se reporta un cociente de energía GPU-vs-CPU**: exigiría comparar NVML (aislado)
contra RAPL (socket compartido), instrumentos no equiparables. El speedup se expresa
en tiempo; la energía sirve para comparar **entre GPUs**, donde el instrumento es el mismo.

### Hallazgos principales
1. **FEM ≫ PINN en eficiencia** para el problema directo: el FEM resuelve en
   ~0.06–0.11 s; la PINN necesita **50–300 s**, es decir **≈3 órdenes de magnitud
   más tiempo** (hasta ~5 170× vs FEniCSx). Coincide con la hipótesis del trabajo.
   La brecha se argumenta en **tiempo**, la métrica fiable en ambos dispositivos.
2. **FEniCSx es ~2× más rápido que scikit-fem** (0.057 vs 0.108 s) resolviendo el
   mismo sistema (9866 DOFs, mismo campo). Ambos son baratísimos.
3. **L40 es la GPU más eficiente** para esta PINN: la más rápida (48.9 s) y la de
   **menor energía** (4675 J). Por época, L40 y RTXPRO empatan (~16.5 ms/época) y
   la A100 es más lenta (27.8 ms/época): la red es pequeña (5×64) y el costo está
   dominado por lanzamientos de kernels + autograd (latencia/reloj), no por FLOPS,
   así que la A100 (más grande pero orientada a throughput) no destaca.
4. **La PINN subutiliza la GPU** (~28–34 %) por la misma razón (problema
   latency-bound, no compute-bound).

### Figuras
- `fig_tiempo.png` — tiempo por método, los 6 casos (escala log).
- `fig_energia.png` — energía **solo de las 3 GPUs** (NVML).
- `fig_potencia.png` — **potencia media (J/s)** por GPU: A100 67.0 W, L40 95.7 W,
  RTXPRO 117.5 W. Incluye validación cruzada energía÷tiempo vs media NVML (±0.2 W).
- `fig_speedup_pinn.png` — speedup PINN GPU vs CPU.

---

## 6. Qué NO se pudo medir con fidelidad (limitaciones)

**La energía se reporta ÚNICAMENTE para las corridas en GPU.** Los dos FEM y la
PINN-CPU aparecen con energía "no medida" a propósito. Justificación:

1. **Energía de CPU aislada por proceso — NO es posible.** RAPL mide el consumo
   del **package/socket completo**, no de un proceso. Además los nodos son
   **compartidos** (otros usuarios en paralelo, `State=MIXED`), por lo que cualquier
   valor RAPL **incluye la carga de terceros** y no atribuye consumo al método.
   Mitigación aplicada de todas formas: las corridas propias se ejecutaron
   **secuencialmente** (`run_all_sequential.sh`) para no auto-contaminarse, pero la
   contaminación de otros tenants es inevitable.
2. **Evidencia empírica que motivó descartarla**: la energía CPU de la PINN-CPU tuvo
   σ = 34387 J sobre media 42713 J (**±80 %**) pese a que el **tiempo** fue estable
   (296.4 ± 4.1 s, ±1.4 %). Reps individuales oscilaron entre ~9200 J y ~76000 J
   según la carga ajena del nodo en ese instante. En contraste la energía GPU (NVML)
   fue muy estable (L40: 4675 ± 43 J, **±1 %**). → **Solo la energía GPU es una
   métrica defendible.**
3. **En los FEM sería aún peor**: el solve dura ~0.06 s y en ese lapso el package
   consume su potencia base (~250–280 W del socket compartido), así que el valor RAPL
   reflejaría el ocio del socket y no el trabajo del solve. El FEM es tan barato que
   su energía es prácticamente inmedible de forma aislada en un nodo compartido —
   hallazgo en sí mismo. El **tiempo** de los FEM sí es fiable y es con lo que se
   argumenta la brecha FEM-vs-PINN.
4. **Consecuencia asumida**: no se publica un cociente de energía FEM-vs-PINN ni
   GPU-vs-CPU, porque mezclaría RAPL con NVML. La energía se usa solo para comparar
   **entre GPUs** (mismo instrumento). Los valores RAPL crudos quedan en `raw_data/`
   por trazabilidad.
5. **Nota técnica de RAPL**: los nodos son AMD pero exponen la interfaz `intel-rapl`
   (contador vivo, world-readable dentro del contenedor) con potencias de package
   coherentes (~115–280 W). Es legible; el problema es de *atribución*, no de acceso.
6. **Utilización de GPU baja en la PINN**: la red es pequeña (5×64) y el costo está
   dominado por la construcción del grafo de autograd (derivadas de alto orden para
   el residuo PDE), por lo que la GPU queda subutilizada (~28–34 %). Es una
   característica real del problema directo con PINN, no un artefacto de medición.
7. **Blackwell (RTXPRO) necesitó otra versión de PyTorch** (2.7.1/cu12.8 en vez de
   2.4/cu12.1). La comparación entre GPUs no es 100 % iso-software por esto, pero el
   modelo, semilla y config son idénticos; el impacto en tiempo/energía es marginal
   frente a las diferencias de hardware observadas.

---

## 7. Interpretación (hipótesis del trabajo)

El FEM (ambas librerías) resuelve el problema directo en **fracciones de segundo**
(0.057 s FEniCSx / 0.108 s scikit-fem); la PINN cuesta **minutos** de entrenamiento
(48.9 s en la mejor GPU, 296 s en CPU): **≈3 órdenes de magnitud** de diferencia.
El valor de la PINN no está en la eficiencia del problema directo, sino en su
flexibilidad (sin malla, problemas inversos, asimilación de datos). Este trabajo
cuantifica esa brecha y, además, el **speedup de entrenar la PINN en GPU vs CPU**
(6.1× en L40) y el **costo energético comparado entre las tres GPUs** — donde la
L40 resulta la más eficiente (menor tiempo *y* menor energía), porque la red es
pequeña y el problema es latency-bound, no compute-bound.
