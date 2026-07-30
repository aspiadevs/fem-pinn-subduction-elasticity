# FEM and PINN Solutions of a Static Elasticity Problem Inspired by Interseismic Coupling in a Subduction Zone

Código y resultados del estudio que compara el **Método de los Elementos Finitos
(FEM)** y una **Physics-Informed Neural Network (PINN)** en la resolución de un
problema bidimensional de elasticidad lineal estática inspirado en el acoplamiento
intersísmico de una zona de subducción.

El problema se diseñó como un caso de validación controlado: ambos métodos resuelven
exactamente el mismo problema de valores de borde, lo que permite (i) **verificar** que
la PINN reproduce la solución de referencia del FEM, y (ii) **comparar** el costo
computacional y energético de cada enfoque.

**Autores:** José Maureira · Diego Miranda · Marisella Ortega-Arroyo
**Afiliación:** Universidad Austral de Chile

---

## El problema en breve

- Elasticidad lineal estática, deformación plana; material homogéneo e isótropo
  ($E = 70$ GPa, $\nu = 0.25$).
- Dominio de $300 \times 100$ km con una interfaz de subducción inclinada $20^\circ$.
- Sobre la interfaz se prescribe un desplazamiento tangencial de perfil gaussiano
  ($u_{\max} = 6$ cm).
- **FEM:** malla Gmsh de elementos triangulares P2 (~1279 vértices, 2376 triángulos,
  9866 grados de libertad), resuelta con `scikit-fem` y con `FEniCSx`.
- **PINN:** MLP de 5 capas ocultas × 64 neuronas (tanh), ~16962 parámetros, entrenada
  con PyTorch. Semilla fija `1234`.

---

## Estructura del repositorio

```
.
├── notebooks/
│   └── modelo_subduccion_FEM_PINN.ipynb   # FEM de referencia + PINN + comparación de precisión
├── src/                                   # scripts de entrenamiento y selección de pesos
│   ├── experimento_pesos_grid.py          #   1) exploración 4×5 de los pesos del loss
│   ├── experimento_pesos_finalistas.py    #   2) re-entrenamiento de las finalistas (5000 épocas)
│   ├── experimento_pesos_pinn.py          #   entrenamiento de la PINN
│   └── fenicsx_patagon.py                 #   implementación FEM con FEniCSx (dolfinx)
├── efficiency/                            # benchmark de eficiencia computacional y energética
│   ├── modelo.py, medicion.py, benchmark.py, graficar.py
│   ├── fenics_subduccion.py               #   FEM FEniCSx P2 instrumentado
│   ├── malla.msh, pinn_trained.pt         #   malla y modelo entrenado (para inferencia)
│   ├── patagon_slurm/                     #   scripts SLURM (supercomputador Patagón)
│   ├── resultados_patagon/               #   resultados de referencia (CSV + figuras)
│   └── README.md                          #   documentación detallada del benchmark
├── data/
│   ├── malla.msh                          # malla del problema (lc = 4 km)
│   └── modelo_pinn_real_subduccion.pt     # pesos de la PINN entrenada
├── figures/                               # figuras de la solución y de la comparación de precisión
├── requirements.txt
└── LICENSE
```

---

## Instalación

Requiere **Python 3.9+**.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Para usar GPU, instalar la build de PyTorch con CUDA correspondiente a la tarjeta
(ver [pytorch.org](https://pytorch.org)).

> **FEniCSx:** las implementaciones con FEniCSx (`src/fenicsx_patagon.py` y
> `efficiency/fenics_subduccion.py`) dependen de **dolfinx**, que no se instala con
> `pip`. Usar conda o el contenedor oficial:
> `docker run -ti dolfinx/dolfinx:stable`. El resto del proyecto (scikit-fem + PINN)
> funciona solo con `pip`.

---

## Entorno computacional y recursos

Qué hace falta según el componente:

| Componente | Recurso mínimo | Notas |
|---|---|---|
| Notebook FEM + PINN (precisión) | PC/laptop, CPU (GPU opcional) | Con `requirements.txt`. La GPU solo acelera el entrenamiento. |
| Scripts de selección de pesos (`src/`) | PC/laptop, CPU | Cada entrenamiento tarda ~minutos en CPU. |
| FEM con FEniCSx | dolfinx (conda/Docker) | No se instala con `pip`. |
| Benchmark de eficiencia (`efficiency/`) | CPU y/o GPU NVIDIA | La energía de GPU requiere NVML (`nvidia-ml-py`). |

Los **resultados de eficiencia y energía** reportados en el artículo se obtuvieron en
el **supercomputador Patagón** de la Universidad Austral de Chile, que utiliza **SLURM**
con contenedores **pyxis/enroot**. Las mediciones se realizaron sobre:

- **CPU:** AMD EPYC.
- **GPUs (una por corrida):** NVIDIA **L40**, **A100** (40 GB) y **RTX PRO 6000
  Blackwell**.
- **Energía de GPU:** integración de la potencia instantánea muestreada vía **NVML**.

Los scripts de envío usados en Patagón están en
[`efficiency/patagon_slurm/`](efficiency/patagon_slurm/) y la documentación completa del
entorno y de las mediciones en [`efficiency/README.md`](efficiency/README.md). **No es
necesario Patagón para reproducir el estudio:** el benchmark corre igualmente en
cualquier PC (con o sin GPU), midiendo los recursos disponibles localmente.

---

## Cómo reproducir

### 1. Solución FEM + PINN y comparación de precisión
El flujo completo (malla, FEM de referencia, entrenamiento de la PINN, campos de
desplazamientos/deformaciones/esfuerzos/energía y métricas de error) está en el
notebook principal:

```bash
jupyter notebook notebooks/modelo_subduccion_FEM_PINN.ipynb
```

### 2. Selección de los pesos de la función de pérdida
Los scripts de `src/` reproducen la búsqueda de pesos descrita en el artículo:

```bash
python src/experimento_pesos_grid.py        # exploración inicial (tabla de grid)
python src/experimento_pesos_finalistas.py  # refinamiento de las 5 finalistas
```

La configuración ganadora es $\lambda_{\text{fault}} = 80$, $\lambda_{\text{bottom}} = 20$
($\lambda_{\text{PDE}} = \lambda_{\text{surf}} = 1$, $\lambda_{\text{right}} = 5$).

### 3. Eficiencia computacional y energética
El benchmark de extremo a extremo (tiempo, energía de GPU, inferencia vs. solve) está
en `efficiency/`, con su propio README. Ejemplo mínimo en un PC:

```bash
cd efficiency
python benchmark.py --method fem-skfem --device cpu  --reps 10 --csv res_fem_skfem.csv
python benchmark.py --method pinn      --device cpu  --reps 10 --csv res_pinn_CPU.csv
python benchmark.py --method pinn --device cuda --gpu-label MiGPU --reps 10 --csv res_pinn_MiGPU.csv
python graficar.py
```

Ver [`efficiency/README.md`](efficiency/README.md) para el detalle y
[`efficiency/resultados_patagon/RESUMEN_RESULTADOS.md`](efficiency/resultados_patagon/RESUMEN_RESULTADOS.md)
para los resultados medidos en el supercomputador Patagón.

---

## Resultados principales

**Precisión (PINN vs. FEM, error relativo $L_2$):**

| Campo | Error rel. $L_2$ | $R^2$ |
|---|---|---|
| $u_x$ (horizontal, prescrito) | 1.7 % | 0.9993 |
| $u_y$ (vertical, emergente)   | 12.9 % | 0.9788 |

**Eficiencia (Patagón, media de 10 repeticiones):**

| Tarea | FEM | PINN |
|---|---|---|
| Resolver el problema directo | 57–108 ms (solve) | 296 s (entrenamiento CPU) / 49–111 s (GPU) |
| Producir el campo tras entrenar | 57–108 ms (solve) | **100–366 µs (inferencia)** |

- El FEM es varios órdenes de magnitud más eficiente para el **problema directo**.
- Una vez **entrenada**, la inferencia de la PINN es 2–3 órdenes de magnitud más
  rápida que el solve del FEM.
- Entre GPUs, la NVIDIA L40 resultó la más eficiente en tiempo y energía (speedup de
  hasta 6.1× respecto de CPU).

---

## Cita

Si utiliza este código, por favor cite el artículo asociado:

> Ortega-Arroyo, M., Miranda, D., & Maureira, J. *Finite Element and Physics-Informed
> Neural Network Solutions of a Static Elasticity Problem Inspired by Interseismic
> Coupling in a Subduction Zone.* Universidad Austral de Chile.

---

## Licencia

Distribuido bajo licencia MIT. Ver [`LICENSE`](LICENSE).
