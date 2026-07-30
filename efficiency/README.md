# Benchmark de eficiencia computacional — FEM vs PINN (subducción 2D)

Compara el **costo computacional** de resolver el mismo problema de contorno
(subducción 2D, elasticidad lineal, deformación plana, elementos P2) por tres vías:

| Método | Librería | Dispositivo |
|---|---|---|
| FEM | **scikit-fem** | CPU |
| FEM | **FEniCSx** (dolfinx) | CPU |
| PINN | **PyTorch** | CPU y GPU |

Se mide **tiempo** (todos) y **energía de GPU** (solo corridas en GPU, vía NVML).
RAM y utilización de CPU/GPU como métricas secundarias.

> **La energía de CPU no se mide.** RAPL solo reporta el consumo del *socket
> completo*, no de un proceso, así que no es atribuible al método. Además en un PC
> normal suele requerir root y no existe en Windows/macOS. El código lo detecta y
> sigue sin fallar. La comparación FEM-vs-PINN se argumenta con **tiempo**.

---

## 1. Instalación

Requiere **Python 3.9+**. En Linux/macOS/Windows:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements_benchmark.txt
```

Para GPU, instalar PyTorch con CUDA según tu tarjeta (ver https://pytorch.org):
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

Comprobar que la GPU se ve:
```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 2. Correr los experimentos

Cada comando hace **10 repeticiones** y escribe un CSV. Se puede bajar con `--reps`.

```bash
# 1) FEM con scikit-fem (CPU) — segundos
python benchmark.py --method fem-skfem --device cpu --gpu-label CPU \
       --reps 10 --csv res_fem_skfem.csv

# 2) PINN en CPU — LENTO: ~5 min por repetición (~50 min en total)
python benchmark.py --method pinn --device cpu --gpu-label CPU \
       --reps 10 --csv res_pinn_CPU.csv

# 3) PINN en GPU — poné la etiqueta de TU GPU
python benchmark.py --method pinn --device cuda --gpu-label RTX3060 \
       --reps 10 --csv res_pinn_RTX3060.csv

# 4) Consolidar y graficar (lee todos los res_*.csv del directorio)
python graficar.py
```

Salidas de `graficar.py`:
- `resultados_eficiencia.csv` — una fila por método/dispositivo/repetición
- `resumen_eficiencia.csv` — media ± desviación
- `fig_tiempo.png` — tiempo por método
- `fig_energia.png` — energía [J] por GPU
- `fig_potencia.png` — potencia media [J/s] por GPU
- `fig_speedup_pinn.png` — speedup PINN GPU vs CPU

### FEM con FEniCSx (opcional)
`fenics_subduccion.py` necesita **dolfinx**, que **no se instala con pip**. Si no lo
tienen, sáltenlo: los otros dos métodos funcionan igual. Con Docker:
```bash
docker run -ti -v "$PWD":/work -w /work dolfinx/dolfinx:stable \
    bash -c "pip install psutil && for r in 1 2 3 4 5 6 7 8 9 10; do \
             CSV_OUT=res_fem_fenicsx.csv REP=\$r python3 fenics_subduccion.py; done"
```

---

## 3. Para que los resultados sean comparables

- **No cambiar los parámetros del modelo ni la semilla** (`1234`). Están fijos en
  `modelo.py`: E=70 GPa, ν=0.25, U₀=6 cm, malla lc=4 km, P2, 9866 DOFs; PINN MLP
  5×64 tanh, Adam 1e-3, 5000 épocas máx, early-stopping paciencia 300, pesos
  fault=80/bottom=20/right=5/pde=1/surface=1.
- **Usar el `malla.msh` incluido.** Es la misma malla para todos; se lee con
  `meshio` (no requiere gmsh instalado). Si se borra, el código intenta
  regenerarla con gmsh, que puede fallar por falta de `libGLU`.
- **Anotar el hardware**: modelo de CPU, nº de cores usados y modelo de GPU. El
  tiempo depende fuertemente de eso.
- **Máquina lo más descargada posible** (cerrar todo lo demás) y con el portátil
  **enchufado** (en batería la CPU/GPU bajan de frecuencia y los tiempos se van).
- **Verificación automática**: cada corrida imprime `DOFs=9866` y `|u|max≈5.99 cm`,
  y aborta si el FEM se sale de rango. La PINN debe dar error rel. L2
  `u_x ≈ 1.7–2.3 %` y `u_y ≈ 12.7–13.1 %` contra el FEM. Si sale muy distinto, algo
  cambió.
- El nº de épocas hasta el early-stopping **varía entre CPU y GPU** (y entre GPUs)
  por no-determinismo de punto flotante — es esperado, no un error. Por eso conviene
  mirar también el tiempo **por época** que reporta `graficar.py`.

---

## 4. Archivos

| Archivo | Rol |
|---|---|
| `modelo.py` | FEM (scikit-fem) y PINN (PyTorch). Parámetros y semilla fijos. |
| `medicion.py` | `Monitor`: tiempo, energía GPU (NVML), RAM, utilización. |
| `benchmark.py` | Ejecuta un método N veces y escribe el CSV. |
| `graficar.py` | Consolida los CSV y genera las figuras. |
| `fenics_subduccion.py` | FEM con FEniCSx (opcional, requiere dolfinx). |
| `malla.msh` | Malla precomputada — **usar esta**. |
| `requirements_benchmark.txt` | Dependencias. |
| `resultados_patagon/` | Resultados de referencia medidos en Patagón + documentación completa. |
| `patagon_slurm/` | Scripts Slurm usados en Patagón (**no sirven en un PC**). |

Los resultados de referencia y el análisis completo están en
[`resultados_patagon/RESUMEN_RESULTADOS.md`](resultados_patagon/RESUMEN_RESULTADOS.md).
