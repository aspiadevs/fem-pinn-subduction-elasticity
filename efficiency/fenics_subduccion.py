"""
FEM P2 de la subducción con FEniCSx (dolfinx).

REPLICA del modelo de scikit-fem (mismos parámetros, geometría, elementos P2 y
condiciones de borde). Su propósito es la COMPARACIÓN DE EFICIENCIA entre tres
implementaciones del mismo problema de contorno:
    (a) FEM con FEniCSx  (este archivo)
    (b) FEM con scikit-fem   (ver experimento_pesos_finalistas.py / notebook)
    (c) PINN con PyTorch

Debe producir el MISMO campo de desplazamientos que el modelo de scikit-fem
(|u|max ~ 6 cm, u_x dominante, u_y ~ 1 cm). Verificar en Patagón nodo a nodo.

NOTA IMPORTANTE: la API de dolfinx cambia entre versiones. Este archivo está
basado en `fenicsx_patagon.py` (que YA corrió en Patagón, versión P1). Aquí solo
se cambia el grado polinomial (1 -> 2), lc_km (8 -> 4) y se quita von Mises.
Validar/ajustar contra scikit-fem al ejecutarlo en Patagón.

Requiere la imagen de contenedor de dolfinx (p. ej. dolfinx/dolfinx:stable).
"""
import time
import numpy as np

from mpi4py import MPI
from petsc4py import PETSc
import gmsh
import ufl
from dolfinx import fem
from dolfinx.fem.petsc import LinearProblem
from dolfinx.io import gmsh as gmshio

comm = MPI.COMM_WORLD
rank = comm.rank

# ------------------------------------------------------------------ parámetros
km = 1000.0
cm = 0.01
E = 70e9
nu = 0.25
mu = E / (2.0 * (1.0 + nu))
lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
U0 = 6.0 * cm

A = np.array([0.0, 0.0])
B = np.array([300.0 * km, 0.0])
C = np.array([300.0 * km, -100.0 * km])
D = np.array([220.0 * km, -80.0 * km])
fault_start, fault_end = A, D

lc_km = 4.0        # igual que el modelo scikit-fem
DEGREE = 2         # elementos P2

DOMAIN, SURFACE, RIGHT, BOTTOM, FAULT = 1, 2, 3, 4, 5

# ------------------------------------------------------------------ malla Gmsh
def create_gmsh_model():
    gmsh.initialize()
    gmsh.model.add("subduccion")
    lc = lc_km * km
    pA = gmsh.model.geo.addPoint(A[0], A[1], 0.0, lc)
    pB = gmsh.model.geo.addPoint(B[0], B[1], 0.0, lc)
    pC = gmsh.model.geo.addPoint(C[0], C[1], 0.0, lc)
    pD = gmsh.model.geo.addPoint(D[0], D[1], 0.0, lc)
    l_surface = gmsh.model.geo.addLine(pA, pB)
    l_right = gmsh.model.geo.addLine(pB, pC)
    l_bottom = gmsh.model.geo.addLine(pC, pD)
    l_fault = gmsh.model.geo.addLine(pD, pA)
    loop = gmsh.model.geo.addCurveLoop([l_surface, l_right, l_bottom, l_fault])
    surf = gmsh.model.geo.addPlaneSurface([loop])
    gmsh.model.geo.synchronize()
    gmsh.model.addPhysicalGroup(2, [surf], DOMAIN)
    gmsh.model.addPhysicalGroup(1, [l_surface], SURFACE)
    gmsh.model.addPhysicalGroup(1, [l_right], RIGHT)
    gmsh.model.addPhysicalGroup(1, [l_bottom], BOTTOM)
    gmsh.model.addPhysicalGroup(1, [l_fault], FAULT)
    gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
    gmsh.model.mesh.generate(2)
    return gmsh.model


t_mesh0 = time.perf_counter()
if rank == 0:
    gmsh_model = create_gmsh_model()
else:
    gmsh_model = None

mesh_data = gmshio.model_to_mesh(gmsh_model, comm, rank=0, gdim=2)
domain = mesh_data.mesh
facet_tags = mesh_data.facet_tags
if rank == 0:
    gmsh.finalize()
t_mesh = time.perf_counter() - t_mesh0

tdim = domain.topology.dim
fdim = tdim - 1

# ------------------------------------------------------------------ espacio y forma débil
V = fem.functionspace(domain, ("Lagrange", DEGREE, (domain.geometry.dim,)))
u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)


def epsilon(w):
    return ufl.sym(ufl.grad(w))


def sigma(w):
    Id = ufl.Identity(domain.geometry.dim)
    return lam * ufl.tr(epsilon(w)) * Id + 2.0 * mu * epsilon(w)


dx = ufl.dx(domain=domain)
a = ufl.inner(sigma(u), epsilon(v)) * dx
zero_force = fem.Constant(domain, PETSc.ScalarType((0.0, 0.0)))
Lform = ufl.dot(zero_force, v) * dx

# ------------------------------------------------------------------ perfil de la falla
def normalized_fault_coordinate(x):
    ax, ay = fault_start
    bx, by = fault_end
    abx, aby = bx - ax, by - ay
    denom = abx ** 2 + aby ** 2
    s = ((x[0] - ax) * abx + (x[1] - ay) * aby) / denom
    return np.clip(s, 0.0, 1.0)


def phi_function(s, center=0.55, width=0.22):
    g = np.exp(-0.5 * ((s - center) / width) ** 2)
    taper = np.sin(np.pi * s)
    phi = g * taper
    m = np.max(phi)
    return phi / m if m > 0 else phi


def fault_displacement(x):
    values = np.zeros((2, x.shape[1]))
    s = normalized_fault_coordinate(x)
    values[0, :] = phi_function(s) * U0   # ux = phi(s) U0  (horizontal)
    values[1, :] = 0.0                     # uy = 0
    return values

# ------------------------------------------------------------------ condiciones de Dirichlet
right_facets = facet_tags.find(RIGHT)
bottom_facets = facet_tags.find(BOTTOM)
fault_facets = facet_tags.find(FAULT)

# base: ux = uy = 0
u_bottom = fem.Function(V)
u_bottom.x.array[:] = 0.0
bc_bottom = fem.dirichletbc(u_bottom, fem.locate_dofs_topological(V, fdim, bottom_facets))

# borde derecho: ux = 0
Vx, _ = V.sub(0).collapse()
zero_x = fem.Function(Vx)
zero_x.x.array[:] = 0.0
right_dofs_x = fem.locate_dofs_topological((V.sub(0), Vx), fdim, right_facets)
bc_right = fem.dirichletbc(zero_x, right_dofs_x, V.sub(0))

# falla: ux = phi(s) U0, uy = 0
u_fault = fem.Function(V)
u_fault.interpolate(fault_displacement)
bc_fault = fem.dirichletbc(u_fault, fem.locate_dofs_topological(V, fdim, fault_facets))

bcs = [bc_bottom, bc_right, bc_fault]

# ------------------------------------------------------------------ resolver (con Monitor)
# Se instrumenta ENSAMBLAJE + SOLVE (no el mallado), consistente con scikit-fem.
from medicion import Monitor, append_result
import os, datetime as dt

t_solve0 = time.perf_counter()
with Monitor(device="cpu") as _mon:
    problem = LinearProblem(a, Lform, bcs=bcs,
                            petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
                            petsc_options_prefix="fem_")
    uh = problem.solve()
    # dolfinx >=0.9: solve() puede devolver (uh, converged_reason) o un Function
    if isinstance(uh, tuple):
        uh = uh[0]
t_solve = time.perf_counter() - t_solve0
_mres = _mon.result

# ------------------------------------------------------------------ verificación / salida
_bs = getattr(V.dofmap, "index_map_bs", None) or V.dofmap.bs
n_dofs = V.dofmap.index_map.size_global * _bs
ux_all = uh.x.array[0::2]
uy_all = uh.x.array[1::2]
umag = np.sqrt(ux_all ** 2 + uy_all ** 2)

if rank == 0:
    print("===== FEniCSx FEM P2 =====")
    print(f"DOFs (aprox)      : {n_dofs}")
    print(f"tiempo mallado    : {t_mesh:.4f} s")
    print(f"tiempo ensam+solve: {t_solve:.4f} s")
    print(f"ux max            : {ux_all.max() * 100:.3f} cm   (esperado ~6 cm)")
    print(f"|u| max           : {umag.max() * 100:.3f} cm     (esperado ~6 cm)")

# Guardar el desplazamiento para comparar contra scikit-fem (validación de 'mismos resultados').
np.save("fenics_ux.npy", ux_all)
np.save("fenics_uy.npy", uy_all)

# ------------------------------------------------------------------ fila al CSV de eficiencia
if rank == 0:
    umax_cm = float(umag.max() * 100)
    row = dict(method="fem-fenicsx", library="dolfinx", device_label="CPU",
               gpu_name="", rep=int(os.environ.get("REP", 1)),
               time_s=_mres["time_s"], cpu_energy_J=_mres["cpu_energy_J"],
               cpu_power_W=_mres["cpu_power_mean_W"],
               gpu_energy_J="", gpu_power_mean_W="", gpu_power_max_W="",
               ram_peak_MB=_mres["ram_peak_MB"], gpu_mem_peak_MB="",
               cpu_util_mean=_mres["cpu_util_mean"], cpu_util_max=_mres["cpu_util_max"],
               gpu_util_mean="", gpu_util_max="",
               n_dofs=n_dofs, umax_cm=round(umax_cm, 4),
               err_ux="", err_uy="", err_vec="", epochs="",
               n_samples=_mres["n_samples"],
               timestamp=dt.datetime.now().isoformat(timespec="seconds"))
    append_result(os.environ.get("CSV_OUT", "resultados_eficiencia.csv"), row)
    print(f"[fenicsx] fila agregada: t={row['time_s']:.5f}s "
          f"|u|max={umax_cm:.3f}cm", flush=True)
