import numpy as np
import pandas as pd
import gmsh
import ufl

from mpi4py import MPI
from petsc4py import PETSc

from dolfinx import fem
from dolfinx.fem.petsc import LinearProblem
from dolfinx.io import XDMFFile
from dolfinx.io import gmsh as gmshio


comm = MPI.COMM_WORLD
rank = comm.rank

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

fault_start = A
fault_end = D

DOMAIN = 1
SURFACE = 2
RIGHT = 3
BOTTOM = 4
FAULT = 5

lc_km = 8.0


def create_gmsh_model():
    gmsh.initialize()
    gmsh.model.add("modelo_subduccion_fenicsx")

    lc = lc_km * km

    pA = gmsh.model.geo.addPoint(A[0], A[1], 0.0, lc)
    pB = gmsh.model.geo.addPoint(B[0], B[1], 0.0, lc)
    pC = gmsh.model.geo.addPoint(C[0], C[1], 0.0, lc)
    pD = gmsh.model.geo.addPoint(D[0], D[1], 0.0, lc)

    l_surface = gmsh.model.geo.addLine(pA, pB)
    l_right = gmsh.model.geo.addLine(pB, pC)
    l_bottom = gmsh.model.geo.addLine(pC, pD)
    l_fault = gmsh.model.geo.addLine(pD, pA)

    loop = gmsh.model.geo.addCurveLoop(
        [l_surface, l_right, l_bottom, l_fault]
    )

    surface = gmsh.model.geo.addPlaneSurface([loop])

    gmsh.model.geo.synchronize()

    gmsh.model.addPhysicalGroup(2, [surface], DOMAIN)
    gmsh.model.setPhysicalName(2, DOMAIN, "domain")

    gmsh.model.addPhysicalGroup(1, [l_surface], SURFACE)
    gmsh.model.setPhysicalName(1, SURFACE, "surface")

    gmsh.model.addPhysicalGroup(1, [l_right], RIGHT)
    gmsh.model.setPhysicalName(1, RIGHT, "right")

    gmsh.model.addPhysicalGroup(1, [l_bottom], BOTTOM)
    gmsh.model.setPhysicalName(1, BOTTOM, "bottom")

    gmsh.model.addPhysicalGroup(1, [l_fault], FAULT)
    gmsh.model.setPhysicalName(1, FAULT, "fault")

    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)

    gmsh.model.mesh.generate(2)
    gmsh.write("modelo_subduccion_fenicsx.msh")

    return gmsh.model


if rank == 0:
    gmsh_model = create_gmsh_model()
else:
    gmsh_model = None


mesh_data = gmshio.model_to_mesh(
    gmsh_model,
    comm,
    rank=0,
    gdim=2
)

domain = mesh_data.mesh
cell_tags = mesh_data.cell_tags
facet_tags = mesh_data.facet_tags

if rank == 0:
    gmsh.finalize()

tdim = domain.topology.dim
fdim = tdim - 1

with XDMFFile(comm, "modelo_subduccion_mesh.xdmf", "w") as xdmf:
    xdmf.write_mesh(domain)


def normalized_fault_coordinate(x):
    ax, ay = fault_start
    bx, by = fault_end

    abx = bx - ax
    aby = by - ay

    px = x[0] - ax
    py = x[1] - ay

    denom = abx**2 + aby**2

    s = (px * abx + py * aby) / denom
    return np.clip(s, 0.0, 1.0)


def phi_function(s, center=0.55, width=0.22):
    gaussian = np.exp(-0.5 * ((s - center) / width) ** 2)
    taper = np.sin(np.pi * s)

    phi = gaussian * taper

    max_phi = np.max(phi)
    if max_phi > 0.0:
        phi = phi / max_phi

    return phi


def fault_displacement_expression(x):
    values = np.zeros((2, x.shape[1]))

    s = normalized_fault_coordinate(x)
    phi = phi_function(s)

    values[0, :] = phi * U0
    values[1, :] = 0.0

    return values


V = fem.functionspace(
    domain,
    ("Lagrange", 1, (domain.geometry.dim,))
)

u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)


def epsilon(w):
    return ufl.sym(ufl.grad(w))


def sigma(w):
    I = ufl.Identity(domain.geometry.dim)
    return lam * ufl.tr(epsilon(w)) * I + 2.0 * mu * epsilon(w)


dx = ufl.dx(domain=domain)

a = ufl.inner(sigma(u), epsilon(v)) * dx

zero_force = fem.Constant(
    domain,
    PETSc.ScalarType((0.0, 0.0))
)

L = ufl.dot(zero_force, v) * dx


right_facets = facet_tags.find(RIGHT)
bottom_facets = facet_tags.find(BOTTOM)
fault_facets = facet_tags.find(FAULT)

u_bottom = fem.Function(V)
u_bottom.x.array[:] = 0.0

bottom_dofs = fem.locate_dofs_topological(
    V,
    fdim,
    bottom_facets
)

bc_bottom = fem.dirichletbc(
    u_bottom,
    bottom_dofs
)

Vx, _ = V.sub(0).collapse()

zero_x = fem.Function(Vx)
zero_x.x.array[:] = 0.0

right_dofs_x = fem.locate_dofs_topological(
    (V.sub(0), Vx),
    fdim,
    right_facets
)

bc_right_x = fem.dirichletbc(
    zero_x,
    right_dofs_x,
    V.sub(0)
)

u_fault = fem.Function(V)
u_fault.interpolate(fault_displacement_expression)

fault_dofs = fem.locate_dofs_topological(
    V,
    fdim,
    fault_facets
)

bc_fault = fem.dirichletbc(
    u_fault,
    fault_dofs
)

bcs = [
    bc_bottom,
    bc_right_x,
    bc_fault
]


problem = LinearProblem(
    a,
    L,
    bcs=bcs,
    petsc_options={
        "ksp_type": "preonly",
        "pc_type": "lu"
    },
    petsc_options_prefix="subduccion_final_"
)

uh = problem.solve()
uh.name = "displacement"


with XDMFFile(comm, "resultado_desplazamiento.xdmf", "w") as xdmf:
    xdmf.write_mesh(domain)
    xdmf.write_function(uh)


Q = fem.functionspace(
    domain,
    ("Lagrange", 1)
)

interp_points = Q.element.interpolation_points
if callable(interp_points):
    interp_points = interp_points()

u_mag_expr = ufl.sqrt(ufl.dot(uh, uh))

u_mag = fem.Function(Q)
u_mag.name = "displacement_magnitude"

expr_mag = fem.Expression(
    u_mag_expr,
    interp_points
)

u_mag.interpolate(expr_mag)

with XDMFFile(comm, "resultado_magnitud_desplazamiento.xdmf", "w") as xdmf:
    xdmf.write_mesh(domain)
    xdmf.write_function(u_mag)


eps_uh = epsilon(uh)
stress_uh = sigma(uh)

sxx = stress_uh[0, 0]
syy = stress_uh[1, 1]
sxy = stress_uh[0, 1]

szz = lam * ufl.tr(eps_uh)

von_mises_expr = ufl.sqrt(
    0.5 * (
        (sxx - syy) ** 2
        + (syy - szz) ** 2
        + (szz - sxx) ** 2
    )
    + 3.0 * sxy ** 2
)

von_mises = fem.Function(Q)
von_mises.name = "von_mises"

expr_vm = fem.Expression(
    von_mises_expr,
    interp_points
)

von_mises.interpolate(expr_vm)

with XDMFFile(comm, "resultado_von_mises.xdmf", "w") as xdmf:
    xdmf.write_mesh(domain)
    xdmf.write_function(von_mises)


def collapse_component(component):
    collapsed = component.collapse()

    if isinstance(collapsed, tuple):
        return collapsed[0]

    return collapsed


ux_fun = collapse_component(uh.sub(0))
uy_fun = collapse_component(uh.sub(1))

ux_fun.name = "ux"
uy_fun.name = "uy"

with XDMFFile(comm, "resultado_ux.xdmf", "w") as xdmf:
    xdmf.write_mesh(domain)
    xdmf.write_function(ux_fun)

with XDMFFile(comm, "resultado_uy.xdmf", "w") as xdmf:
    xdmf.write_mesh(domain)
    xdmf.write_function(uy_fun)


coords = ux_fun.function_space.tabulate_dof_coordinates()

ux_values = ux_fun.x.array
uy_values = uy_fun.x.array
u_mag_values = u_mag.x.array
vm_values = von_mises.x.array

n = min(
    coords.shape[0],
    len(ux_values),
    len(uy_values),
    len(u_mag_values),
    len(vm_values)
)

df_local = pd.DataFrame({
    "rank": rank,
    "x_m": coords[:n, 0],
    "y_m": coords[:n, 1],
    "x_km": coords[:n, 0] / km,
    "y_km": coords[:n, 1] / km,
    "ux_m": ux_values[:n],
    "uy_m": uy_values[:n],
    "u_magnitude_m": u_mag_values[:n],
    "von_mises_pa": vm_values[:n]
})

csv_name = f"resultados_subduccion_rank_{rank}.csv"
df_local.to_csv(csv_name, index=False)


num_cells_local = domain.topology.index_map(tdim).size_local
num_vertices_local = domain.topology.index_map(0).size_local

num_cells_total = comm.allreduce(num_cells_local, op=MPI.SUM)
num_vertices_total = comm.allreduce(num_vertices_local, op=MPI.SUM)

surface_total = comm.allreduce(len(facet_tags.find(SURFACE)), op=MPI.SUM)
right_total = comm.allreduce(len(right_facets), op=MPI.SUM)
bottom_total = comm.allreduce(len(bottom_facets), op=MPI.SUM)
fault_total = comm.allreduce(len(fault_facets), op=MPI.SUM)

local_max_u = np.max(np.abs(u_mag_values))
global_max_u = comm.allreduce(local_max_u, op=MPI.MAX)

local_max_vm = np.max(vm_values)
global_max_vm = comm.allreduce(local_max_vm, op=MPI.MAX)

if rank == 0:
    print("===================================================")
    print("MODELO FINAL: SUBDUCCION 2D GMSH + FENICSX")
    print("===================================================")
    print("")
    print("Geometria:")
    print("A = (0, 0) km")
    print("B = (300, 0) km")
    print("C = (300, -100) km")
    print("D = (220, -80) km")
    print("")
    print("Fisica:")
    print("Elasticidad lineal estatica")
    print("Deformacion plana")
    print(f"E      = {E:.3e} Pa")
    print(f"nu     = {nu:.3f}")
    print(f"lambda = {lam:.3e} Pa")
    print(f"mu     = {mu:.3e} Pa")
    print("")
    print("Condiciones de borde:")
    print("SURFACE : libre")
    print("BOTTOM  : ux = 0, uy = 0")
    print("RIGHT   : ux = 0")
    print("FAULT   : ux = phi(s) * U0, uy = 0")
    print(f"U0      = {U0:.3e} m/anio")
    print("")
    print("Malla:")
    print(f"Vertices totales aprox.  : {num_vertices_total}")
    print(f"Elementos totales aprox. : {num_cells_total}")
    print("")
    print("Facetas:")
    print(f"SURFACE : {surface_total}")
    print(f"RIGHT   : {right_total}")
    print(f"BOTTOM  : {bottom_total}")
    print(f"FAULT   : {fault_total}")
    print("")
    print("Resultados:")
    print(f"Maximo global |u|       : {global_max_u:.6e} m")
    print(f"Maximo global von Mises : {global_max_vm:.6e} Pa")
    print("")
    print("Archivos generados:")
    print("- modelo_subduccion_fenicsx.msh")
    print("- modelo_subduccion_mesh.xdmf / .h5")
    print("- resultado_desplazamiento.xdmf / .h5")
    print("- resultado_magnitud_desplazamiento.xdmf / .h5")
    print("- resultado_von_mises.xdmf / .h5")
    print("- resultado_ux.xdmf / .h5")
    print("- resultado_uy.xdmf / .h5")
    print("- resultados_subduccion_rank_*.csv")