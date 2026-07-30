"""
Experimento de selección de los pesos del loss de la PINN.

Metodología (defendible):
  - La solución FEM (verificada) se usa como REFERENCIA DE VALIDACIÓN.
  - Métrica objetiva: error relativo L2 del desplazamiento PINN vs FEM.
  - Barrido de-un-factor-a-la-vez (OFAT): primero el peso de la falla
    (dominante), luego el de la base.
  - Comparación JUSTA: misma semilla y presupuesto de épocas fijo en
    todas las corridas -> la diferencia se debe solo a los pesos.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gmsh, meshio
import torch, torch.nn as nn
from matplotlib.path import Path
from skfem import (MeshTri, Basis, ElementTriP2, ElementVector,
                   BilinearForm, asm, condense, solve)
from skfem.helpers import ddot, sym_grad, trace

# ------------------------------------------------------------------ parámetros
km, cm = 1000.0, 0.01
E, nu = 70e9, 0.25
mu = E / (2 * (1 + nu)); lam = E * nu / ((1 + nu) * (1 - 2 * nu))
U0 = 6.0 * cm
A = np.array([0., 0.]); B = np.array([300 * km, 0.])
C = np.array([300 * km, -100 * km]); D = np.array([220 * km, -80 * km])
fault_start, fault_end = A, D

# ------------------------------------------------------------------ FEM (referencia)
if gmsh.isInitialized(): gmsh.finalize()
gmsh.initialize(); gmsh.model.add("s")
pts = [gmsh.model.geo.addPoint(*P, 0., 4.0 * km) for P in (A, B, C, D)]
ls = [gmsh.model.geo.addLine(pts[i], pts[(i + 1) % 4]) for i in range(4)]
gmsh.model.geo.addPlaneSurface([gmsh.model.geo.addCurveLoop(ls)]); gmsh.model.geo.synchronize()
gmsh.option.setNumber("Mesh.MshFileVersion", 2.2); gmsh.model.mesh.generate(2)
gmsh.write("malla.msh"); gmsh.finalize()
msh = meshio.read("malla.msh"); tri = next(c.data for c in msh.cells if c.type == "triangle")
mesh = MeshTri(msh.points[:, :2].T, tri.T)
basis = Basis(mesh, ElementVector(ElementTriP2()), intorder=4)

@BilinearForm
def elast(u, v, w): return 2 * mu * ddot(sym_grad(u), sym_grad(v)) + lam * trace(sym_grad(u)) * trace(sym_grad(v))
Kf = asm(elast, basis); Ff = np.zeros(basis.N)

def pos(x, p0, p1, tol=1.0):
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float); d = p1 - p0; L2 = float(d @ d)
    t = ((x.T - p0) @ d) / L2; pr = p0[None, :] + np.outer(t, d)
    return (np.linalg.norm(x.T - pr, axis=1) < tol) & (t > -1e-9) & (t < 1 + 1e-9)
def nfc(p, a=A, b=D):
    ab = b - a; return np.clip(np.sum((p - a) * ab, 1) / np.sum(ab * ab), 0, 1)
def phi_np(s, c=.55, w=.22):
    q = np.exp(-.5 * ((s - c) / w) ** 2) * np.sin(np.pi * s); return q / q.max()

bo = basis.get_dofs(lambda x: pos(x, C, D)); ri = basis.get_dofs(lambda x: pos(x, B, C))
fa = basis.get_dofs(lambda x: pos(x, A, D))
xb = np.zeros(basis.N); xb[bo.all(["u^1"])] = 0; xb[bo.all(["u^2"])] = 0; xb[ri.all(["u^1"])] = 0
fx = fa.all(["u^1"]); fy = fa.all(["u^2"]); xb[fx] = phi_np(nfc(basis.doflocs[:, fx].T)) * U0; xb[fy] = 0
Dd = np.unique(np.concatenate([bo.all(["u^1"]), bo.all(["u^2"]), ri.all(["u^1"]), fx, fy]))
U = solve(*condense(Kf, Ff, D=Dd, x=xb))
ux_fem = U[basis.nodal_dofs[0]]; uy_fem = U[basis.nodal_dofs[1]]
u_fem_vec = np.column_stack([ux_fem, uy_fem]).ravel()
print("FEM listo. Nodos:", mesh.p.shape[1])

# ------------------------------------------------------------------ PINN
device = torch.device("cpu")
Lx, Ly = 300 * km, 100 * km
Lref, Uref = Lx, U0; Sref = E * Uref / Lref; Rref = Sref / Lref
poly = Path(np.array([A, B, C, D]))
nodes = np.column_stack([mesh.p[0], mesh.p[1]]).astype(np.float32)

def s_int(n):
    lo = np.array([A, B, C, D]).min(0); hi = np.array([A, B, C, D]).max(0); out = []
    while len(out) < n:
        cnd = np.column_stack([np.random.uniform(lo[0], hi[0], n), np.random.uniform(lo[1], hi[1], n)])
        out.extend(cnd[poly.contains_points(cnd)].tolist())
    return np.array(out[:n], dtype=np.float32)
def s_seg(p0, p1, n):
    t = np.random.rand(n, 1).astype(np.float32); return ((1 - t) * p0 + t * p1).astype(np.float32)
def tt(p): return torch.tensor(p, dtype=torch.float32, device=device)
def nxy(xy): return torch.cat([xy[:, 0:1] / Lx, xy[:, 1:2] / Ly], 1)
def fct(xy):
    a = tt(fault_start).view(1, 2); b = tt(fault_end).view(1, 2); ab = b - a
    return torch.clamp(torch.sum((xy - a) * ab, 1, keepdim=True) / torch.sum(ab * ab), 0, 1)
def phit(s, c=.55, w=.22):
    p = torch.exp(-.5 * ((s - c) / w) ** 2) * torch.sin(torch.pi * s); m = p.max()
    return torch.where(m > 0, p / m, p)

class PINN(nn.Module):
    def __init__(s, h=64, L=5):
        super().__init__(); ly = [nn.Linear(2, h), nn.Tanh()]
        for _ in range(L - 1): ly += [nn.Linear(h, h), nn.Tanh()]
        ly += [nn.Linear(h, 2)]; s.net = nn.Sequential(*ly)
    def forward(s, x): return s.net(x)

def train(weights, n_epochs=2000, n_int=2000, n_bnd=600, seed=1234):
    """Entrena una PINN con los pesos dados y devuelve el error de validación vs FEM."""
    torch.manual_seed(seed); np.random.seed(seed)          # <- MISMA semilla: comparación justa
    model = PINN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    def disp(xy): return Uref * model(nxy(xy))
    def dg(y, x): return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True)[0]
    def ss(xy):
        xy.requires_grad_(True); u = disp(xy)
        gx = dg(u[:, 0:1], xy); gy = dg(u[:, 1:2], xy)
        exx = gx[:, 0:1]; eyy = gy[:, 1:2]; exy = 0.5 * (gx[:, 1:2] + gy[:, 0:1]); tr = exx + eyy
        return u, lam * tr + 2 * mu * exx, lam * tr + 2 * mu * eyy, 2 * mu * exy
    def res(xy):
        xy.requires_grad_(True); _, sxx, syy, sxy = ss(xy)
        gxx = dg(sxx, xy); gyy = dg(syy, xy); gxy = dg(sxy, xy)
        return gxx[:, 0:1] + gxy[:, 1:2], gxy[:, 0:1] + gyy[:, 1:2]

    for ep in range(n_epochs):
        opt.zero_grad()
        xy = tt(s_int(n_int)); rx, ry = res(xy)
        l_pde = torch.mean((rx / Rref) ** 2 + (ry / Rref) ** 2)
        ub = disp(tt(s_seg(C, D, n_bnd))); l_bot = torch.mean((ub[:, 0:1] / Uref) ** 2) + torch.mean((ub[:, 1:2] / Uref) ** 2)
        urr = disp(tt(s_seg(B, C, n_bnd))); l_rig = torch.mean((urr[:, 0:1] / Uref) ** 2)
        xf = tt(s_seg(D, A, n_bnd)); uf = disp(xf); tgt = phit(fct(xf)) * U0
        l_fau = torch.mean(((uf[:, 0:1] - tgt) / Uref) ** 2) + torch.mean((uf[:, 1:2] / Uref) ** 2)
        xs = tt(s_seg(A, B, n_bnd)); _, _, syy_s, sxy_s = ss(xs)
        l_sur = torch.mean((sxy_s / Sref) ** 2) + torch.mean((syy_s / Sref) ** 2)
        loss = (weights["pde"] * l_pde + weights["bottom"] * l_bot + weights["right"] * l_rig
                + weights["fault"] * l_fau + weights["surface"] * l_sur)
        loss.backward(); opt.step()

    model.eval()
    with torch.no_grad():
        up = disp(tt(nodes)).cpu().numpy()
    u_p_vec = np.column_stack([up[:, 0], up[:, 1]]).ravel()
    err = np.linalg.norm(u_p_vec - u_fem_vec) / np.linalg.norm(u_fem_vec)
    err_ux = np.linalg.norm(up[:, 0] - ux_fem) / np.linalg.norm(ux_fem)
    err_uy = np.linalg.norm(up[:, 1] - uy_fem) / np.linalg.norm(uy_fem)
    return err, err_ux, err_uy

BASE = {"pde": 1.0, "bottom": 10.0, "right": 5.0, "fault": 20.0, "surface": 1.0}

# ---------- PASO 0: baseline neutro (todos = 1) ----------
w0 = {k: 1.0 for k in BASE}
e0 = train(w0)
print(f"\n[Paso 0] baseline (todos=1):  error validacion = {e0[0]*100:.2f} %")

# ---------- PASO 1: barrido del peso de la FALLA ----------
print("\n[Paso 1] Barrido peso de la FALLA (base=10 fijo):")
fault_vals = [1, 3, 10, 20, 40]
res_fault = []
for wf in fault_vals:
    w = dict(BASE); w["fault"] = wf
    e = train(w)
    res_fault.append((wf, *e))
    print(f"   fault={wf:>3} -> err={e[0]*100:6.2f} %  (ux={e[1]*100:.2f}%  uy={e[2]*100:.2f}%)")
best_fault = min(res_fault, key=lambda r: r[1])[0]
print(f"   -> mejor peso de falla: {best_fault}")

# ---------- PASO 2: barrido del peso de la BASE (con la mejor falla) ----------
print(f"\n[Paso 2] Barrido peso de la BASE (fault={best_fault} fijo):")
base_vals = [1, 5, 10, 20]
res_base = []
for wb in base_vals:
    w = dict(BASE); w["fault"] = best_fault; w["bottom"] = wb
    e = train(w)
    res_base.append((wb, *e))
    print(f"   base={wb:>3}  -> err={e[0]*100:6.2f} %  (ux={e[1]*100:.2f}%  uy={e[2]*100:.2f}%)")
best_base = min(res_base, key=lambda r: r[1])[0]
print(f"   -> mejor peso de base: {best_base}")

print(f"\n==> COMBINACION ELEGIDA: fault={best_fault}, bottom={best_base}, resto por defecto")

# ------------------------------------------------------------------ DIAGRAMA
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
fw = [r[0] for r in res_fault]; fe = [r[1] * 100 for r in res_fault]
axes[0].plot(fw, fe, "o-", lw=2)
axes[0].axhline(e0[0] * 100, color="gray", ls="--", lw=1, label=f"baseline (todos=1): {e0[0]*100:.1f}%")
axes[0].scatter([best_fault], [min(fe)], color="red", zorder=5, s=90, label=f"elegido: {best_fault}")
axes[0].set_xlabel("peso de la falla  $w_{fault}$"); axes[0].set_ylabel("error rel. L2 vs FEM [%]")
axes[0].set_title("Paso 1 — barrido del peso de la falla"); axes[0].grid(alpha=.3); axes[0].legend()

bw = [r[0] for r in res_base]; be = [r[1] * 100 for r in res_base]
axes[1].plot(bw, be, "s-", lw=2, color="tab:green")
axes[1].scatter([best_base], [min(be)], color="red", zorder=5, s=90, label=f"elegido: {best_base}")
axes[1].set_xlabel("peso de la base  $w_{base}$"); axes[1].set_ylabel("error rel. L2 vs FEM [%]")
axes[1].set_title(f"Paso 2 — barrido del peso de la base (falla={best_fault})"); axes[1].grid(alpha=.3); axes[1].legend()

fig.suptitle("Selección de pesos del loss por validación contra FEM (OFAT)", fontweight="bold")
plt.tight_layout()
plt.savefig("experimento_pesos_pinn.png", dpi=150, bbox_inches="tight")
print("\nGuardado: experimento_pesos_pinn.png")
