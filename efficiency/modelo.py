"""
modelo.py — FEM (scikit-fem) y PINN (PyTorch) del problema de subduccion 2D.

Refactor limpio de `experimento_pesos_finalistas.py`: la misma fisica, mismos
parametros (§3 de CONTEXTO_PATAGON.md), mismos resultados numericos, pero en
funciones sin efectos secundarios al importar, para poder instrumentarlas de
extremo a extremo (tiempo / energia) desde `benchmark.py`.

- Elasticidad lineal estatica, deformacion plana. E=70e9, nu=0.25.
- Malla Gmsh lc=4 km, elementos P2 vectoriales, cuadratura orden 4, solver LU.
- PINN: MLP 5x64 tanh, Adam lr=1e-3, 5000 epocas, early-stop paciencia 300,
  pesos loss fault=80, bottom=20, right=5, pde=1, surface=1. Semilla 1234.
"""
import numpy as np

# ----------------------------------------------------------------- parametros
km, cm = 1000.0, 0.01
E, nu = 70e9, 0.25
mu = E / (2 * (1 + nu))
lam = E * nu / ((1 + nu) * (1 - 2 * nu))
U0 = 6.0 * cm

A = np.array([0., 0.])
B = np.array([300 * km, 0.])
C = np.array([300 * km, -100 * km])
D = np.array([220 * km, -80 * km])
fault_start, fault_end = A, D

SEED = 1234
LC_KM = 4.0

# escalas de normalizacion de la PINN (deben coincidir en entrenamiento e inferencia)
Lx, Ly = 300 * km, 100 * km
Uref = U0


# ============================================================================
#  FEM con scikit-fem
# ============================================================================
def build_mesh(msh_path="malla.msh", force=False):
    """Malla Gmsh (lc=4 km, ~1279 nodos) como MeshTri.

    La malla es fija y determinista. Si `malla.msh` ya existe se lee directamente
    con meshio (puro Python), evitando importar gmsh: util en contenedores sin
    libGLU (imagen pytorch). Solo se invoca gmsh si el .msh no esta o force=True.
    """
    import os
    import meshio
    from skfem import MeshTri
    if force or not os.path.exists(msh_path):
        import gmsh
        if gmsh.isInitialized():
            gmsh.finalize()
        gmsh.initialize()
        gmsh.model.add("s")
        pts = [gmsh.model.geo.addPoint(*P, 0., LC_KM * km) for P in (A, B, C, D)]
        lz = [gmsh.model.geo.addLine(pts[i], pts[(i + 1) % 4]) for i in range(4)]
        gmsh.model.geo.addPlaneSurface([gmsh.model.geo.addCurveLoop(lz)])
        gmsh.model.geo.synchronize()
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.model.mesh.generate(2)
        gmsh.write(msh_path)
        gmsh.finalize()
    msh = meshio.read(msh_path)
    tri = next(c.data for c in msh.cells if c.type == "triangle")
    return MeshTri(msh.points[:, :2].T, tri.T)


def _phi_np(s, c=.55, w=.22):
    q = np.exp(-.5 * ((s - c) / w) ** 2) * np.sin(np.pi * s)
    return q / q.max()


def solve_fem_skfem(mesh=None):
    """Resuelve el FEM P2 con scikit-fem. Devuelve dict con u, ux, uy, DOFs, |u|max."""
    from skfem import (Basis, ElementTriP2, ElementVector, BilinearForm,
                       asm, condense, solve)
    from skfem.helpers import ddot, sym_grad, trace
    if mesh is None:
        mesh = build_mesh()
    basis = Basis(mesh, ElementVector(ElementTriP2()), intorder=4)

    @BilinearForm
    def elf(u, v, w):
        return 2 * mu * ddot(sym_grad(u), sym_grad(v)) + \
            lam * trace(sym_grad(u)) * trace(sym_grad(v))

    Kf = asm(elf, basis)
    Ff = np.zeros(basis.N)

    def pos(x, p0, p1, tol=1.0):
        p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
        d = p1 - p0; L2 = float(d @ d)
        t = ((x.T - p0) @ d) / L2
        pr = p0[None, :] + np.outer(t, d)
        return (np.linalg.norm(x.T - pr, axis=1) < tol) & (t > -1e-9) & (t < 1 + 1e-9)

    def nfc(p, a=A, b=D):
        ab = b - a
        return np.clip(np.sum((p - a) * ab, 1) / np.sum(ab * ab), 0, 1)

    bo = basis.get_dofs(lambda x: pos(x, C, D))
    ri = basis.get_dofs(lambda x: pos(x, B, C))
    fa = basis.get_dofs(lambda x: pos(x, A, D))
    xb = np.zeros(basis.N)
    xb[bo.all(["u^1"])] = 0; xb[bo.all(["u^2"])] = 0; xb[ri.all(["u^1"])] = 0
    fx = fa.all(["u^1"]); fy = fa.all(["u^2"])
    xb[fx] = _phi_np(nfc(basis.doflocs[:, fx].T)) * U0
    xb[fy] = 0
    Dd = np.unique(np.concatenate([bo.all(["u^1"]), bo.all(["u^2"]),
                                   ri.all(["u^1"]), fx, fy]))
    Uf = solve(*condense(Kf, Ff, D=Dd, x=xb))
    ux = Uf[basis.nodal_dofs[0]]
    uy = Uf[basis.nodal_dofs[1]]
    umag = np.sqrt(ux ** 2 + uy ** 2)
    return dict(mesh=mesh, basis=basis, U=Uf, ux=ux, uy=uy,
                u_vec=np.column_stack([ux, uy]).ravel(),
                n_dofs=basis.N, umax_cm=float(umag.max() / cm),
                nodes=np.column_stack([mesh.p[0], mesh.p[1]]).astype(np.float32))


# ============================================================================
#  PINN con PyTorch
# ============================================================================
def train_pinn(fem, device="cpu", w_fault=80., w_base=20.,
               n_epochs=5000, n_int=2500, n_bnd=700, patience=300, seed=SEED):
    """Entrena la PINN en `device` y devuelve modelo + errores rel. L2 vs FEM (%)."""
    import torch, torch.nn as nn
    from matplotlib.path import Path
    dev = torch.device(device)
    Lx, Ly = 300 * km, 100 * km
    Lref, Uref = Lx, U0
    Sref = E * Uref / Lref
    Rref = Sref / Lref
    poly = Path(np.array([A, B, C, D]))
    nodes = fem["nodes"]
    ux_fem, uy_fem, u_fem_vec = fem["ux"], fem["uy"], fem["u_vec"]

    def s_int(n):
        lo = np.array([A, B, C, D]).min(0); hi = np.array([A, B, C, D]).max(0)
        out = []
        while len(out) < n:
            cnd = np.column_stack([np.random.uniform(lo[0], hi[0], n),
                                   np.random.uniform(lo[1], hi[1], n)])
            out.extend(cnd[poly.contains_points(cnd)].tolist())
        return np.array(out[:n], dtype=np.float32)

    def s_seg(p0, p1, n):
        t = np.random.rand(n, 1).astype(np.float32)
        return ((1 - t) * p0 + t * p1).astype(np.float32)

    def tt(p): return torch.tensor(p, dtype=torch.float32, device=dev)
    def nxy(xy): return torch.cat([xy[:, 0:1] / Lx, xy[:, 1:2] / Ly], 1)

    def fct(xy):
        a = tt(fault_start).view(1, 2); b = tt(fault_end).view(1, 2); ab = b - a
        return torch.clamp(torch.sum((xy - a) * ab, 1, keepdim=True) /
                           torch.sum(ab * ab), 0, 1)

    def phit(s, c=.55, w=.22):
        p = torch.exp(-.5 * ((s - c) / w) ** 2) * torch.sin(torch.pi * s)
        m = p.max()
        return torch.where(m > 0, p / m, p)

    class PINN(nn.Module):
        def __init__(s, h=64, L=5):
            super().__init__()
            ly = [nn.Linear(2, h), nn.Tanh()]
            for _ in range(L - 1):
                ly += [nn.Linear(h, h), nn.Tanh()]
            ly += [nn.Linear(h, 2)]
            s.net = nn.Sequential(*ly)
        def forward(s, x): return s.net(x)

    torch.manual_seed(seed); np.random.seed(seed)
    model = PINN().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    W = {"pde": 1., "bottom": w_base, "right": 5., "fault": w_fault, "surface": 1.}
    best, cnt, best_sd = np.inf, 0, None

    def disp(xy): return Uref * model(nxy(xy))
    def dg(y, x): return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True)[0]

    def ss(xy):
        xy.requires_grad_(True); u = disp(xy)
        gx = dg(u[:, 0:1], xy); gy = dg(u[:, 1:2], xy)
        exx = gx[:, 0:1]; eyy = gy[:, 1:2]; exy = 0.5 * (gx[:, 1:2] + gy[:, 0:1])
        tr = exx + eyy
        return u, lam * tr + 2 * mu * exx, lam * tr + 2 * mu * eyy, 2 * mu * exy

    def rez(xy):
        xy.requires_grad_(True); _, sxx, syy, sxy = ss(xy)
        gxx = dg(sxx, xy); gyy = dg(syy, xy); gxy = dg(sxy, xy)
        return gxx[:, 0:1] + gxy[:, 1:2], gxy[:, 0:1] + gyy[:, 1:2]

    epochs_done = 0
    for ep in range(1, n_epochs + 1):
        epochs_done = ep
        opt.zero_grad()
        xy = tt(s_int(n_int)); rx, ry = rez(xy)
        l_pde = torch.mean((rx / Rref) ** 2 + (ry / Rref) ** 2)
        ub = disp(tt(s_seg(C, D, n_bnd)))
        l_bot = torch.mean((ub[:, 0:1] / Uref) ** 2) + torch.mean((ub[:, 1:2] / Uref) ** 2)
        urr = disp(tt(s_seg(B, C, n_bnd)))
        l_rig = torch.mean((urr[:, 0:1] / Uref) ** 2)
        xf = tt(s_seg(D, A, n_bnd)); uf = disp(xf); tgt = phit(fct(xf)) * U0
        l_fau = torch.mean(((uf[:, 0:1] - tgt) / Uref) ** 2) + torch.mean((uf[:, 1:2] / Uref) ** 2)
        xs = tt(s_seg(A, B, n_bnd)); _, _, syy_s, sxy_s = ss(xs)
        l_sur = torch.mean((sxy_s / Sref) ** 2) + torch.mean((syy_s / Sref) ** 2)
        loss = (W["pde"] * l_pde + W["bottom"] * l_bot + W["right"] * l_rig +
                W["fault"] * l_fau + W["surface"] * l_sur)
        loss.backward(); opt.step()
        cur = loss.item()
        if cur < best - 1e-6:
            best, cnt = cur, 0
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            cnt += 1
        if cnt >= patience:
            break

    model.load_state_dict(best_sd); model.eval()
    if device != "cpu":
        torch.cuda.synchronize()
    with torch.no_grad():
        up = disp(tt(nodes)).cpu().numpy()
    e_vec = np.linalg.norm(np.column_stack([up[:, 0], up[:, 1]]).ravel() - u_fem_vec) / np.linalg.norm(u_fem_vec)
    e_ux = np.linalg.norm(up[:, 0] - ux_fem) / np.linalg.norm(ux_fem)
    e_uy = np.linalg.norm(up[:, 1] - uy_fem) / np.linalg.norm(uy_fem)
    return dict(model=model, up=up, epochs=epochs_done, best_loss=best,
                err_vec=e_vec * 100, err_ux=e_ux * 100, err_uy=e_uy * 100)


# ============================================================================
#  Inferencia de la PINN (uso del modelo ya entrenado) — para comparar contra el
#  "solve" del FEM. Ambos producen el campo de desplazamientos en los nodos.
# ============================================================================
def _pinn_module(h=64, L=5):
    """Construye la arquitectura MLP 5x64 tanh (sin entrenar)."""
    import torch.nn as nn
    class PINN(nn.Module):
        def __init__(s):
            super().__init__()
            ly = [nn.Linear(2, h), nn.Tanh()]
            for _ in range(L - 1):
                ly += [nn.Linear(h, h), nn.Tanh()]
            ly += [nn.Linear(h, 2)]
            s.net = nn.Sequential(*ly)
        def forward(s, x):
            return s.net(x)
    return PINN()


def save_pinn(model, path):
    import torch
    torch.save(model.state_dict(), path)


def load_pinn(path, device="cpu"):
    """Carga los pesos de un PINN entrenado en `device` y lo deja en modo eval."""
    import torch
    m = _pinn_module().to(torch.device(device))
    m.load_state_dict(torch.load(path, map_location=torch.device(device)))
    m.eval()
    return m


def pinn_infer_field(model, nodes_np, device="cpu"):
    """Un forward pass: devuelve el desplazamiento (m) en cada nodo. Sin gradientes."""
    import torch
    dev = torch.device(device)
    xy = torch.tensor(nodes_np, dtype=torch.float32, device=dev)
    nx = torch.cat([xy[:, 0:1] / Lx, xy[:, 1:2] / Ly], 1)
    with torch.no_grad():
        return (Uref * model(nx)).cpu().numpy()


def time_pinn_inference(model, nodes_np, device="cpu", reps=30, inner=200, warmup=20):
    """Cronometra SOLO la inferencia (forward de la red en los nodos).

    - Descarta `warmup` llamadas (la 1a en GPU compila kernels/asigna memoria).
    - Cada una de las `reps` mediciones promedia `inner` forwards para bajar el
      ruido de temporizar operaciones sub-milisegundo.
    - En GPU sincroniza (torch.cuda.synchronize) antes y despues de cada ventana.
    Devuelve la lista de tiempos por-inferencia [s].
    """
    import torch, time
    dev = torch.device(device)
    xy = torch.tensor(nodes_np, dtype=torch.float32, device=dev)
    nx = torch.cat([xy[:, 0:1] / Lx, xy[:, 1:2] / Ly], 1)
    is_cuda = (dev.type == "cuda")

    def one():
        with torch.no_grad():
            return Uref * model(nx)

    for _ in range(warmup):
        one()
    if is_cuda:
        torch.cuda.synchronize()

    times = []
    for _ in range(reps):
        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(inner):
            one()
        if is_cuda:
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) / inner)
    return times


if __name__ == "__main__":
    import time
    t0 = time.perf_counter()
    fem = solve_fem_skfem()
    print(f"[FEM skfem] DOFs={fem['n_dofs']}  |u|max={fem['umax_cm']:.3f} cm  "
          f"({time.perf_counter() - t0:.3f} s)")
