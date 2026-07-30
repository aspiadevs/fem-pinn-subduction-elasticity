"""
Grid 2D de los pesos del loss (interfaz x base) con mapa de calor.
Mejora sobre el OFAT: explora TODAS las combinaciones -> captura la interacción.
Metrica: error relativo L2 del desplazamiento PINN vs FEM (referencia).
Comparacion justa: misma semilla y presupuesto de epocas fijo en cada celda.
"""
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gmsh, meshio, torch, torch.nn as nn, time
from matplotlib.path import Path
from skfem import (MeshTri, Basis, ElementTriP2, ElementVector, BilinearForm, asm, condense, solve)
from skfem.helpers import ddot, sym_grad, trace

km, cm = 1000.0, 0.01
E, nu = 70e9, 0.25
mu = E/(2*(1+nu)); lam = E*nu/((1+nu)*(1-2*nu)); U0 = 6.0*cm
A=np.array([0.,0.]); B=np.array([300*km,0.]); C=np.array([300*km,-100*km]); D=np.array([220*km,-80*km])
fault_start, fault_end = A, D

if gmsh.isInitialized(): gmsh.finalize()
gmsh.initialize(); gmsh.model.add("s")
pts=[gmsh.model.geo.addPoint(*P,0.,4.0*km) for P in (A,B,C,D)]
ls=[gmsh.model.geo.addLine(pts[i],pts[(i+1)%4]) for i in range(4)]
gmsh.model.geo.addPlaneSurface([gmsh.model.geo.addCurveLoop(ls)]); gmsh.model.geo.synchronize()
gmsh.option.setNumber("Mesh.MshFileVersion",2.2); gmsh.model.mesh.generate(2); gmsh.write("malla.msh"); gmsh.finalize()
msh=meshio.read("malla.msh"); tri=next(c.data for c in msh.cells if c.type=="triangle")
mesh=MeshTri(msh.points[:,:2].T, tri.T)
basis=Basis(mesh, ElementVector(ElementTriP2()), intorder=4)
@BilinearForm
def elf(u,v,w): return 2*mu*ddot(sym_grad(u),sym_grad(v))+lam*trace(sym_grad(u))*trace(sym_grad(v))
Kf=asm(elf,basis); Ff=np.zeros(basis.N)
def pos(x,p0,p1,tol=1.0):
    p0=np.asarray(p0,float);p1=np.asarray(p1,float);d=p1-p0;L2=float(d@d)
    t=((x.T-p0)@d)/L2; pr=p0[None,:]+np.outer(t,d)
    return (np.linalg.norm(x.T-pr,axis=1)<tol)&(t>-1e-9)&(t<1+1e-9)
def nfc(p,a=A,b=D):
    ab=b-a; return np.clip(np.sum((p-a)*ab,1)/np.sum(ab*ab),0,1)
def phi_np(s,c=.55,w=.22):
    q=np.exp(-.5*((s-c)/w)**2)*np.sin(np.pi*s); return q/q.max()
bo=basis.get_dofs(lambda x:pos(x,C,D)); ri=basis.get_dofs(lambda x:pos(x,B,C)); fa=basis.get_dofs(lambda x:pos(x,A,D))
xb=np.zeros(basis.N); xb[bo.all(["u^1"])]=0; xb[bo.all(["u^2"])]=0; xb[ri.all(["u^1"])]=0
fx=fa.all(["u^1"]); fy=fa.all(["u^2"]); xb[fx]=phi_np(nfc(basis.doflocs[:,fx].T))*U0; xb[fy]=0
Dd=np.unique(np.concatenate([bo.all(["u^1"]),bo.all(["u^2"]),ri.all(["u^1"]),fx,fy]))
Uf=solve(*condense(Kf,Ff,D=Dd,x=xb))
ux_fem=Uf[basis.nodal_dofs[0]]; uy_fem=Uf[basis.nodal_dofs[1]]
u_fem_vec=np.column_stack([ux_fem,uy_fem]).ravel()
print("FEM listo.", flush=True)

device=torch.device("cpu")
Lx,Ly=300*km,100*km; Lref,Uref=Lx,U0; Sref=E*Uref/Lref; Rref=Sref/Lref
poly=Path(np.array([A,B,C,D])); nodes=np.column_stack([mesh.p[0],mesh.p[1]]).astype(np.float32)
def s_int(n):
    lo=np.array([A,B,C,D]).min(0);hi=np.array([A,B,C,D]).max(0);out=[]
    while len(out)<n:
        cnd=np.column_stack([np.random.uniform(lo[0],hi[0],n),np.random.uniform(lo[1],hi[1],n)])
        out.extend(cnd[poly.contains_points(cnd)].tolist())
    return np.array(out[:n],dtype=np.float32)
def s_seg(p0,p1,n):
    t=np.random.rand(n,1).astype(np.float32); return ((1-t)*p0+t*p1).astype(np.float32)
def tt(p): return torch.tensor(p,dtype=torch.float32,device=device)
def nxy(xy): return torch.cat([xy[:,0:1]/Lx,xy[:,1:2]/Ly],1)
def fct(xy):
    a=tt(fault_start).view(1,2);b=tt(fault_end).view(1,2);ab=b-a
    return torch.clamp(torch.sum((xy-a)*ab,1,keepdim=True)/torch.sum(ab*ab),0,1)
def phit(s,c=.55,w=.22):
    p=torch.exp(-.5*((s-c)/w)**2)*torch.sin(torch.pi*s);m=p.max()
    return torch.where(m>0,p/m,p)
class PINN(nn.Module):
    def __init__(s,h=64,L=5):
        super().__init__();ly=[nn.Linear(2,h),nn.Tanh()]
        for _ in range(L-1): ly+=[nn.Linear(h,h),nn.Tanh()]
        ly+=[nn.Linear(h,2)];s.net=nn.Sequential(*ly)
    def forward(s,x): return s.net(x)

def train(w_fault, w_base, n_epochs=2000, n_int=2000, n_bnd=600, seed=1234):
    torch.manual_seed(seed); np.random.seed(seed)
    model=PINN().to(device); opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    W={"pde":1.,"bottom":w_base,"right":5.,"fault":w_fault,"surface":1.}
    def disp(xy): return Uref*model(nxy(xy))
    def dg(y,x): return torch.autograd.grad(y,x,torch.ones_like(y),create_graph=True)[0]
    def ss(xy):
        xy.requires_grad_(True);u=disp(xy);gx=dg(u[:,0:1],xy);gy=dg(u[:,1:2],xy)
        exx=gx[:,0:1];eyy=gy[:,1:2];exy=0.5*(gx[:,1:2]+gy[:,0:1]);tr=exx+eyy
        return u,lam*tr+2*mu*exx,lam*tr+2*mu*eyy,2*mu*exy
    def rez(xy):
        xy.requires_grad_(True);_,sxx,syy,sxy=ss(xy)
        gxx=dg(sxx,xy);gyy=dg(syy,xy);gxy=dg(sxy,xy)
        return gxx[:,0:1]+gxy[:,1:2],gxy[:,0:1]+gyy[:,1:2]
    for ep in range(n_epochs):
        opt.zero_grad()
        xy=tt(s_int(n_int));rx,ry=rez(xy)
        l_pde=torch.mean((rx/Rref)**2+(ry/Rref)**2)
        ub=disp(tt(s_seg(C,D,n_bnd)));l_bot=torch.mean((ub[:,0:1]/Uref)**2)+torch.mean((ub[:,1:2]/Uref)**2)
        urr=disp(tt(s_seg(B,C,n_bnd)));l_rig=torch.mean((urr[:,0:1]/Uref)**2)
        xf=tt(s_seg(D,A,n_bnd));uf=disp(xf);tgt=phit(fct(xf))*U0
        l_fau=torch.mean(((uf[:,0:1]-tgt)/Uref)**2)+torch.mean((uf[:,1:2]/Uref)**2)
        xs=tt(s_seg(A,B,n_bnd));_,_,syy_s,sxy_s=ss(xs)
        l_sur=torch.mean((sxy_s/Sref)**2)+torch.mean((syy_s/Sref)**2)
        loss=(W["pde"]*l_pde+W["bottom"]*l_bot+W["right"]*l_rig+W["fault"]*l_fau+W["surface"]*l_sur)
        loss.backward();opt.step()
    model.eval()
    with torch.no_grad(): up=disp(tt(nodes)).cpu().numpy()
    return float(np.linalg.norm(np.column_stack([up[:,0],up[:,1]]).ravel()-u_fem_vec)/np.linalg.norm(u_fem_vec))

interfaz_vals = [5, 10, 20, 40, 80]
base_vals     = [5, 10, 20, 40]
M = np.zeros((len(base_vals), len(interfaz_vals)))
t0=time.time()
for i,wb in enumerate(base_vals):
    for j,wf in enumerate(interfaz_vals):
        e = train(wf, wb)
        M[i,j] = e*100
        print(f"  interfaz={wf:>3} base={wb:>3} -> err={e*100:6.2f} %   ({time.time()-t0:.0f}s)", flush=True)

np.savez("experimento_pesos_grid.npz", M=M, interfaz=interfaz_vals, base=base_vals)

bi, bj = np.unravel_index(np.argmin(M), M.shape)
best_base, best_interfaz, best_err = base_vals[bi], interfaz_vals[bj], M[bi,bj]
print(f"\n==> MEJOR: interfaz={best_interfaz}, base={best_base}  (err={best_err:.2f} %)", flush=True)

# ---- heatmap ----
fig, ax = plt.subplots(figsize=(7.5, 5.2))
im = ax.imshow(M, cmap="viridis_r", aspect="auto", origin="lower")
ax.set_xticks(range(len(interfaz_vals))); ax.set_xticklabels(interfaz_vals)
ax.set_yticks(range(len(base_vals))); ax.set_yticklabels(base_vals)
ax.set_xlabel(r"peso de la interfaz  $w_{\rm interfaz}$")
ax.set_ylabel(r"peso de la base  $w_{\rm base}$")
for i in range(len(base_vals)):
    for j in range(len(interfaz_vals)):
        ax.text(j, i, f"{M[i,j]:.1f}", ha="center", va="center",
                color="white" if M[i,j] > M.min()+(M.max()-M.min())*0.5 else "black", fontsize=10)
ax.scatter([bj],[bi], marker="*", s=420, edgecolor="red", facecolor="none", linewidths=2.2, zorder=5)
cb = fig.colorbar(im, ax=ax); cb.set_label("error rel. L2 vs FEM [%]")
ax.set_title(f"Grid de pesos del loss  (mejor: interfaz={best_interfaz}, base={best_base})", fontweight="bold")
plt.tight_layout()
plt.savefig("experimento_pesos_grid.png", dpi=150, bbox_inches="tight")
print("Guardado: experimento_pesos_grid.png y experimento_pesos_grid.npz", flush=True)
