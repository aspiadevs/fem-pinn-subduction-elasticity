"""
benchmark.py — Corre una implementacion (FEM-skfem o PINN) instrumentada de
extremo a extremo y agrega una fila a resultados_eficiencia.csv.

(El FEM-FEniCSx se mide desde fenics_subduccion.py, en el contenedor de dolfinx,
 pero escribe en el MISMO CSV con el mismo esquema -> ver medicion.append_result.)

Ejemplos:
    python benchmark.py --method fem-skfem --device cpu --reps 10
    python benchmark.py --method pinn --device cpu --reps 10
    python benchmark.py --method pinn --device cuda --gpu-label L40 --reps 10
"""
import argparse
import time
import datetime as dt

import modelo
from medicion import Monitor, append_result, rapl_available

CSV = "resultados_eficiencia.csv"


def gpu_name(device):
    if device == "cpu":
        return ""
    try:
        import torch
        return torch.cuda.get_device_name(0)
    except Exception:
        return ""


def run_fem_skfem(rep, device_label):
    """Mide FEM scikit-fem (ensamblaje + solve) en CPU."""
    mesh = modelo.build_mesh()  # el mallado no se cronometra (I/O de Gmsh)
    with Monitor(device="cpu") as m:
        fem = modelo.solve_fem_skfem(mesh)
    r = m.result
    return dict(method="fem-skfem", library="scikit-fem",
                device_label=device_label, gpu_name="", rep=rep,
                time_s=r["time_s"], cpu_energy_J=r["cpu_energy_J"],
                cpu_power_W=r["cpu_power_mean_W"],
                gpu_energy_J="", gpu_power_mean_W="", gpu_power_max_W="",
                ram_peak_MB=r["ram_peak_MB"], gpu_mem_peak_MB="",
                cpu_util_mean=r["cpu_util_mean"], cpu_util_max=r["cpu_util_max"],
                gpu_util_mean="", gpu_util_max="",
                n_dofs=fem["n_dofs"], umax_cm=round(fem["umax_cm"], 4),
                err_ux="", err_uy="", err_vec="", epochs="",
                n_samples=r["n_samples"]), fem


def get_trained_model(model_path, fem, device):
    """Carga el PINN entrenado desde `model_path`; si no existe, lo entrena UNA vez
    (semilla 1234) y lo guarda. El mismo archivo se reutiliza para medir inferencia
    en todos los dispositivos -> pesos identicos, comparacion justa."""
    import os
    if os.path.exists(model_path):
        print(f"[infer] cargando modelo entrenado: {model_path}")
        return modelo.load_pinn(model_path, device=device)
    print(f"[infer] {model_path} no existe -> entrenando una vez y guardando...")
    out = modelo.train_pinn(fem, device=device)
    modelo.save_pinn(out["model"], model_path)
    print(f"[infer] modelo guardado (err_ux={out['err_ux']:.2f}% "
          f"epochs={out['epochs']}) -> {model_path}")
    return modelo.load_pinn(model_path, device=device)


def run_pinn_infer(device, device_label, fem, model_path, reps, inner):
    """Mide SOLO la inferencia del PINN (forward en los nodos) en `device`."""
    model = get_trained_model(model_path, fem, device)
    # validacion: el campo inferido debe seguir dando |u|max ~ 6 cm
    up = modelo.pinn_infer_field(model, fem["nodes"], device=device)
    umax = float((up[:, 0] ** 2 + up[:, 1] ** 2).max() ** 0.5 / 0.01)
    times = modelo.time_pinn_inference(model, fem["nodes"], device=device,
                                       reps=reps, inner=inner)
    rows = []
    for i, t in enumerate(times, 1):
        rows.append(dict(method="pinn-infer", library="pytorch",
                         device_label=device_label, gpu_name=gpu_name(device),
                         rep=i, time_s=t,
                         cpu_energy_J="", cpu_power_W="",
                         gpu_energy_J="", gpu_power_mean_W="", gpu_power_max_W="",
                         ram_peak_MB="", gpu_mem_peak_MB="",
                         cpu_util_mean="", cpu_util_max="",
                         gpu_util_mean="", gpu_util_max="",
                         n_dofs=len(fem["nodes"]) * 2, umax_cm=round(umax, 4),
                         err_ux="", err_uy="", err_vec="", epochs="",
                         n_samples=""))
    return rows, umax


def run_pinn(rep, device, device_label, fem):
    """Mide el entrenamiento completo de la PINN en `device`."""
    with Monitor(device=device) as m:
        out = modelo.train_pinn(fem, device=device)
    r = m.result
    return dict(method="pinn", library="pytorch",
                device_label=device_label, gpu_name=gpu_name(device), rep=rep,
                time_s=r["time_s"], cpu_energy_J=r["cpu_energy_J"],
                cpu_power_W=r["cpu_power_mean_W"],
                gpu_energy_J=r["gpu_energy_J"], gpu_power_mean_W=r["gpu_power_mean_W"],
                gpu_power_max_W=r["gpu_power_max_W"],
                ram_peak_MB=r["ram_peak_MB"], gpu_mem_peak_MB=r["gpu_mem_peak_MB"],
                cpu_util_mean=r["cpu_util_mean"], cpu_util_max=r["cpu_util_max"],
                gpu_util_mean=r["gpu_util_mean"], gpu_util_max=r["gpu_util_max"],
                n_dofs="", umax_cm="",
                err_ux=round(out["err_ux"], 3), err_uy=round(out["err_uy"], 3),
                err_vec=round(out["err_vec"], 3), epochs=out["epochs"],
                n_samples=r["n_samples"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True,
                    choices=["fem-skfem", "pinn", "pinn-infer"])
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--gpu-label", default=None,
                    help="Etiqueta de la GPU/CPU para el CSV (p.ej. L40, A100, RTXPRO, CPU)")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--csv", default=CSV)
    ap.add_argument("--model-path", default="pinn_trained.pt",
                    help="pesos del PINN entrenado para pinn-infer (se crea si falta)")
    ap.add_argument("--inner", type=int, default=200,
                    help="pinn-infer: nº de forwards promediados por medición")
    args = ap.parse_args()

    device_label = args.gpu_label or (args.device.upper())
    print(f"[benchmark] method={args.method} device={args.device} "
          f"label={device_label} reps={args.reps}")
    print(f"[benchmark] energia: solo GPU via NVML "
          f"(RAPL detectado={rapl_available()}, no se reporta)")

    # FEM de referencia (una vez): la PINN necesita el campo FEM para el error,
    # y sirve de validacion fisica (|u|max ~ 6 cm).
    fem = modelo.solve_fem_skfem()
    print(f"[validacion FEM] DOFs={fem['n_dofs']}  |u|max={fem['umax_cm']:.3f} cm "
          f"(esperado ~6 cm)")
    assert 5.0 < fem["umax_cm"] < 7.0, "FEM fuera de rango esperado (~6 cm)"

    # ---- inferencia del PINN: mide solo el forward, N mediciones de una vez ----
    if args.method == "pinn-infer":
        rows, umax = run_pinn_infer(args.device, device_label, fem,
                                    args.model_path, args.reps, args.inner)
        ts = dt.datetime.now().isoformat(timespec="seconds")
        tt = [r["time_s"] for r in rows]
        for r in rows:
            r["timestamp"] = ts
            append_result(args.csv, r)
        import statistics
        med = statistics.median(tt)
        sd = statistics.pstdev(tt)
        print(f"[infer] {device_label}: t_infer={med*1e6:.1f} us "
              f"(±{sd*1e6:.1f})  |u|max={umax:.3f} cm  ({args.reps} mediciones "
              f"x {args.inner} forwards)")
        print(f"[benchmark] listo -> {args.csv}")
        return

    for rep in range(1, args.reps + 1):
        t0 = time.perf_counter()
        if args.method == "fem-skfem":
            row, _ = run_fem_skfem(rep, device_label)
        else:
            row = run_pinn(rep, args.device, device_label, fem)
        row["timestamp"] = dt.datetime.now().isoformat(timespec="seconds")
        append_result(args.csv, row)
        extra = ""
        if args.method == "pinn":
            extra = (f"  err_ux={row['err_ux']}% err_uy={row['err_uy']}% "
                     f"epochs={row['epochs']}")
        eg = row["gpu_energy_J"]
        eg_s = f"{eg:.0f} J" if isinstance(eg, (int, float)) else "n/a (CPU)"
        print(f"  rep {rep:2d}/{args.reps}  t={row['time_s']:.4f} s  "
              f"E_gpu={eg_s}{extra}  ({time.perf_counter() - t0:.1f}s)", flush=True)

    print(f"[benchmark] listo -> {args.csv}")


if __name__ == "__main__":
    main()
