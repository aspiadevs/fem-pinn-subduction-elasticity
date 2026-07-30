"""
graficar.py — Consolida resultados_eficiencia.csv y genera figuras de eficiencia.

Salidas:
  - resumen_eficiencia.csv   (media +- std por metodo/dispositivo)
  - fig_tiempo.png           (barras: tiempo por metodo, TODOS)
  - fig_energia.png          (barras: energia, SOLO GPU via NVML)
  - fig_potencia.png         (barras: potencia media J/s, SOLO GPU)
  - fig_speedup_pinn.png     (speedup PINN GPU vs CPU)

IMPORTANTE — la energia se reporta SOLO para las corridas en GPU (NVML), que es
una medicion aislada y estable (+-1 %). La energia de CPU via RAPL se descarta de
los resultados porque es del PACKAGE/socket completo en un nodo COMPARTIDO: dio
+-80 % de varianza con tiempos estables, o sea que no mide el metodo sino la carga
del nodo. Los valores RAPL crudos siguen en raw_data/ para trazabilidad.

Uso: python graficar.py [resultados_eficiencia.csv]
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV = sys.argv[1] if len(sys.argv) > 1 else "resultados_eficiencia.csv"


def merge_parts():
    """Fusiona los res_*.csv por-job en resultados_eficiencia.csv."""
    import glob
    parts = sorted(glob.glob("res_*.csv"))
    if not parts:
        return
    dfs = [pd.read_csv(p) for p in parts if pd.read_csv(p).shape[0] > 0]
    if dfs:
        full = pd.concat(dfs, ignore_index=True)
        # dedup defensivo: una fila por (metodo, dispositivo, rep)
        full = full.drop_duplicates(subset=["method", "device_label", "rep"],
                                    keep="last").reset_index(drop=True)
        # la energia de CPU (RAPL) se excluye de los resultados consolidados
        full = full.drop(columns=["cpu_energy_J", "cpu_power_W"], errors="ignore")
        full.to_csv(CSV, index=False)
        print(f"merge: {len(parts)} archivos -> {CSV} ({len(full)} filas, "
              f"energia solo GPU/NVML)")


def load():
    import os
    if not os.path.exists(CSV):
        merge_parts()
    df = pd.read_csv(CSV)
    df["key"] = df["method"] + " (" + df["device_label"].astype(str) + ")"
    # energia SOLO de GPU (NVML). Las corridas en CPU quedan sin energia a proposito.
    df["energy_J"] = df["gpu_energy_J"]
    df["energy_src"] = np.where(df["gpu_energy_J"].notna(), "GPU-NVML", "no medida")
    return df


def resumen(df):
    df = df.copy()
    df["ms_per_epoch"] = 1000.0 * df["time_s"] / df["epochs"].where(df["epochs"] > 0)
    g = df.groupby(["key", "energy_src"], dropna=False)
    agg = g.agg(
        time_mean=("time_s", "mean"), time_std=("time_s", "std"),
        epochs=("epochs", "mean"), ms_per_epoch=("ms_per_epoch", "mean"),
        gpu_energy_mean=("energy_J", "mean"), gpu_energy_std=("energy_J", "std"),
        gpu_power_mean=("gpu_power_mean_W", "mean"),
        ram_mean=("ram_peak_MB", "mean"), gpu_mem_mean=("gpu_mem_peak_MB", "mean"),
        gpu_util_mean=("gpu_util_mean", "mean"), cpu_util_mean=("cpu_util_mean", "mean"),
        err_ux=("err_ux", "mean"), err_uy=("err_uy", "mean"),
        n=("time_s", "count"),
    ).reset_index()
    agg.to_csv("resumen_eficiencia.csv", index=False)
    return agg


def barra(df, col, err, titulo, ylabel, fname, logy=False):
    s = df.groupby("key")[col]
    mean = s.mean(); std = s.std().fillna(0)
    order = mean.sort_values().index
    mean = mean[order]; std = std[order]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(range(len(mean)), mean.values, yerr=std.values, capsize=4,
                  color=plt.cm.viridis(np.linspace(0.15, 0.85, len(mean))))
    ax.set_xticks(range(len(mean)))
    ax.set_xticklabels(mean.index, rotation=20, ha="right")
    ax.set_ylabel(ylabel); ax.set_title(titulo)
    if logy:
        ax.set_yscale("log")
    for b, v in zip(bars, mean.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3g}",
                ha="center", va="bottom", fontsize=8)
    ax.grid(axis="y", ls=":", alpha=0.5)
    fig.tight_layout(); fig.savefig(fname, dpi=140); plt.close(fig)
    print("guardado", fname)


def fig_inferencia(df):
    """Compara el tiempo de PRODUCIR EL CAMPO: solve del FEM vs inferencia del PINN.

    Es la comparacion justa del problema directo (usar el modelo ya construido),
    separada del costo de entrenar la PINN.
    """
    fem = df[df["method"].isin(["fem-fenicsx", "fem-skfem"])].copy()
    inf = df[df["method"] == "pinn-infer"].copy()
    if inf.empty:
        return
    fem["lab"] = fem["method"].str.replace("fem-", "FEM\n") + "\n(CPU)"
    inf["lab"] = "PINN infer\n(" + inf["device_label"].astype(str) + ")"
    both = pd.concat([fem[["lab", "time_s"]], inf[["lab", "time_s"]]])
    s = both.groupby("lab")["time_s"]
    mean = s.mean() * 1e6  # microsegundos
    std = (s.std().fillna(0)) * 1e6
    order = mean.sort_values().index
    mean = mean[order]; std = std[order]
    colors = ["#c0504d" if "FEM" in k else "#4a7ab5" for k in mean.index]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(range(len(mean)), mean.values, yerr=std.values, capsize=4, color=colors)
    ax.set_xticks(range(len(mean))); ax.set_xticklabels(mean.index, fontsize=9)
    ax.set_ylabel("tiempo [µs]  (log)"); ax.set_yscale("log")
    ax.set_title("Costo de producir el campo: solve FEM vs inferencia PINN")
    for b, v in zip(bars, mean.values):
        txt = f"{v:.0f} µs" if v >= 1 else f"{v*1000:.0f} ns"
        ax.text(b.get_x() + b.get_width() / 2, v, txt, ha="center", va="bottom", fontsize=8)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#c0504d", label="FEM (solve)"),
                       Patch(color="#4a7ab5", label="PINN (inferencia)")])
    ax.grid(axis="y", ls=":", alpha=0.5)
    fig.tight_layout(); fig.savefig("fig_inferencia_vs_fem.png", dpi=140); plt.close(fig)
    print("guardado fig_inferencia_vs_fem.png")
    print("\n== Producir el campo: FEM solve vs PINN inferencia (media) ==")
    for k in mean.index:
        print(f"{k.replace(chr(10),' ')}: {mean[k]:.1f} us")


def fig_potencia(df):
    """Potencia media = Joules / segundo. Solo GPU (es donde hay energia medida).

    Se calcula como energia_integrada / tiempo por repeticion, y se contrasta con la
    media de las muestras de potencia de NVML: ambas deben coincidir (validacion
    cruzada de la integracion).
    """
    g = df[df["gpu_energy_J"].notna()].copy()
    if g.empty:
        print("sin corridas GPU, no hay figura de potencia")
        return
    g["power_JS"] = g["gpu_energy_J"] / g["time_s"]
    s = g.groupby("key")["power_JS"]
    mean = s.mean(); std = s.std().fillna(0)
    nvml = g.groupby("key")["gpu_power_mean_W"].mean()
    order = mean.sort_values().index
    mean = mean[order]; std = std[order]; nvml = nvml[order]

    x = np.arange(len(mean)); w = 0.38
    fig, ax = plt.subplots(figsize=(8, 5))
    b1 = ax.bar(x - w / 2, mean.values, w, yerr=std.values, capsize=4,
                label="energía / tiempo  (J/s)", color="#3b6ea5")
    b2 = ax.bar(x + w / 2, nvml.values, w, label="media muestras NVML (W)",
                color="#8fbf6f")
    ax.set_xticks(x); ax.set_xticklabels(mean.index, rotation=20, ha="right")
    ax.set_ylabel("potencia media [W = J/s]")
    ax.set_title("Potencia media de la PINN por GPU  (J/s)")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                    f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8)
    ax.legend(); ax.grid(axis="y", ls=":", alpha=0.5)
    fig.tight_layout(); fig.savefig("fig_potencia.png", dpi=140); plt.close(fig)
    print("guardado fig_potencia.png")
    print("\n== Potencia media (J/s) ==")
    for k in mean.index:
        print(f"{k}: {mean[k]:.1f} W (energia/tiempo)   {nvml[k]:.1f} W (NVML)")


def speedup_pinn(df):
    p = df[df["method"] == "pinn"]
    if p.empty:
        return
    cpu = p[p["device_label"] == "CPU"]
    if cpu.empty:
        print("sin PINN-CPU, no hay speedup")
        return
    t_cpu = cpu["time_s"].mean()
    gpus = [g for g in p["device_label"].unique() if g != "CPU"]
    rows = []
    for g in gpus:
        sub = p[p["device_label"] == g]
        t_g = sub["time_s"].mean(); e_g = sub["gpu_energy_J"].mean()
        rows.append((g, t_cpu / t_g if t_g else np.nan, t_g, e_g))
    if not rows:
        return
    labels = [r[0] for r in rows]
    speed = [r[1] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, speed, color=plt.cm.plasma(np.linspace(0.2, 0.8, len(labels))))
    ax.axhline(1.0, color="k", ls="--", lw=1, label="CPU (=1x)")
    ax.set_ylabel("Speedup  t_CPU / t_GPU")
    ax.set_title(f"Speedup PINN GPU vs CPU  (t_CPU={t_cpu:.1f}s)")
    for b, v in zip(bars, speed):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}x",
                ha="center", va="bottom")
    ax.legend(); ax.grid(axis="y", ls=":", alpha=0.5)
    fig.tight_layout(); fig.savefig("fig_speedup_pinn.png", dpi=140); plt.close(fig)
    print("guardado fig_speedup_pinn.png")
    # tiempo por epoca (speedup justo: el early-stop da distinto n de epocas por device)
    ep_cpu = cpu["epochs"].mean(); mspe_cpu = 1000 * t_cpu / ep_cpu
    print("\n== PINN GPU vs CPU ==")
    print(f"CPU: t={t_cpu:.1f}s epochs={ep_cpu:.0f} ({mspe_cpu:.1f} ms/ep)  "
          f"energia: no medida (RAPL descartado)")
    for g, sp, tg, eg in rows:
        sub = p[p["device_label"] == g]
        ep_g = sub["epochs"].mean(); mspe_g = 1000 * tg / ep_g
        print(f"{g}: t={tg:.2f}s epochs={ep_g:.0f} ({mspe_g:.1f} ms/ep)  "
              f"speedup_wall={sp:.1f}x  speedup_por_epoca={mspe_cpu / mspe_g:.1f}x  "
              f"E_gpu(NVML)={eg:.0f} J")


if __name__ == "__main__":
    df = load()
    print(resumen(df).to_string(index=False))
    # fig_tiempo: solve FEM + entrenamiento PINN (la inferencia va en su propia figura)
    df_train = df[df["method"] != "pinn-infer"]
    barra(df_train, "time_s", None,
          "Tiempo por metodo: solve FEM y entrenamiento PINN (extremo a extremo)",
          "tiempo [s]", "fig_tiempo.png", logy=True)
    # energia: SOLO corridas en GPU (NVML). La de CPU (RAPL) no es fiable.
    gpu_only = df[df["gpu_energy_J"].notna()]
    if not gpu_only.empty:
        barra(gpu_only, "energy_J", None,
              "Energia de la PINN por GPU  (NVML, integrando potencia)",
              "energia [J]", "fig_energia.png", logy=False)
    fig_potencia(df)
    fig_inferencia(df)
    speedup_pinn(df)
