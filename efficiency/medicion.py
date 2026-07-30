"""
medicion.py — Monitor de eficiencia de extremo a extremo (tiempo / energia / RAM / util).

Uso:
    with Monitor(device="cuda", gpu_index=0) as m:
        ... codigo a medir ...
    print(m.result)   # dict con tiempo, energia, potencia, RAM, util

Energia:
  - GPU: NVML (nvmlDeviceGetPowerUsage, mW) muestreado cada `interval` s e
    integrado en el tiempo (regla del trapecio) -> Joules.
  - CPU: RAPL (/sys/class/powercap/intel-rapl:*/energy_uj) delta total. Es
    energia del PACKAGE completo (socket), NO del proceso: en un nodo compartido
    incluye la carga de otros usuarios. Se reporta como contexto, no como
    consumo aislado (ver README_EFICIENCIA.md).

Todo es robusto: si NVML o RAPL no estan disponibles, se reporta None y se sigue.
"""
import time
import glob
import os
import csv
import threading

# Esquema unico de resultados_eficiencia.csv (compartido por benchmark.py y
# fenics_subduccion.py, que corren en contenedores distintos).
CSV_FIELDS = [
    "method", "library", "device_label", "gpu_name", "rep",
    "time_s", "cpu_energy_J", "cpu_power_W",
    "gpu_energy_J", "gpu_power_mean_W", "gpu_power_max_W",
    "ram_peak_MB", "gpu_mem_peak_MB",
    "cpu_util_mean", "cpu_util_max", "gpu_util_mean", "gpu_util_max",
    "n_dofs", "umax_cm", "err_ux", "err_uy", "err_vec", "epochs",
    "n_samples", "timestamp",
]


def append_result(csv_path, row):
    """Agrega una fila (dict) a resultados_eficiencia.csv, creando cabecera si falta."""
    exists = os.path.exists(csv_path)
    full = {k: row.get(k, "") for k in CSV_FIELDS}
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if not exists:
            w.writeheader()
        w.writerow(full)


# ------------------------------------------------------------------ RAPL (CPU)
def _rapl_zones():
    """Lista de (path, name, max_uj) de los packages RAPL legibles."""
    zones = []
    for p in sorted(glob.glob("/sys/class/powercap/intel-rapl:*/")):
        # solo packages de primer nivel (intel-rapl:N), no subzonas (intel-rapl:N:M)
        base = os.path.basename(p.rstrip("/"))
        if base.count(":") != 1:
            continue
        try:
            name = open(os.path.join(p, "name")).read().strip()
            open(os.path.join(p, "energy_uj")).read()  # test de lectura
            mx = int(open(os.path.join(p, "max_energy_range_uj")).read())
            zones.append((p, name, mx))
        except Exception:
            pass
    return zones


def _rapl_read(zones):
    """Energia total [uJ] de todos los packages (suma)."""
    tot = 0
    for p, _, _ in zones:
        tot += int(open(os.path.join(p, "energy_uj")).read())
    return tot


def rapl_available():
    return len(_rapl_zones()) > 0


# ------------------------------------------------------------------ NVML (GPU)
def _nvml_handle(gpu_index=0):
    import pynvml
    pynvml.nvmlInit()
    return pynvml, pynvml.nvmlDeviceGetHandleByIndex(gpu_index)


class Monitor:
    """Context manager que muestrea potencia GPU / CPU% / RAM / util en un hilo."""

    def __init__(self, device="cpu", gpu_index=0, interval=0.05):
        self.device = device
        self.gpu_index = gpu_index
        self.interval = interval
        self.result = {}
        self._stop = threading.Event()
        self._thread = None
        # samples
        self._t = []
        self._gpu_pw = []      # W
        self._gpu_util = []    # %
        self._cpu_util = []    # %
        self._ram = []         # MB (RSS del arbol de procesos)

    # -------------------------------------------------------------- sampling
    def _sample_loop(self):
        try:
            import psutil
            proc = psutil.Process()
            proc.cpu_percent(None)  # primer llamado inicializa
        except Exception:
            psutil = None
            proc = None
        nvml = handle = None
        if self.device != "cpu":
            try:
                nvml, handle = _nvml_handle(self.gpu_index)
            except Exception:
                nvml = handle = None
        t0 = time.perf_counter()
        while not self._stop.is_set():
            now = time.perf_counter() - t0
            self._t.append(now)
            if handle is not None:
                try:
                    self._gpu_pw.append(nvml.nvmlDeviceGetPowerUsage(handle) / 1000.0)
                    self._gpu_util.append(nvml.nvmlDeviceGetUtilizationRates(handle).gpu)
                except Exception:
                    pass
            if proc is not None:
                try:
                    self._cpu_util.append(psutil.cpu_percent(None))
                    rss = proc.memory_info().rss
                    for ch in proc.children(recursive=True):
                        try:
                            rss += ch.memory_info().rss
                        except Exception:
                            pass
                    self._ram.append(rss / 1e6)
                except Exception:
                    pass
            self._stop.wait(self.interval)

    # -------------------------------------------------------------- context
    def __enter__(self):
        self._zones = _rapl_zones()
        self._rapl0 = _rapl_read(self._zones) if self._zones else None
        self._rapl_max = sum(z[2] for z in self._zones) if self._zones else None
        # reset pico memoria GPU
        if self.device != "cpu":
            try:
                import torch
                torch.cuda.reset_peak_memory_stats(self.gpu_index)
            except Exception:
                pass
        self._t0 = time.perf_counter()
        self._stop.clear()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        # sincronizar GPU antes de tomar el tiempo final
        if self.device != "cpu":
            try:
                import torch
                torch.cuda.synchronize()
            except Exception:
                pass
        elapsed = time.perf_counter() - self._t0
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)

        r = {"device": self.device, "time_s": elapsed}

        # --- energia GPU (integral de potencia) ---
        if len(self._gpu_pw) >= 2:
            e = 0.0
            for i in range(1, len(self._gpu_pw)):
                dt = self._t[i] - self._t[i - 1]
                e += 0.5 * (self._gpu_pw[i] + self._gpu_pw[i - 1]) * dt
            r["gpu_energy_J"] = e
            r["gpu_power_mean_W"] = sum(self._gpu_pw) / len(self._gpu_pw)
            r["gpu_power_max_W"] = max(self._gpu_pw)
        else:
            r["gpu_energy_J"] = None
            r["gpu_power_mean_W"] = None
            r["gpu_power_max_W"] = None

        # --- energia CPU (RAPL delta, package-level) ---
        if self._rapl0 is not None:
            rapl1 = _rapl_read(self._zones)
            d = rapl1 - self._rapl0
            if d < 0:  # wrap-around del contador
                d += self._rapl_max
            r["cpu_energy_J"] = d / 1e6
            r["cpu_power_mean_W"] = (d / 1e6) / elapsed if elapsed > 0 else None
            r["cpu_energy_note"] = "RAPL package-level (socket completo) - NO se reporta"
        else:
            r["cpu_energy_J"] = None
            r["cpu_power_mean_W"] = None
            r["cpu_energy_note"] = "RAPL no accesible"

        # --- utilizacion ---
        r["gpu_util_mean"] = (sum(self._gpu_util) / len(self._gpu_util)) if self._gpu_util else None
        r["gpu_util_max"] = max(self._gpu_util) if self._gpu_util else None
        r["cpu_util_mean"] = (sum(self._cpu_util) / len(self._cpu_util)) if self._cpu_util else None
        r["cpu_util_max"] = max(self._cpu_util) if self._cpu_util else None

        # --- RAM ---
        r["ram_peak_MB"] = max(self._ram) if self._ram else None
        try:
            import resource
            r["ram_maxrss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        except Exception:
            r["ram_maxrss_MB"] = None

        # --- GPU mem pico ---
        if self.device != "cpu":
            try:
                import torch
                r["gpu_mem_peak_MB"] = torch.cuda.max_memory_allocated(self.gpu_index) / 1e6
            except Exception:
                r["gpu_mem_peak_MB"] = None
        else:
            r["gpu_mem_peak_MB"] = None

        r["n_samples"] = len(self._t)
        self.result = r
        return False


if __name__ == "__main__":
    print("RAPL disponible:", rapl_available())
    with Monitor(device="cpu") as m:
        x = 0
        t0 = time.time()
        while time.time() - t0 < 2:
            x += 1
    for k, v in m.result.items():
        print(f"  {k}: {v}")
