"""Description de la machine de mesure et mesure du débit d'un produit matriciel.

cpu_probe mesure le débit (GFLOP/s) d'un produit de deux matrices 1024 x 1024 en float32
(NumPy), avant et après les mesures de latence : une baisse entre les deux signale un
ralentissement du processeur (bridage thermique ou mode économie d'énergie) pendant la mesure.
La fréquence courante lue par psutil est aussi notée. Sous Windows, elle reste à la
fréquence nominale (2200 MHz sur la machine de mesure) même quand le débit du produit
matriciel est divisé par 8 : seul le débit signale le ralentissement.
"""

from __future__ import annotations

import datetime as dt
import os
import platform
import sys
import time

import numpy as np
import onnxruntime as ort
import PIL

try:
    import psutil
except ImportError:  # psutil est facultatif
    psutil = None


def cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    return platform.processor() or "inconnu"


def os_name() -> str:
    """Nom du système ; platform.platform() nomme Windows 11 « Windows-10 » (build >= 22000 = Windows 11)."""
    if sys.platform == "win32":
        build = int(platform.version().split(".")[-1])
        return f"Windows {11 if build >= 22000 else platform.release()} (build {build})"
    return platform.platform()


def cpu_probe(size: int = 1024, repeats: int = 20) -> dict:
    """Débit d'un produit matriciel float32 size x size (threads BLAS par défaut de NumPy)."""
    rng = np.random.default_rng(0)
    a = rng.random((size, size), dtype=np.float32)
    b = rng.random((size, size), dtype=np.float32)
    for _ in range(3):
        a @ b
    t0 = time.perf_counter()
    for _ in range(repeats):
        a @ b
    seconds = (time.perf_counter() - t0) / repeats
    out = {"matmul_gflops": round(2 * size**3 / seconds / 1e9, 1)}
    if psutil is not None and psutil.cpu_freq() is not None:
        out["cpu_freq_current_mhz"] = round(psutil.cpu_freq().current)
        out["cpu_freq_max_mhz"] = round(psutil.cpu_freq().max)
    return out


def machine_info() -> dict:
    return {
        "timestamp": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "cpu": cpu_name(),
        "physical_cores": psutil.cpu_count(logical=False) if psutil else None,
        "logical_processors": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1) if psutil else None,
        "os": os_name(),
        "python": platform.python_version(),
        "onnxruntime": ort.__version__,
        "numpy": np.__version__,
        "pillow": PIL.__version__,
    }
