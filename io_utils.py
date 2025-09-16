import csv
import os
import shutil
import time
from typing import Iterable, List, Dict
from dataclasses import dataclass
import logging

# ==========
# Logging
# ==========
def setup_logging(log_dir: str) -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "log.txt")

    logger = logging.getLogger("organizador-faces")
    logger.setLevel(logging.INFO)
    # evita duplicar handlers ao rodar várias vezes
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    ch.setLevel(logging.INFO)
    logger.addHandler(ch)

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    fh.setLevel(logging.INFO)
    logger.addHandler(fh)

    return logger

# ==========
# FS helpers
# ==========
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def unique_copy(src: str, dst_dir: str) -> str:
    """
    Copia src para dst_dir preservando metadados (copy2) sem sobrescrever.
    Se o nome existir, acrescenta _1, _2, ...
    Retorna caminho final.
    """
    ensure_dir(dst_dir)
    base = os.path.basename(src)
    name, ext = os.path.splitext(base)
    candidate = os.path.join(dst_dir, base)
    i = 1
    while os.path.exists(candidate):
        candidate = os.path.join(dst_dir, f"{name}_{i}{ext}")
        i += 1
    shutil.copy2(src, candidate)  # preserva metadados básicos
    return candidate

# ==========
# CSV
# ==========
CSV_HEADER = [
    "arquivo_registro",
    "pessoas_detectadas",
    "pasta_destino",
    "similaridade_max",
    "faces_encontradas",
    "status"
]

def write_csv(csv_path: str, rows: Iterable[Dict]):
    ensure_dir(os.path.dirname(csv_path))
    write_header = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
        if write_header:
            writer.writeheader()
        for r in rows:
            writer.writerow(r)
