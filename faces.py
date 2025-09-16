import numpy as np
import random
import os
from typing import Dict, List, Tuple, Optional, Any
from deepface import DeepFace
from dataclasses import dataclass

# ==========
# Sementes
# ==========
def set_seeds(seed: int = 42):
    try:
        import tensorflow as tf
        os.environ["PYTHONHASHSEED"] = str(seed)
        os.environ["TF_DETERMINISTIC_OPS"] = "1"
        random.seed(seed)
        np.random.seed(seed)
        tf.random.set_seed(seed)
    except Exception:
        random.seed(seed)
        np.random.seed(seed)

# ==========
# Tipos
# ==========
@dataclass
class FaceRef:
    person_label: str
    embedding: np.ndarray

@dataclass
class FaceMatchResult:
    registro_path: str
    pessoas_detectadas: List[str]
    destinos: List[str]
    similaridade_max: Optional[float]
    faces_encontradas: int
    status: str                 # classificado | desconhecido | erro
    error_msg: Optional[str] = None

# ==========
# Métricas
# ==========
def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    # distância = 1 - cos_sim
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 1.0
    return 1.0 - float(np.dot(a, b) / denom)

def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))

def to_similarity(distance: float, metric: str) -> float:
    # reportaremos similaridade_max no CSV
    if metric == "cosine":
        return 1.0 - distance
    # Euclidiana não é limitada em [0,1]. Para fins de relatório,
    # podemos mapear inversamente de forma monotônica simples.
    # Aqui usamos 1/(1+d) – apenas como "indicador".
    return 1.0 / (1.0 + distance)

# ==========
# DeepFace helpers
# ==========
def _best_face_from_represent(reps: List[dict]) -> Optional[np.ndarray]:
    if not reps:
        return None
    # pega a maior face (área) como "principal"
    def area(r: dict) -> int:
        fa = r.get("facial_area") or {}
        return int(fa.get("w", 0) * fa.get("h", 0) or fa.get("width", 0) * fa.get("height", 0))
    chosen = max(reps, key=area)
    emb = chosen.get("embedding")
    return np.array(emb, dtype="float32") if emb is not None else None

def extract_ref_embedding(img_path: str, model_name: str, detector_backend: str) -> Optional[np.ndarray]:
    reps = DeepFace.represent(
        img_path=img_path,
        model_name=model_name,
        detector_backend=detector_backend,
        enforce_detection=True,
        align=True
    )
    # DeepFace.represent pode retornar um dict ou lista dependendo da versão;
    # padronizamos para lista:
    if isinstance(reps, dict):
        reps = [reps]
    return _best_face_from_represent(reps)

def extract_all_embeddings(img_path: str, model_name: str, detector_backend: str) -> List[np.ndarray]:
    reps = DeepFace.represent(
        img_path=img_path,
        model_name=model_name,
        detector_backend=detector_backend,
        enforce_detection=True,
        align=True
    )
    if isinstance(reps, dict):
        reps = [reps]
    embs: List[np.ndarray] = []
    for r in reps:
        emb = r.get("embedding")
        if emb is not None:
            embs.append(np.array(emb, dtype="float32"))
    return embs

# ==========
# Indexação & Matching
# ==========
def build_reference_index(pessoas_dir: str, model_name: str, detector_backend: str) -> Dict[str, FaceRef]:
    index: Dict[str, FaceRef] = {}
    for fname in sorted(os.listdir(pessoas_dir)):
        path = os.path.join(pessoas_dir, fname)
        if not os.path.isfile(path):
            continue
        label, _ = os.path.splitext(fname)
        try:
            emb = extract_ref_embedding(path, model_name, detector_backend)
            if emb is None:
                # sem face na referência: ignorar (ou lançar erro?)
                continue
            index[label] = FaceRef(person_label=label, embedding=emb)
        except Exception:
            # pular referência problemática
            continue
    return index

def match_registro(
    registro_path: str,
    index: Dict[str, FaceRef],
    metric: str,
    limiar: float,
    model_name: str,
    detector_backend: str,
) -> FaceMatchResult:
    try:
        face_embs = extract_all_embeddings(registro_path, model_name, detector_backend)
        faces_encontradas = len(face_embs)

        if faces_encontradas == 0 or not index:
            return FaceMatchResult(
                registro_path=registro_path,
                pessoas_detectadas=[],
                destinos=[],
                similaridade_max=None,
                faces_encontradas=faces_encontradas,
                status="desconhecido"
            )

        # calcula melhor pessoa para cada face
        metric = metric.lower().strip()
        if metric not in ("cosine", "euclidean", "euclidiana"):
            metric = "cosine"
        if metric == "euclidiana":
            metric = "euclidean"

        matched_people = set()
        best_sim_overall: Optional[float] = None

        for emb in face_embs:
            best_label = None
            best_distance = float("inf")
            for label, ref in index.items():
                d = cosine_distance(emb, ref.embedding) if metric == "cosine" else euclidean_distance(emb, ref.embedding)
                if d < best_distance:
                    best_distance = d
                    best_label = label
            # decisão por limiar
            if best_label is not None and best_distance <= limiar:
                matched_people.add(best_label)
                sim = to_similarity(best_distance, metric)
                if best_sim_overall is None or sim > best_sim_overall:
                    best_sim_overall = sim

        if matched_people:
            return FaceMatchResult(
                registro_path=registro_path,
                pessoas_detectadas=sorted(list(matched_people)),
                destinos=sorted(list(matched_people)),
                similaridade_max=best_sim_overall,
                faces_encontradas=faces_encontradas,
                status="classificado"
            )
        else:
            # ninguém atingiu limiar
            # similaridade_max ainda pode ser útil para depuração (pega o melhor de todos)
            # vamos calcular caso interesse no CSV
            best_distance_any = None
            for emb in face_embs:
                for ref in index.values():
                    d = cosine_distance(emb, ref.embedding) if metric == "cosine" else euclidean_distance(emb, ref.embedding)
                    if best_distance_any is None or d < best_distance_any:
                        best_distance_any = d
            sim_any = to_similarity(best_distance_any, metric) if best_distance_any is not None else None
            return FaceMatchResult(
                registro_path=registro_path,
                pessoas_detectadas=[],
                destinos=["_desconhecidos"],
                similaridade_max=sim_any,
                faces_encontradas=faces_encontradas,
                status="desconhecido"
            )

    except Exception as e:
        return FaceMatchResult(
            registro_path=registro_path,
            pessoas_detectadas=[],
            destinos=["_desconhecidos"],
            similaridade_max=None,
            faces_encontradas=0,
            status="erro",
            error_msg=str(e)
        )
