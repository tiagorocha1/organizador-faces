from dataclasses import dataclass

@dataclass(frozen=True)
class Defaults:
    MODELO: str = "Facenet512"        # DeepFace model_name (case-insensitive)
    DETECTOR: str = "retinaface"      # retinaface, opencv, mediapipe, mtcnn, ssd, dlib, yolov8, ...
    METRICA: str = "cosine"           # cosine | euclidean
    LIMIAR: float = 0.70              # bom ponto de partida p/ cosseno: 0.6 ~ 0.7
    PROCESSOS: int = 1                # 1 = sequencial
    SEED: int = 42                    # reprodutibilidade quando possível
