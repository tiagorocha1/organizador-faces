import argparse
import os
import time
from typing import List, Dict
from concurrent.futures import ProcessPoolExecutor, as_completed

from config import Defaults
from faces import set_seeds, build_reference_index, match_registro, FaceMatchResult
from io_utils import setup_logging, ensure_dir, unique_copy, write_csv, CSV_HEADER

def parse_args():
    ap = argparse.ArgumentParser(
        description="Organiza fotos por pessoa usando reconhecimento facial (DeepFace)."
    )
    ap.add_argument("--pessoas", required=True, help="Pasta com 1 imagem de referência por pessoa.")
    ap.add_argument("--registros", required=True, help="Pasta com 0..N imagens para classificar.")
    ap.add_argument("--saida", required=True, help="Pasta de saída (será criada se não existir).")
    ap.add_argument("--limiar", type=float, default=Defaults.LIMIAR, help="Limiar de decisão (distância).")
    ap.add_argument("--modelo", default=Defaults.MODELO, help="Modelo do DeepFace (ex.: Facenet512, ArcFace).")
    ap.add_argument("--detector", default=Defaults.DETECTOR, help="Detector de face (ex.: retinaface, mtcnn...).")
    ap.add_argument("--metrica", default=Defaults.METRICA, choices=["cosine", "euclidean", "euclidiana"], help="Métrica de distância.")
    ap.add_argument("--processos", type=int, default=Defaults.PROCESSOS, help="Paralelizar (n processos). 1 = sequencial.")
    ap.add_argument("--seed", type=int, default=Defaults.SEED, help="Seed p/ reprodutibilidade quando possível.")
    return ap.parse_args()

def _collect_images(folder: str) -> List[str]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    files = []
    for fname in sorted(os.listdir(folder)):
        path = os.path.join(folder, fname)
        if os.path.isfile(path) and os.path.splitext(fname.lower())[1] in exts:
            files.append(path)
    return files

def _process_one(registro_path: str, index, args) -> FaceMatchResult:
    return match_registro(
        registro_path=registro_path,
        index=index,
        metric=args.metrica,
        limiar=args.limiar,
        model_name=args.modelo,
        detector_backend=args.detector,
    )

def main():
    args = parse_args()
    set_seeds(args.seed)

    # setup saída, logs e relatório
    ensure_dir(args.saida)
    logger = setup_logging(args.saida)
    csv_path = os.path.join(args.saida, "relatorio.csv")

    start_all = time.perf_counter()
    logger.info("Iniciando...")
    logger.info(f"Pessoas: {args.pessoas}")
    logger.info(f"Registros: {args.registros}")
    logger.info(f"Saída: {args.saida}")
    logger.info(f"Modelo: {args.modelo} | Detector: {args.detector} | Métrica: {args.metrica} | Limiar: {args.limiar}")
    logger.info(f"Processos: {args.processos}")

    # Index de referências
    if not os.path.isdir(args.pessoas):
        logger.error("Pasta de pessoas inválida.")
        return

    logger.info("Carregando referências...")
    index = build_reference_index(args.pessoas, args.modelo, args.detector)
    if not index:
        logger.error("Nenhuma referência válida encontrada em --pessoas.")
        return
    logger.info(f"Referências carregadas: {len(index)} pessoa(s).")

    # Cria subpastas de pessoas + _desconhecidos
    for person in index.keys():
        ensure_dir(os.path.join(args.saida, person))
    ensure_dir(os.path.join(args.saida, "_desconhecidos"))

    # Coleta registros
    if not os.path.isdir(args.registros):
        logger.error("Pasta de registros inválida.")
        return
    registros = _collect_images(args.registros)
    total = len(registros)
    logger.info(f"Imagens de registros encontradas: {total}")

    if total == 0:
        logger.info("Nada para processar.")
        return

    # Processamento (sequencial ou paralelo)
    resultados: List[FaceMatchResult] = []
    start = time.perf_counter()

    if args.processos and args.processos > 1:
        # ATENÇÃO: cada processo carregará modelo/detector no DeepFace quando necessário.
        with ProcessPoolExecutor(max_workers=args.processos) as ex:
            fut_map = {ex.submit(_process_one, reg, index, args): reg for reg in registros}
            for fut in as_completed(fut_map):
                res = fut.result()
                resultados.append(res)
    else:
        for reg in registros:
            res = _process_one(reg, index, args)
            resultados.append(res)

    elapsed = time.perf_counter() - start
    logger.info(f"Processamento concluído em {elapsed:.2f}s (~{elapsed/total:.2f}s/imagem).")

    # Cópias & CSV
    rows = []
    contagem_por_destino: Dict[str, int] = {}
    erros = 0

    for res in resultados:
        destinos = res.destinos if res.destinos else ["_desconhecidos"]
        if res.status == "erro":
            erros += 1

        # copiar em todas as pastas (se classificado para múltiplas pessoas)
        final_destinos = []
        for d in destinos:
            dst_dir = os.path.join(args.saida, d)
            try:
                unique_copy(res.registro_path, dst_dir)
                final_destinos.append(d)
                contagem_por_destino[d] = contagem_por_destino.get(d, 0) + 1
            except Exception as e:
                # se falhar cópia, manda para _desconhecidos
                try:
                    unique_copy(res.registro_path, os.path.join(args.saida, "_desconhecidos"))
                except Exception:
                    pass
                res.status = "erro"
                res.error_msg = str(e)
                erros += 1
                final_destinos.append("_desconhecidos")
                contagem_por_destino["_desconhecidos"] = contagem_por_destino.get("_desconhecidos", 0) + 1

        row = {
            "arquivo_registro": os.path.relpath(res.registro_path, args.registros),
            "pessoas_detectadas": ";".join(res.pessoas_detectadas) if res.pessoas_detectadas else "",
            "pasta_destino": ";".join(final_destinos),
            "similaridade_max": f"{res.similaridade_max:.4f}" if res.similaridade_max is not None else "",
            "faces_encontradas": res.faces_encontradas,
            "status": res.status,
        }
        rows.append(row)

    write_csv(csv_path, rows)

    # Resumo
    logger.info("Resumo:")
    logger.info(f" - Total processadas: {total}")
    logger.info(f" - Erros: {erros}")
    for d, c in sorted(contagem_por_destino.items()):
        logger.info(f" - {d}: {c}")
    total_all = time.perf_counter() - start_all
    logger.info(f"Tempo total: {total_all:.2f}s")

if __name__ == "__main__":
    main()


#python main.py --pessoas ./pasta_pessoas --registros ./pasta_registros --saida ./resultado --limiar 0.7  --modelo Facenet512 --detector retinaface --metrica cosine --processos 1
