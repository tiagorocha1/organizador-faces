# 🧑‍🤝‍🧑 Organizador de Faces

Programa em **Python 3.10+** que organiza fotos por pessoa utilizando **reconhecimento facial com [DeepFace](https://github.com/serengil/deepface)**.

Dado um diretório com **imagens de referência** (uma por pessoa) e um diretório com **registros** (fotos contendo 0..N pessoas), o programa cria uma estrutura organizada em subpastas por pessoa, gera relatório em CSV e mantém logs.

---

## 🚀 Funcionalidades

- Carrega imagens de referência (`pasta_pessoas/`), extrai embeddings e cria índice.
- Processa registros (`pasta_registros/`):
  - Detecta todas as faces.
  - Extrai embeddings e compara com as referências.
  - Classifica cada face na pessoa mais próxima se a distância ≤ limiar.
- Organiza resultados em `resultado/`:
  - `resultado/<nome_da_pessoa>/` → cópias das imagens reconhecidas.
  - `resultado/_desconhecidos/` → imagens sem correspondência.
- Gera relatório `resultado/relatorio.csv`.
- Evita sobrescrever arquivos (usa sufixos `_1`, `_2`, …).
- Preserva metadados básicos do arquivo.
- Logs em console e em `resultado/log.txt`.

---

## 📂 Estrutura de pastas esperada

```
pasta_pessoas/
 ├── joao.jpg
 └── maria.png

pasta_registros/
 ├── img001.jpg
 ├── img002.png
 └── ...
```

---

## 📦 Instalação

Crie e ative um ambiente virtual:

```bash
python3 -m venv .venv
source .venv/bin/activate      # Linux/macOS
.venv\Scripts\Activate.ps1   # Windows PowerShell
```

Instale as dependências:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## ▶️ Uso

Exemplo:

```bash
python main.py   --pessoas ./pasta_pessoas   --registros ./pasta_registros   --saida ./resultado   --limiar 0.6
```

### ⚙️ Parâmetros

| Parâmetro     | Padrão       | Descrição                                                |
|---------------|--------------|----------------------------------------------------------|
| `--pessoas`   | obrigatório  | Pasta com 1 imagem de referência por pessoa              |
| `--registros` | obrigatório  | Pasta com imagens a classificar                          |
| `--saida`     | obrigatório  | Pasta de saída                                           |
| `--limiar`    | `0.6`        | Distância máxima para considerar correspondência         |
| `--modelo`    | `Facenet512` | Modelo do DeepFace (`Facenet512`, `ArcFace`, etc.)       |
| `--detector`  | `retinaface` | Detector de faces (`retinaface`, `mtcnn`, `opencv`, …)  |
| `--metrica`   | `cosine`     | Métrica de comparação (`cosine`, `euclidean`)            |
| `--processos` | `1`          | Nº de processos em paralelo                              |
| `--seed`      | `42`         | Seed para reprodutibilidade                              |

---

## 📊 Saída esperada

Se `pasta_pessoas/` contém `joao.jpg` e `maria.png`:

```
resultado/
 ├── joao/
 │    ├── img001.jpg
 │    └── img005.jpg
 ├── maria/
 │    └── img002.jpg
 ├── _desconhecidos/
 │    └── img003.jpg
 ├── relatorio.csv
 └── log.txt
```

---

## 📑 Estrutura do relatório

Arquivo: `resultado/relatorio.csv`

| arquivo_registro | pessoas_detectadas | pasta_destino   | similaridade_max | faces_encontradas | status       |
|------------------|--------------------|-----------------|------------------|-------------------|--------------|
| img001.jpg       | joao               | joao            | 0.8123           | 1                 | classificado |
| img002.jpg       | maria              | maria           | 0.7451           | 1                 | classificado |
| img003.jpg       |                    | _desconhecidos  | 0.4231           | 2                 | desconhecido |

---

## ⚙️ Notas técnicas

- DeepFace baixa pesos na primeira execução (pode demorar).
- Paralelismo: cada processo carrega modelo/detector; cuidado com RAM.
- Métricas:
  - *Cosine*: 0.6–0.7 é um bom ponto de partida.
  - *Euclidean*: depende do modelo (ex.: 8–10 para ArcFace).
- Erros de leitura/detecção não interrompem o lote; a imagem vai para `_desconhecidos`.

---

## 📜 Licença

MIT License – uso livre para estudo, adaptação e produção.
