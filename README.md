# voz

<a href="https://www.aihonestybadge.com" target="_blank" rel="noopener"><img src="https://www.aihonestybadge.com/badges/ai-generated-small.svg" alt="AI Generated" height="20"></a>

CLI em Python para transcrever áudio e vídeo com **Whisper large-v3** (via `whisper.cpp`/Metal), **identificação de falantes** (diarização) e **proteção contra loops de repetição**.

## Recursos

- **Transcrição local acelerada por GPU (Metal)** com `pywhispercpp` (`large-v3` por padrão)
- **Diarização de falantes** (`--diarize`) com `sherpa-onnx` (sem precisar de `HF_TOKEN`)
- **Nomes reais dos locutores** (`--speaker-names`) por ordem de primeira fala
- **Anti-loop automático**: divide áudios longos em blocos, aborta repetições degenerativas e re-transcreve apenas o trecho afetado
- **Vários formatos de saída**: `.txt`, `.srt`, `.json` e `.words.json` opcional (`--words`)
- **Multilíngue** (`pt`, `en`, `auto`, ou `VOZ_LANGUAGE`)
- **Pré-processamento com ffmpeg** (16 kHz mono, filtros de voz e normalização opcional)

## Requisitos

- Python 3 (testado em 3.14)
- `ffmpeg` no `PATH` (ex.: `brew install ffmpeg`)
- Pacotes Python: `pywhispercpp`, `sherpa-onnx`, `numpy`

> Os modelos são baixados automaticamente para `./model` na primeira execução (`ggml-large-v3.bin` para ASR e modelos ONNX para diarização). O script também usa automaticamente o `venv/` local se estiver configurado (ou `VOZ_PYTHON`).

## Instalação

```bash
brew install ffmpeg
python3 -m venv venv
venv/bin/pip install pywhispercpp sherpa-onnx numpy
```

## Uso

```bash
# Transcrever o único áudio da pasta atual
./transcrever.py

# Arquivo específico
./transcrever.py podcast.m4a

# Com diarização e nomes reais (recomendado informar --num-speakers)
./transcrever.py podcast.m4a --diarize --num-speakers 4 \
  --speaker-names "Felipe,Flávio,Camanzi,Boris"

# Descobrir falantes rápido processando só o 1º trecho (antes de rodar tudo)
./transcrever.py podcast.m4a --diarize --num-speakers 4 --first-chunk -o preview --overwrite

# Idioma explícito e timestamps por palavra
./transcrever.py aula.mp4 -l pt --words

# Traduzir para inglês ou usar contexto inicial
./transcrever.py talk.mp4 -l auto --translate
./transcrever.py reuniao.m4a --initial-prompt @contexto.txt --normalize

# Escolher pasta/prefixo e formatos de saída
./transcrever.py audio.wav -o out/transcricao -f srt,txt --overwrite
```

Para ver todas as opções:

```bash
./transcrever.py --help
```

## Fluxo recomendado para reuniões

### 1. Detectar os participantes (só o 1º trecho)

Informe quantas pessoas participaram e rode apenas o primeiro bloco para ver a ordem em que cada uma fala (`Falante 1`, `Falante 2`, ...):

```bash
./transcrever.py reuniao.m4a --diarize --num-speakers 4 --first-chunk \
  -o preview --overwrite
```

Abra `preview.txt` e anote o nome real de cada falante na ordem da 1ª fala. Se quiser um trecho mais curto, ajuste `--chunk` (ex.: `--chunk 300` para 5 minutos).

### 2. Transcrever a reunião inteira com os nomes

Agora rode o áudio completo passando a lista de nomes na mesma ordem:

```bash
./transcrever.py reuniao.m4a --diarize --num-speakers 4 \
  --speaker-names "Ana,Bruno,Carla,Diego" --overwrite
```

### 3. Melhorar jargões e nomes próprios com `--initial-prompt`

Crie um arquivo `jargoes.txt` com siglas, termos técnicos e nomes que o Whisper costuma errar. Exemplo de `jargoes.txt`:

```text
Reunião semanal de engenharia com Ana, Bruno, Carla e Diego.
Projeto: Portal do Cliente (ACME Corp).
Termos frequentes: deploy, pipeline, CI/CD, webhook, Kubernetes, Terraform, Postgres, Redis, SLA, SLO, sprint, KPI, backlog, PR, release.
```

Depois passe esse arquivo com `@`:

```bash
./transcrever.py reuniao.m4a --diarize --num-speakers 4 \
  --speaker-names "Ana,Bruno,Carla,Diego" \
  --initial-prompt @jargoes.txt --normalize --overwrite
```

## Opções principais

| Opção | Descrição |
| --- | --- |
| `-l, --language` | Idioma ISO-639-1 (`pt` padrão, `auto` para detectar) ou `VOZ_LANGUAGE` |
| `-m, --model` | Nome do modelo ou caminho `.bin` (padrão: `large-v3`) |
| `--diarize` | Identifica os falantes e prefixa as falas |
| `--num-speakers N` | Fixa a quantidade de falantes (evita super-segmentação em áudios longos) |
| `--speaker-names` | Nomes separados por vírgula, na ordem de primeira fala |
| `--words` | Gera timestamps por palavra (`.words.json`) |
| `-f, --formats` | Formatos de saída (padrão: `txt,srt,json`) |
| `-o, --output` | Prefixo/caminho base dos arquivos gerados |
| `--overwrite` | Sobrescreve arquivos de saída existentes |
| `--no-timestamps` | Remove `[início - fim]` no `.txt` |
| `--chunk SEG` | Tamanho dos blocos do anti-loop em segundos (padrão: `600`) |
| `--first-chunk` | Processa apenas o 1º trecho (`--chunk`), incluindo diarização (bom para identificar falantes rápido) |
| `-q, --quiet` | Oculta o log de segmentos no `stderr` |

## Variáveis de ambiente

- `VOZ_LANGUAGE` — idioma padrão
- `VOZ_MODEL_DIR` — pasta dos modelos (padrão: `./model`)
- `VOZ_PYTHON` — caminho para o interpretador Python/venv alternativo

## Licença

MIT — veja [LICENSE](LICENSE).
