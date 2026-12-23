# AGENTS.md — projeto `voz`

Guia para agentes de IA (e humanos) continuarem este projeto sem re-descobrir o
que já foi feito. **Leia isto antes de mexer em `transcrever.py`.**

---

## 1. Objetivo

Transcrever áudio/vídeo em texto com timestamps, **falantes identificados**
(diarização) e **resistência a loops de repetição** do Whisper. Interface: um
único script CLI, `transcrever.py`, em português.

## 2. Estado atual (o que JÁ funciona)

- Transcrição com **Whisper large-v3** via **whisper.cpp** (`pywhispercpp`),
  acelerada por **Metal** (GPU do Apple Silicon).
- Saídas: `.txt` (legível), `.srt` (legenda), `.json` (estruturado), e
  `.words.json` opcional (`--words`).
- **Anti-loop** (ver §5): fatia em trechos, aborta no loop, re-transcreve só a
  região afetada, colapsa sobras.
- **Diarização** (`--diarize`) com **sherpa-onnx** (ONNX, público, sem HF_TOKEN):
  detecta/atribui falantes e prefixa cada linha com o locutor.
- **Nomes reais** (`--speaker-names`): mapeia `Falante N` → nomes, por ordem de fala.
- Multilíngue (`-l pt|en|auto`, `VOZ_LANGUAGE`), com `LANG_CONFIG`.
- Pré-processamento ffmpeg (16 kHz mono; filtros de voz opcionais).

## 3. Ambiente / como rodar

```bash
# tudo já está pronto neste diretório; nada de dotfolders
cd /Users/davi/IdeaProjects/voz
./transcrever.py --help          # ajuda completa (grupos de opções)

# transcrição simples (usa o único áudio da pasta)
./transcrever.py

# com falantes e nomes reais (recomendado para reuniões/podcasts)
./transcrever.py AUDIO --diarize --num-speakers 4 \
    --speaker-names "Felipe,Flávio,Camanzi,Boris"
```

- **Interpretador:** `venv/bin/python` (Python **3.14.11**, sem ponto no nome).
  O script se **re-executa** sozinho para o `venv` quando `pywhispercpp` não está
  no Python atual (veja `ensure_engine`). Para apontar outro venv: `VOZ_PYTHON=...`.
- **Pacotes instalados no venv:** `pywhispercpp==1.5.1`, `sherpa-onnx==2.0.4`,
  `numpy`.
- **ffmpeg** no PATH (Homebrew).
- **Modelos** ficam em `./model` (ajustável com `VOZ_MODEL_DIR`):
  - `model/ggml-large-v3.bin` (~2,9 GB) — ASR.
  - `model/diarization/` (~45 MB) — segmentação pyannote-3.0 + embedding eres2net.
  - Baixados automaticamente na 1ª execução.

## 4. Estrutura do repositório

```
voz/
  transcrever.py                  # o script (tudo em um arquivo)
  AGENTS.md                       # este documento
  model/
    ggml-large-v3.bin             # modelo ASR (não versionar)
    diarization/                  # modelos ONNX de diarização (não versionar)
  venv/                           # virtualenv local (não versionar)
  <audio>.m4a                     # áudio de entrada
  <audio>.{txt,srt,json}          # saídas geradas
```

## 5. Decisões de arquitetura (e porquês) — IMPORTANTE

1. **Motor = pywhispercpp, NÃO whispermlx/whisperx.**
   O script inicial do usuário usava `whispermlx` (API na verdade do WhisperX:
   `align`, `DiarizationPipeline`), que **exige Python 3.11–3.13**. Esta máquina
   só tem **3.14** → não instala. Escolhemos whisper.cpp/Metal, que funciona aqui
   e é rápido. `LANG_CONFIG["*"]["align_model"]` é só **registro** no JSON
   (o whisper.cpp não faz alinhamento forçado).

2. **Diarização = sherpa-onnx, NÃO pyannote.**
   pyannote exige `torch` + modelo *gated* (`HF_TOKEN`). sherpa-onnx usa ONNX
   **públicos** e roda no 3.14. API de alto nível `OfflineSpeakerDiarization`.

3. **Sempre informe o nº de falantes (`--num-speakers`).**
   A autodetecção (`num_clusters=-1`) **super-segmenta** em áudios longos
   (medido neste áudio de 70 min: limiar 0.7→46, 0.8→22, 0.9→13 "falantes";
   o correto é 4). Com `--num-speakers 4` o agrupamento fica exato. **Este é o
   fluxo recomendado.**

4. **Nomes reais não vêm do modelo.**
   Diarização só dá rótulos anônimos (`Falante 1..N`), e o cluster é arbitrário.
   `--speaker-names "A,B,C"` aplica os nomes **por ordem de 1ª fala** (ordem de
   apresentação). O usuário escolheu esta abordagem (opção 1); a alternativa
   descartada era inferir nomes por LLM (opção 2).

5. **Anti-loop: contém, não "conserta no fim".**
   O Whisper entra em repetição degenerativa e **não sai até o fim do arquivo**.
   Estratégia em `transcrever.py`:
   - `_chunked_decode`: fatia em blocos de `CHUNK_SEC` (600 s, `--chunk`).
   - `_decode_segments`: transcreve com `new_segment_callback` + `abort_callback`,
     **abortando** ao ver `--max-repeat` (8) segmentos idênticos consecutivos.
   - Ao abortar: mantém até a 1ª ocorrência e **re-transcreve só a cauda**
     (`_decode_region`, fatias de 90 s, recursivo até `depth<5`).
   - `collapse_duplicate_runs`: rede de segurança que colapsa runs ≥ 3.
   - Verificado em produção: loops reais em **46:20** e **54:08** tratados.

6. **Não travar por pipe.** Se o `stderr` for um pipe que ninguém drena, o
   callback por segmento enche o buffer e **congela** o processo (CPU cai a
   ~5%). Ao rodar em background, **redirecione para arquivo** (`> log 2>&1`),
   não para um pipe, ou use `-q`.

## 6. Mapa do código (`transcrever.py`)

| Área | Funções |
|---|---|
| Bootstrap do motor | `_has_engine`, `ensure_engine` |
| Áudio/ffmpeg | `require_ffmpeg`, `preprocess_audio`, `wav_duration`, `slice_wav` |
| Modelos | `model_dir`, `ensure_model`, `resolve_model`, `ensure_diarization_models` |
| Idioma/prompt | `normalize_lang`, `resolve_prompt`, `LANG_CONFIG` |
| Decodificação | `_decode_params`, `_decode_segments`, `_decode_region`, `_decode_words`, `_chunked_decode`, `_chunk_ranges` |
| Anti-loop | `collapse_duplicate_runs` |
| Diarização | `diarize`, `assign_speakers`, `speaker_durations` |
| Saída | `write_outputs` |
| CLI | `build_parser`, `main` |

Constantes relevantes: `CHUNK_SEC`, `MAX_REPEAT_RUN`, `MIN_DUP_RUN`, `RETRY_SLICE`,
`DIAR_THRESHOLD`, `DIAR_MIN_ON`, `DIAR_MIN_OFF`, `DEFAULT_MODELS`, `LANG_CONFIG`.

## 7. Fluxo do `main()`

1. Parse args (o `--help` funciona mesmo sem o motor).
2. Resolve áudio (ou o único da pasta) e prefixo de saída; recusa sobrescrever
   sem `--overwrite`.
3. `ensure_engine()` → re-executa no venv correto se preciso.
4. `preprocess_audio` → WAV 16 kHz mono temporário.
5. `transcribe_file` (anti-loop) → segmentos.
6. `transcribe_words` se `--words`.
7. `diarize` + `assign_speakers` + `speaker_durations` se `--diarize`.
8. `write_outputs` (inclui `num_speakers`, `speaker_durations_sec`,
   `speaker_names`, `diarization` no meta do JSON).

## 8. Opções da CLI (resumo)

`-l/--language` · `-m/--model` · `--translate` · `--beam-search` · `--temperature`
· `--initial-prompt @arq.txt` · `--no-preprocess` · `--normalize` · `--keep-wav`
· `-o/--output` · `-f/--formats txt,srt,json,words` · `--words` · `--no-timestamps`
· `--overwrite` · `--diarize` · `--num-speakers N` · `--diar-threshold T`
· `--speaker-names "A,B,C"` · `--chunk SEG` · `--max-repeat N` · `-t/--threads`
· `-q/--quiet`.

## 9. Áudio de teste e resultado esperado

- Entrada: `COMO OS ELÉTRICOS CHINESES MUDARAM O MERCADO DE CARROS NOVOS E USADOS
  (128kbit_AAC-Portuguese).m4a` (~69 min, podcast AutoPapo, **4 pessoas**:
  Felipe (âncora), Flávio Passos (OLX), Emílio Camanzi, Boris Feldman).
- Comando: `--diarize --num-speakers 4 --speaker-names "Felipe,Flávio,Camanzi,Boris"`.
- Resultado de referência: **~1100 segmentos, 4 falantes**, tempos ~
  Flávio 27 min, Camanzi 24 min, Felipe 11 min, Boris 5 min; **sem loop**;
  tempo total ~19 min (ASR) + ~6 min (diarização).

## 10. Limitações conhecidas / próximos passos

- **Velocidade:** o gargalo é a **GPU (Metal)** — a CPU fica ~12%; `--threads`
  não acelera o núcleo. A **Neural Engine não é usada** (exigiria build Core ML/
  WhisperKit). Não há parâmetro de flash-attn no wheel. `large-v3` é obrigatório
  por decisão do usuário (**não** usar turbo/tiny).
- **Diarização super-segmenta sem `--num-speakers`** (limitação do agrupamento;
  ver §5.3).
- **Nomes são inferidos pelo usuário**, não detectados (§5.4).
- **Ortografia** de nomes próprios no ASR pode sair errada (ex.: "Boris"→"Boris",
  mas às vezes "Watts"/"Boutros"); um passe de correção por IA (como na skill
  `comedia-clips`) ajudaria.
- **Cleanup de temporários:** se o processo for morto com `kill -9`, o
  `finally` não roda e sobra `voz_*` em `$TMPDIR` (~centenas de MB). Rodar
  `rm -rf "${TMPDIR}"/voz_*` após interrupções. Melhoria sugerida: handler de
  SIGINT/SIGTERM ou `tempfile.TemporaryDirectory()`.
- **Robustez não-determinística:** o loop nem sempre ocorre (depende da execução);
  por isso as defesas são preventivas.

## 11. Convenções do projeto

- **Sem pastas começando com ponto** (`.`) — decisão explícita do usuário.
  Por isso o venv é `venv/` e os modelos são `model/`, não `.venv`/`.cache`.
- Mensagens de erro/log em **português**, prefixadas (`[i]`, `[!]`, `[X]`, `[ok]`).
- Saídas de status em **stderr**; nada de prints poluindo stdout.
- Editar `transcrever.py` com o arquivo **inteiro em um só arquivo** (não dividir).
- Após editar: `venv/bin/python -m py_compile transcrever.py`.

## 12. Comandos úteis

```bash
# smoke test rápido (40s de áudio, ~15s)
ffmpeg -v error -y -ss 300 -t 40 -i AUDIO -ac 1 -ar 16000 -c:a pcm_s16le /tmp/t.wav
./transcrever.py /tmp/t.wav -o /tmp/t --overwrite

# checar loops numa saída
python3 -c "import json,glob,collections as c;d=json.load(open(glob.glob('*.json')[0]));\
print(c.Counter(s['text'] for s in d['segments']).most_common(3))"

# rodar em background sem congelar (log em arquivo!)
nohup ./transcrever.py AUDIO --overwrite > run.log 2>&1 &
```
