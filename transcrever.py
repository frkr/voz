#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
transcrever.py — transcreve áudio/vídeo em texto com timestamps.

Motor: Whisper (large-v3) via whisper.cpp / pywhispercpp, acelerado por Metal
nos Apple Silicon. Rápido e sem depender de GPU externa.

Saídas geradas (por padrão ao lado do áudio):
    <prefixo>.txt    transcrição legível, uma frase por linha, com [início - fim]
    <prefixo>.srt    legenda para player (VLC, IINA…)
    <prefixo>.json   segmentos estruturados (timestamps + confiança)
    <prefixo>.words.json   (só com --words) palavras com timestamp por palavra

Com --diarize, cada segmento ganha o locutor ("Falante 1", "Falante 2", …) no
.txt/.srt e o .json registra o nº de falantes e o tempo de fala de cada um.

Uso rápido:
    ./transcrever.py                       # transcreve o único áudio da pasta
    ./transcrever.py podcast.m4a           # arquivo explícito
    ./transcrever.py a.mp4 -l pt --words   # também gera words.json
    ./transcrever.py reuniao.m4a --diarize # identifica quem falou (nº de pessoas)
    ./transcrever.py a.wav -o saida/transcricao --formats srt,txt

Requisitos:
    - ffmpeg no PATH           (macOS: brew install ffmpeg)
    - pywhispercpp instalado   (pip install pywhispercpp)
    - modelo ggml em ./model    (baixado automaticamente na 1ª vez; aponte com --model)

Dica: se o pywhispercpp não estiver no Python atual, o script tenta
reutilizar automaticamente um venv conhecido, ou diga qual usar com
a variável de ambiente VOZ_PYTHON=/caminho/do/venv/bin/python.

Robustez contra loops de repetição: em áudios longos o Whisper pode entrar em
repetição degenerativa (a mesma frase centenas de vezes, às vezes até o fim do
arquivo). O script fatia o áudio em trechos (--chunk), ABORTA o trecho assim que
detecta a repetição e re-transcreve apenas a região afetada em fatias menores,
colapsando o que sobrar. Veja também --max-repeat. Para máxima qualidade em
áudios curtos, use --chunk 0.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

# --------------------------------------------------------------------------
# Constantes
# --------------------------------------------------------------------------

HOME = Path.home()
APP_NAME = "transcrever.py"

# Extensões reconhecidas para auto-detecção do áudio da pasta atual.
AUDIO_EXTS = {
    ".m4a", ".mp3", ".wav", ".aac", ".flac", ".ogg", ".opus", ".wma",
    ".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".aiff", ".aif",
}

# Diretório padrão dos modelos: <pasta do script>/model (ajustável via VOZ_MODEL_DIR).
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = SCRIPT_DIR / "model"

# Modelo padrão: large-v3 (precisão máxima). Use -m se quiser outro modelo.
DEFAULT_MODELS = ["ggml-large-v3.bin"]

# Repositório de onde os modelos ggml são baixados.
HF_BASE = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main"

# --- Diarização (quem falou / quantas pessoas) via sherpa-onnx (ONNX, público,
#     sem HF_TOKEN). Modelos ficam em model/diarization/. ---
DIAR_DIR_NAME = "diarization"
DIAR_SEG_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/"
                "speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2")
DIAR_EMB_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/"
                "speaker-recongition-models/"
                "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx")
DIAR_SEG_REL = "sherpa-onnx-pyannote-segmentation-3-0/model.onnx"
DIAR_EMB_REL = "3dspeaker_eres2net_base.onnx"
DIAR_THRESHOLD = 0.8   # agrupamento de locutores (maior = menos falantes)
DIAR_MIN_ON = 0.3
DIAR_MIN_OFF = 0.5

# Interpretadores que podem ter o pywhispercpp instalado (para re-execução).
PYTHON_CANDIDATES = [
    os.environ.get("VOZ_PYTHON"),
    str(SCRIPT_DIR / "venv" / "bin" / "python"),        # venv local (sem ponto)
    str(HOME / "venv" / "bin" / "python"),
    shutil.which("python3.13"),
    shutil.which("python3.12"),
    shutil.which("python3.11"),
    shutil.which("python3.10"),
]

DEFAULT_LANGUAGE = os.environ.get("VOZ_LANGUAGE", "pt")  # troque com -l/--language ou VOZ_LANGUAGE

# Contexto por idioma (jargão, siglas, participantes). O idioma é escolhido
# com -l/--language (ou VOZ_LANGUAGE); aqui vem o "initial_prompt" de cada um.
# "align_model" é registrado no .json p/ rastreabilidade — o motor whisper.cpp
# não faz alinhamento forçado, então este campo é reservado (compatível p/
# um futuro passe estilo whisperx).
LANG_CONFIG: dict[str, dict] = {
    "pt": {
        "align_model": "jonatasgrosman/wav2vec2-large-xlsr-53-portuguese",
        "initial_prompt": (
            "Transcrição em português do Brasil, com pontuação correta. "
            "Termos frequentes: deploy, pipeline, webhook, Kubernetes, SLA, sprint, KPI."
        ),
    },
    "en": {
        # `None` usa o alinhador padrão de inglês (ex.: WAV2VEC2_ASR_BASE_960H).
        # Esse `align` é melhor para sotaques e barulhos.
        "align_model": "facebook/wav2vec2-large-960h-lv60-self",
        "initial_prompt": (
            "Technical meeting in English, with correct punctuation. "
            "Frequent terms: deploy, pipeline, webhook, Kubernetes, SLA, sprint, KPI."
        ),
    },
}

# Usado quando o idioma não está em LANG_CONFIG (ou é autodetecção).
DEFAULT_INITIAL_PROMPT = "Transcrição com pontuação e maiúsculas corretas."

# --- Robustez contra alucinação em loop (whisper.cpp pode entrar em repetição
#     degenerativa e não sair até o fim do arquivo). ---
CHUNK_SEC = 600       # fatia o áudio em trechos de N s p/ conter loops runaway (0 = off)
MAX_REPEAT_RUN = 8    # nº de segmentos idênticos consecutivos que caracteriza loop
MIN_DUP_RUN = 3       # sequências de >= N segmentos idênticos: mantém só o 1º
RETRY_SLICE = 90      # ao detectar loop, re-transcreve o trecho em fatias deste tamanho (s)


# --------------------------------------------------------------------------
# Bootstrap do motor (pywhispercpp)
# --------------------------------------------------------------------------

def _has_engine(python: str) -> bool:
    """Verifica se um interpretador consegue importar de fato o pywhispercpp."""
    if not python or not Path(python).exists():
        return False
    try:
        r = subprocess.run(
            [python, "-c", "from pywhispercpp.model import Model"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        return r.returncode == 0
    except OSError:
        return False


def ensure_engine() -> None:
    """Garante que pywhispercpp esteja importável, re-executando se preciso."""
    try:
        import pywhispercpp  # noqa: F401
        return
    except ImportError:
        pass

    # Compara caminhos absolutos sem seguir symlinks: um venv costuma apontar
    # para o mesmo binário base, mas ativa outro sys.prefix (e outro site-packages).
    current = os.path.abspath(sys.executable)
    for cand in PYTHON_CANDIDATES:
        if cand and os.path.abspath(cand) != current and _has_engine(cand):
            print(f"[i] pywhispercpp não está em {current}; re-executando com {cand}",
                  file=sys.stderr)
            os.execv(cand, [cand, os.path.abspath(__file__), *sys.argv[1:]])
            raise SystemExit(1)  # inalcançável: execv substitui o processo se der certo

    venv = SCRIPT_DIR / "venv" / "bin" / "python"
    print(
        f"""[X] pywhispercpp não encontrado no interpretador atual:
      {current}

    Para transcrever, aponte um Python que tenha o pacote:
      A) usar um venv existente:
           VOZ_PYTHON=/caminho/do/venv/bin/python ./{APP_NAME} AUDIO
      B) criar um agora (sem pastas ocultas; requer Python >= 3.10):
           python3 -m venv venv
           venv/bin/pip install pywhispercpp
           venv/bin/python ./{APP_NAME} AUDIO

    (O --help funciona sem o motor instalado.)
""",
        file=sys.stderr,
    )
    sys.exit(1)


# --------------------------------------------------------------------------
# Utilidades
# --------------------------------------------------------------------------

def find_audio_in_cwd() -> Path:
    """Retorna o único arquivo de áudio da pasta atual, ou dá erro."""
    files = sorted(
        p for p in Path.cwd().iterdir()
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS
    )
    if not files:
        raise SystemExit(
            "[X] Nenhum áudio encontrado na pasta atual. Informe o arquivo:\n"
            f"      ./{APP_NAME} caminho/do/audio.ext"
        )
    if len(files) > 1:
        lista = "\n".join(f"      - {f.name}" for f in files)
        raise SystemExit(
            f"[X] Vários áudios na pasta atual; escolha um explicitamente:\n{lista}\n"
            f"      ex.: ./{APP_NAME} \"{files[0].name}\""
        )
    print(f"[i] Nenhum áudio informado; usando o da pasta: {files[0].name}", file=sys.stderr)
    return files[0]


def fmt_clock(seconds: float) -> str:
    """HH:MM:SS.mmm (para .txt)."""
    ms = max(0, int(round(seconds * 1000)))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, milli = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{milli:03d}"


def fmt_srt(seconds: float) -> str:
    """HH:MM:SS,mmm (para .srt)."""
    return fmt_clock(seconds).replace(".", ",")


def fmt_short(seconds: float) -> str:
    """MM:SS usado no log ao vivo."""
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def require_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit(
            "[X] ffmpeg não encontrado no PATH.\n"
            "      macOS:  brew install ffmpeg\n"
            "      Linux:  apt install ffmpeg  /  dnf install ffmpeg"
        )
    return ffmpeg


def preprocess_audio(src: Path, dst: Path, *, normalize: bool, filters: bool) -> None:
    """Padroniza para WAV 16 kHz mono PCM (formato do whisper.cpp)."""
    af = []
    if filters:
        # Remove graves de mesa (<80 Hz) e chiado agudo (>7.6 kHz).
        af += ["highpass=f=80", "lowpass=f=7600"]
    if normalize:
        # Equilibra quem fala muito baixo/alto (dynaudnorm).
        af.append("dynaudnorm=f=250:g=15:p=0.9:m=10")

    cmd = [require_ffmpeg(), "-y", "-loglevel", "error", "-i", str(src),
           "-vn", "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le"]
    if af:
        cmd += ["-af", ",".join(af)]
    cmd.append(str(dst))
    subprocess.run(cmd, check=True)


def model_dir() -> Path:
    """Diretório de modelos (padrão: ./model ao lado do script)."""
    d = Path(os.environ.get("VOZ_MODEL_DIR", DEFAULT_MODEL_DIR)).expanduser()
    d.mkdir(parents=True, exist_ok=True)
    return d


def _http_size(url: str) -> int | None:
    """Content-Length do arquivo remoto (para detectar download já completo)."""
    import urllib.request
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as r:
            n = r.headers.get("Content-Length")
            return int(n) if n else None
    except Exception:
        return None


def ensure_model(filename: str) -> Path:
    """Garante ggml-*.bin no diretório de modelos, baixando com resume se faltar."""
    dest = model_dir() / filename
    url = f"{HF_BASE}/{filename}"
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest
    part = dest.parent / (dest.name + ".part")
    expected = _http_size(url)
    if expected and part.exists() and part.stat().st_size == expected:
        part.replace(dest)  # já baixado por inteiro numa execução anterior
        return dest
    if not shutil.which("curl"):
        raise SystemExit(
            "[X] 'curl' não encontrado para baixar o modelo.\n"
            f"      Baixe manualmente e salve como {dest}:\n        {url}"
        )
    print(f"[i] baixando modelo {filename} -> {dest}", file=sys.stderr)
    if subprocess.run(["curl", "-L", "--fail", "-C", "-", "-o", str(part), url]).returncode != 0:
        raise SystemExit(
            f"[X] Falha ao baixar o modelo. Baixe manualmente:\n        {url}\n"
            f"      e salve como {dest}"
        )
    part.replace(dest)
    return dest


def resolve_model(model: str | None) -> str:
    """Resolve --model para um caminho concreto (baixando no diretório de modelos)."""
    if model:
        p = Path(model).expanduser()
        if p.exists():
            return str(p)
        if "/" in model or "\\" in model:
            raise SystemExit(f"[X] Modelo não encontrado: {p}")
        # nome simples (ex.: large-v3, large-v3-turbo, ggml-large-v3.bin)
        return str(ensure_model(model if model.endswith(".bin") else f"ggml-{model}.bin"))
    for filename in DEFAULT_MODELS:
        cand = model_dir() / filename
        if cand.exists() and cand.stat().st_size > 1_000_000:
            return str(cand)
    return str(ensure_model(DEFAULT_MODELS[0]))


def normalize_lang(code: str | None) -> str | None:
    """Reduz um código de idioma a 2 letras (pt-BR -> pt); None p/ autodetecção."""
    if code is None:
        return None
    c = code.strip().lower()
    if c in ("", "auto", "none"):
        return None
    return c.replace("_", "-").split("-")[0]


def resolve_prompt(explicit: str | None, language: str | None) -> str:
    """Prompt do usuário (@arquivo ou texto) ou o contexto do idioma (LANG_CONFIG)."""
    if explicit:
        if explicit.startswith("@"):
            return Path(explicit[1:]).expanduser().read_text(encoding="utf-8").strip()
        return explicit
    cfg = LANG_CONFIG.get(normalize_lang(language) or "")
    if cfg and cfg.get("initial_prompt"):
        return cfg["initial_prompt"]
    return DEFAULT_INITIAL_PROMPT


def parse_formats(value: str) -> set[str]:
    valid = {"txt", "srt", "json", "words"}
    out = {f.strip().lower() for f in value.split(",") if f.strip()}
    bad = out - valid
    if bad:
        raise argparse.ArgumentTypeError(
            f"formato(s) inválido(s): {', '.join(sorted(bad))}. Use: txt,srt,json,words"
        )
    return out


# --------------------------------------------------------------------------
# Transcrição
# --------------------------------------------------------------------------

def segment_to_dict(seg, idx: int) -> dict:
    prob = getattr(seg, "probability", None)
    try:
        prob = None if prob != prob else round(float(prob), 3)  # descarta NaN
    except (TypeError, ValueError):
        prob = None
    return {
        "id": idx,
        "start": round(seg.t0 / 100.0, 2),   # whisper.cpp usa centésimos de segundo
        "end": round(seg.t1 / 100.0, 2),
        "text": seg.text.strip(),
        "prob": prob,
    }


def _decode_params(opts: argparse.Namespace) -> dict:
    """Parâmetros comuns de decodificação aceitos pelo pywhispercpp."""
    # whisper.cpp usa None/""/"auto" p/ autodetecção; passar None evita o
    # aviso ruidoso "unknown language 'auto'".
    lang = normalize_lang(opts.language)
    params = dict(
        language=lang,
        n_threads=opts.threads,
        print_progress=False,
        print_realtime=False,
        print_timestamps=False,
        no_context=True,
        initial_prompt=opts.initial_prompt,
        temperature=opts.temperature,
        translate=opts.translate,
    )
    # beam_search espera um dict {beam_size, patience} (não um bool).
    if opts.beam_search:
        params["beam_search"] = {"beam_size": 5, "patience": 1.0}
    return params


def wav_duration(wav: Path) -> float:
    """Duração em segundos de um WAV (no frames / sample rate)."""
    with wave.open(str(wav), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def slice_wav(src: Path, start: float, dur: float, dst: Path) -> None:
    """Recorta [start, start+dur] de um WAV em outro WAV 16 kHz mono."""
    subprocess.run(
        [require_ffmpeg(), "-y", "-loglevel", "error", "-ss", f"{start:.3f}",
         "-t", f"{dur:.3f}", "-i", str(src), "-ac", "1", "-ar", "16000",
         "-acodec", "pcm_s16le", str(dst)],
        check=True,
    )


def collapse_duplicate_runs(segments: list[dict], min_run: int = MIN_DUP_RUN) -> list[dict]:
    """Colapsa sequências de >= min_run segmentos idênticos consecutivos em um só.

    Última linha de defesa: se algo escapou da detecção/retry, evita despejar
    centenas de linhas repetidas na transcrição.
    """
    out: list[dict] = []
    i, n = 0, len(segments)
    while i < n:
        j = i + 1
        while j < n and segments[j]["text"].strip() == segments[i]["text"].strip():
            j += 1
        if j - i >= min_run:
            kept = segments[i]
            removed = j - i - 1
            out.append(kept)
            print(
                f"[!] {removed} segmento(s) repetido(s) colapsado(s) em "
                f"{fmt_short(kept['start'])}: '{kept['text'][:50]}'",
                file=sys.stderr,
            )
        else:
            out.extend(segments[i:j])
        i = j
    return out


def _decode_segments(model, wav: Path, offset: float, opts, *, out: list | None = None):
    """Transcreve um trecho, ABORTANDO assim que detecta uma repetição.

    Retorna (segmentos, loop_start_abs | None). O abort evita decodificar a
    cauda degenerada (o loop costuma se estender até o fim do trecho).
    """
    segs = out if out is not None else []
    state = {"abort": False}

    def on_segment(seg) -> None:
        if state["abort"]:
            return  # ignora o que vier após a detecção
        text = seg.text.strip()
        if not text:
            return
        d = segment_to_dict(seg, len(segs))
        d["start"] = round(d["start"] + offset, 2)
        d["end"] = round(d["end"] + offset, 2)
        segs.append(d)
        if not opts.quiet:
            print(f"[{fmt_short(d['start'])}] {text}", file=sys.stderr, flush=True)
        run = 1
        k = len(segs) - 2
        while k >= 0 and segs[k]["text"].strip() == text:
            run += 1
            k -= 1
        if run >= opts.max_repeat:
            state["abort"] = True

    model.transcribe(
        str(wav),
        token_timestamps=False,
        extract_probability=True,
        new_segment_callback=on_segment,
        abort_callback=lambda: state["abort"],
        **_decode_params(opts),
    )

    if state["abort"] and segs:
        last = segs[-1]["text"].strip()
        k = len(segs) - 1
        while k - 1 >= 0 and segs[k - 1]["text"].strip() == last:
            k -= 1
        loop_start = segs[k]["start"]
        del segs[k + 1:]  # mantém só a 1ª ocorrência
        return segs, loop_start
    return segs, None


def _decode_region(model, wav: Path, start: float, end: float, opts,
                   tmpdir: Path, tag: str, depth: int = 1) -> list[dict]:
    """Decodifica [start, end) em fatias de RETRY_SLICE s, refinando loops."""
    out: list[dict] = []
    cur = start
    while cur < end - 0.05:
        sd = min(RETRY_SLICE, end - cur)
        w = tmpdir / f"{tag}_{int(cur)}.wav"
        slice_wav(wav, cur, sd, w)
        seg, loop_start = _decode_segments(model, w, cur, opts, out=[])
        out.extend(seg)
        if loop_start is None:
            cur += sd
            continue
        sub_end = min(end, cur + sd)
        resume = seg[-1]["end"] if seg else loop_start
        if depth < 5 and (sub_end - resume) >= 10:
            print(f"[!] repetição em {fmt_short(loop_start)}; refinando em fatias menores...",
                  file=sys.stderr)
            out.extend(_decode_region(model, wav, resume, sub_end, opts, tmpdir, tag + "d", depth + 1))
        else:
            print(f"[!] repetição persistente em {fmt_short(loop_start)}; ignorando a cauda.",
                  file=sys.stderr)
        cur = sub_end
    return out


def _decode_words(model, wav: Path, offset: float, opts) -> list[dict]:
    def on_token(seg) -> None:
        if not opts.quiet:
            print(f"[{fmt_short(seg.t0 / 100.0)}] {seg.text.strip()}", file=sys.stderr, flush=True)

    toks = model.transcribe(
        str(wav), token_timestamps=True, max_len=1, split_on_word=True,
        new_segment_callback=on_token, **_decode_params(opts),
    )
    out = []
    for s in toks:
        if not s.text.strip():
            continue
        d = segment_to_dict(s, 0)
        d["start"] = round(d["start"] + offset, 2)
        d["end"] = round(d["end"] + offset, 2)
        out.append(d)
    return out


def _chunk_ranges(total: float, chunk: int) -> list[tuple[float, float]]:
    """Divide [0, total] em trechos de no máximo `chunk` s (chunk<=0 => um só)."""
    size = chunk if (chunk and chunk > 0 and total > chunk) else total
    out, t = [], 0.0
    while t < total - 0.05:
        d = min(size, total - t)
        out.append((round(t, 2), round(d, 2)))
        t += d
    return out


def _chunked_decode(wav: Path, model_path: str, opts: argparse.Namespace,
                    decode_fn, *, label: str = ""):
    """Carrega o modelo e decodifica por trechos, contendo/re-transcrevendo loops.

    - Fatia em blocos de opts.chunk s (contain o runaway ao trecho).
    - Se detecta repetição (>= opts.max_repeat), re-transcreve o trecho em
      fatias de RETRY_SLICE s (quebra o estado degenerativo do decoder).
    - Colapsa sobras como rede de segurança.
    """
    from pywhispercpp.model import Model

    params = _decode_params(opts)
    print(f"[i] carregando modelo: {model_path}", file=sys.stderr)
    model = Model(model_path, redirect_whispercpp_logs_to=None, **params)
    total = wav_duration(wav)
    chunk = opts.chunk if (opts.chunk and opts.chunk > 0) else 0
    out: list[dict] = []
    tmpdir = Path(tempfile.mkdtemp(prefix="voz_chunk_"))
    try:
        for ci, (off, dur) in enumerate(_chunk_ranges(total, chunk), 1):
            cwav = tmpdir / f"c{ci:03d}.wav"
            if dur >= total - 0.05:
                cwav = wav  # não recorta se for o arquivo inteiro
            else:
                slice_wav(wav, off, dur, cwav)
                if not opts.quiet:
                    print(f"[i] trecho {ci} [{fmt_short(off)}..{fmt_short(off + dur)}]{label}...",
                          file=sys.stderr)
            seg, loop_start = _decode_segments(model, cwav, off, opts)
            out.extend(seg)
            if loop_start is not None:
                end = off + dur
                resume = seg[-1]["end"] if seg else loop_start
                print(f"[!] loop em {fmt_short(loop_start)} (trecho {ci}); "
                      f"re-transcrevendo de {fmt_short(resume)} ate {fmt_short(end)}...",
                      file=sys.stderr)
                out.extend(_decode_region(model, wav, resume, end, opts, tmpdir, f"c{ci:03d}_d"))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    if opts.chunk:
        out = collapse_duplicate_runs(out)
    for i, d in enumerate(out):
        d["id"] = i
    return out


def transcribe_file(wav: Path, model_path: str, opts: argparse.Namespace) -> list[dict]:
    """Transcrição robusta (por trechos, anti-loop)."""
    return _chunked_decode(wav, model_path, opts, _decode_segments)


def transcribe_words(wav: Path, model_path: str, opts: argparse.Namespace) -> list[dict]:
    """Segundo passe: timestamps por palavra (anti-loop, por trechos)."""
    print("[i] segundo passe: timestamps por palavra (--words)...", file=sys.stderr)
    return _chunked_decode(wav, model_path, opts, _decode_words, label=" (palavras)")


# --------------------------------------------------------------------------
# Diarização (quem falou / quantas pessoas) — sherpa-onnx
# --------------------------------------------------------------------------

def _diar_dir() -> Path:
    return model_dir() / DIAR_DIR_NAME


def ensure_diarization_models() -> tuple[Path, Path]:
    """Garante os modelos ONNX de diarização em model/diarization/ (baixa se faltar)."""
    d = _diar_dir()
    d.mkdir(parents=True, exist_ok=True)
    seg = d / DIAR_SEG_REL
    emb = d / DIAR_EMB_REL
    if not seg.exists():
        tar = d / "seg.tar.bz2"
        print("[i] baixando modelo de segmentação (diarização)...", file=sys.stderr)
        if subprocess.run(["curl", "-L", "--fail", "-o", str(tar), DIAR_SEG_URL]).returncode != 0:
            raise SystemExit(f"[X] Falha ao baixar: {DIAR_SEG_URL}")
        subprocess.run(["tar", "xf", str(tar), "-C", str(d)], check=True)
        tar.unlink(missing_ok=True)
    if not emb.exists():
        print("[i] baixando modelo de embedding de locutor (diarização)...", file=sys.stderr)
        if subprocess.run(["curl", "-L", "--fail", "-o", str(emb), DIAR_EMB_URL]).returncode != 0:
            raise SystemExit(f"[X] Falha ao baixar: {DIAR_EMB_URL}")
    if not seg.exists() or not emb.exists():
        raise SystemExit("[X] Modelos de diarização indisponíveis.")
    return seg, emb


def diarize(wav: Path, opts: argparse.Namespace) -> list[dict]:
    """Diariza o áudio e retorna [{start, end, speaker}]; imprime o nº de falantes.

    Detecta o número de locutores automaticamente (num_clusters=-1), a menos que
    --num-speakers seja informado. O limiar de agrupamento é --diar-threshold.
    """
    try:
        import numpy as np
        import sherpa_onnx
    except ImportError:
        raise SystemExit(
            "[X] Diarização requer sherpa-onnx (e numpy).\n"
            "      Instale no venv:  venv/bin/pip install sherpa-onnx numpy"
        )
    seg_model, emb_model = ensure_diarization_models()
    cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(seg_model))
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(emb_model), num_threads=opts.threads
        ),
        clustering=sherpa_onnx.FastClusteringConfig(
            num_clusters=opts.num_speakers, threshold=opts.diar_threshold
        ),
        min_duration_on=DIAR_MIN_ON, min_duration_off=DIAR_MIN_OFF,
    )
    if not cfg.validate():
        raise SystemExit("[X] Configuração de diarização inválida.")
    sd = sherpa_onnx.OfflineSpeakerDiarization(cfg)

    with wave.open(str(wav)) as wf:
        sr = wf.getframerate()
        if sr != sd.sample_rate:
            raise SystemExit(f"[X] Diarização espera {sd.sample_rate} Hz, recebeu {sr} Hz.")
        samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        samples = samples.astype(np.float32) / 32768.0

    print("[i] diarizando (identificando falantes)...", file=sys.stderr)
    res = sd.process(samples).sort_by_start_time()
    dia = [{"start": round(s.start, 2), "end": round(s.end, 2),
            "speaker": f"Falante {s.speaker + 1}"} for s in res]

    # Renomeia os rótulos (Falante 1..N) para nomes reais, se fornecidos via
    # --speaker-names. O agrupamento do sherpa-onnx é arbitrário (cluster 0 pode
    # ser qualquer pessoa), então, por padrão, ORDENAMOS os clusters pelo início
    # da 1ª fala e aplicamos os nomes nessa ordem (ordem de apresentação).
    if opts.speaker_names:
        idx: dict[int, float] = {}
        for d in dia:
            k = int(d["speaker"].split()[-1]) - 1
            idx[k] = min(idx.get(k, 1e18), d["start"])
        ordered = [k for k, _ in sorted(idx.items(), key=lambda kv: kv[1])]
        if len(opts.speaker_names) != len(ordered):
            print(f"[!] --speaker-names tem {len(opts.speaker_names)} nome(s), mas foram "
                  f"detectados {len(ordered)} falante(s). Emparelhando por ordem de fala; "
                  f"os excedentes viram 'Falante N'.", file=sys.stderr)
        remap = {f"Falante {k + 1}": (opts.speaker_names[i] if i < len(opts.speaker_names)
                                       else f"Falante {k + 1}")
                 for i, k in enumerate(ordered)}
        for d in dia:
            d["speaker"] = remap.get(d["speaker"], d["speaker"])

    names = sorted({d["speaker"] for d in dia})
    print(f"[i] {len(names)} falante(s) detectado(s): {', '.join(names)}", file=sys.stderr)
    return dia


def assign_speakers(segments: list[dict], dia: list[dict], unknown: str = "Falante ?") -> list[dict]:
    """Atribui a cada segmento o locutor com maior sobreposição temporal."""
    for seg in segments:
        best, best_ov = None, 0.0
        for d in dia:
            ov = min(seg["end"], d["end"]) - max(seg["start"], d["start"])
            if ov > best_ov:
                best_ov, best = ov, d["speaker"]
        if best is None and dia:  # sem sobreposição: locutor temporalmente mais próximo
            mid = (seg["start"] + seg["end"]) / 2
            best = min(dia, key=lambda d: abs((d["start"] + d["end"]) / 2 - mid))["speaker"]
        seg["speaker"] = best or unknown
    return segments


def speaker_durations(segments: list[dict]) -> dict[str, float]:
    """Tempo total de fala por locutor (segundos)."""
    out: dict[str, float] = {}
    for s in segments:
        spk = s.get("speaker")
        if spk:
            out[spk] = out.get(spk, 0.0) + (s["end"] - s["start"])
    return out


# --------------------------------------------------------------------------
# Escrita das saídas
# --------------------------------------------------------------------------

def write_outputs(prefix: Path, segments: list[dict], words: list[dict] | None,
                  opts: argparse.Namespace, dia_segments: list[dict] | None = None) -> list[Path]:
    written: list[Path] = []
    prefix.parent.mkdir(parents=True, exist_ok=True)
    fmts = opts.formats

    if "txt" in fmts:
        lines = []
        for s in segments:
            if opts.no_timestamps:
                lines.append(s["text"])
            else:
                spk = f"{s['speaker']}: " if s.get("speaker") else ""
                lines.append(f"[{fmt_clock(s['start'])} - {fmt_clock(s['end'])}] {spk}{s['text']}")
        p = prefix.with_suffix(".txt")
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(p)

    if "srt" in fmts:
        blocks = []
        for i, s in enumerate(segments, 1):
            spk = f"{s['speaker']}: " if s.get("speaker") else ""
            blocks.append(
                f"{i}\n{fmt_srt(s['start'])} --> {fmt_srt(s['end'])}\n{spk}{s['text']}\n"
            )
        p = prefix.with_suffix(".srt")
        p.write_text("\n".join(blocks), encoding="utf-8")
        written.append(p)

    if "json" in fmts:
        durs = speaker_durations(segments) if opts.diarize else {}
        payload = {
            "meta": {
                "audio_prefix": str(prefix),
                "language": opts.language,
                "model": opts.model_resolved,
                "align_model": (LANG_CONFIG.get(normalize_lang(opts.language) or "") or {}).get("align_model"),
                "initial_prompt": opts.initial_prompt,
                "translate": opts.translate,
                "beam_search": opts.beam_search,
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            },
            "segments": segments,
        }
        if opts.diarize:
            payload["meta"]["num_speakers"] = len(durs)
            payload["meta"]["speaker_durations_sec"] = {k: round(v, 1) for k, v in durs.items()}
            payload["meta"]["speaker_names"] = opts.speaker_names or None
            payload["diarization"] = dia_segments
        if words is not None:
            payload["words"] = words
        p = prefix.with_suffix(".json")
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        written.append(p)

    if words is not None and "words" in fmts:
        p = prefix.with_suffix(".words.json")
        p.write_text(json.dumps(words, ensure_ascii=False, indent=2), encoding="utf-8")
        written.append(p)

    return written


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=APP_NAME,
        description=(
            "Transcreve áudio/vídeo em texto com timestamps (Whisper large-v3 via "
            "whisper.cpp/Metal). Sem argumentos, transcreve o único áudio da pasta atual."
        ),
        epilog=(
            "exemplos:\n"
            f"  ./{APP_NAME}                                  # áudio da pasta\n"
            f"  ./{APP_NAME} podcast.m4a                       # arquivo explícito\n"
            f"  ./{APP_NAME} aula.mp4 -l pt --words            # idioma explícito (pt)\n"
            f"  VOZ_LANGUAGE=en ./{APP_NAME} talk.mp4          # idioma via variável de shell\n"
            f"  ./{APP_NAME} a.wav -o out/transcricao -f srt,txt\n"
            f"  ./{APP_NAME} a.mp3 -m large-v3-turbo --beam-search\n"
            f"  ./{APP_NAME} a.m4a --initial-prompt @contexto.txt --normalize\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    p.add_argument("audio", nargs="?", type=Path, metavar="AUDIO",
                   help="arquivo de áudio/vídeo. Omitido: usa o único áudio da pasta atual.")

    g = p.add_argument_group("entrada e motor")
    g.add_argument("-l", "--language", default=DEFAULT_LANGUAGE,
                   help="idioma ISO-639-1 (padrão: pt, ou VOZ_LANGUAGE). "
                        "Use 'auto' p/ detectar sozinho. Ex.: -l en")
    g.add_argument("-m", "--model", default=None,
                   help="modelo: nome (ex.: large-v3) ou caminho .bin. "
                        "Baixado para ./model na 1ª vez. Padrão: ggml-large-v3.bin.")
    g.add_argument("--translate", action="store_true",
                   help="traduz para inglês em vez de transcrever no idioma original.")

    g = p.add_argument_group("qualidade (afeta tempo)")
    g.add_argument("--beam-search", action="store_true",
                   help="busca em feixe: um pouco mais preciso, porém mais lento.")
    g.add_argument("--temperature", type=float, default=0.0,
                   help="temperatura de amostragem (padrão: 0.0 = determinístico).")
    g.add_argument("--initial-prompt", default=None, metavar="TEXTO",
                   help="contexto inicial (nomes, siglas, termos do áudio). "
                        "Use '@arquivo.txt' para ler de um arquivo.")

    g = p.add_argument_group("pré-processamento (ffmpeg)")
    g.add_argument("--no-preprocess", action="store_true",
                   help="não aplica filtros de voz (só resample p/ 16 kHz mono).")
    g.add_argument("--normalize", action="store_true",
                   help="aplica dynaudnorm (equilibra vozes fracas/altas).")
    g.add_argument("--keep-wav", action="store_true",
                   help="mantém o WAV 16 kHz pré-processado ao lado do áudio (útil p/ depurar).")

    g = p.add_argument_group("saída")
    g.add_argument("-o", "--output", default=None, metavar="PREFIXO",
                   help="prefixo/caminho base das saídas (padrão: nome do áudio, na mesma pasta).")
    g.add_argument("-f", "--formats", type=parse_formats, default={"txt", "srt", "json"},
                   metavar="txt,srt,json,words",
                   help="saídas a gerar (padrão: txt,srt,json).")
    g.add_argument("--words", action="store_true",
                   help="faz 2º passe p/ gerar timestamps por palavra (.words.json).")
    g.add_argument("--no-timestamps", action="store_true",
                   help="no .txt, escreve texto puro sem os marcadores [início - fim].")
    g.add_argument("--overwrite", action="store_true",
                   help="sobrescreve saídas existentes (padrão: recusa e avisa).")

    g = p.add_argument_group("diarização (quem falou / quantas pessoas)")
    g.add_argument("--diarize", action="store_true",
                   help="identifica os falantes e prefixa cada linha com o locutor "
                        "(usa sherpa-onnx; baixa os modelos na 1ª vez).")
    g.add_argument("--num-speakers", type=int, default=-1, metavar="N",
                   help="nº fixo de falantes (padrão: -1 = detectar automaticamente).")
    g.add_argument("--diar-threshold", type=float, default=DIAR_THRESHOLD, metavar="T",
                   help=f"limiar de agrupamento de locutores (padrão: {DIAR_THRESHOLD}; "
                        "maior = menos falantes).")
    g.add_argument("--speaker-names", default=None, metavar="N1,N2,...",
                   type=lambda s: [x.strip() for x in s.split(",") if x.strip()],
                   help="nomes reais dos falantes, na ordem de apresentação (1ª fala), "
                        "separados por vírgula. Ex.: --speaker-names \"Felipe,Flávio,Camanzi,Boris\". "
                        "Dica: use junto com --num-speakers para fixar a quantidade.")

    g = p.add_argument_group("robustez (anti-loop)")
    g.add_argument("--chunk", type=int, default=CHUNK_SEC, metavar="SEG",
                   help=f"fatia o áudio em trechos de N s p/ conter loops de repetição "
                        f"(padrão: {CHUNK_SEC}; 0 desativa).")
    g.add_argument("--first-chunk", action="store_true",
                   help="processa apenas o 1º trecho (--chunk), incluindo transcrição e "
                        "diarização. Útil p/ identificar falantes e definir --speaker-names "
                        "antes de rodar o áudio inteiro.")
    g.add_argument("--max-repeat", type=int, default=MAX_REPEAT_RUN, metavar="N",
                   help=f"nº de segmentos idênticos consecutivos que dispara "
                        f"re-transcrição do trecho (padrão: {MAX_REPEAT_RUN}).")

    g = p.add_argument_group("geral")
    g.add_argument("-t", "--threads", type=int, default=None,
                   help="nº de threads de CPU (padrão: nº de núcleos). O grosso do "
                        "trabalho roda na GPU (Metal); --threads afeta só o lado CPU.")
    g.add_argument("-q", "--quiet", action="store_true",
                   help="sem log de segmentos ao vivo no stderr.")
    return p


def main(argv: list[str] | None = None) -> int:
    opts = build_parser().parse_args(argv)  # --help funciona sem o motor

    # Resolve entrada.
    audio = (opts.audio or find_audio_in_cwd()).expanduser()
    if not audio.exists():
        raise SystemExit(f"[X] Arquivo não encontrado: {audio}")

    # Resolve saída e proteção contra sobrescrita.
    prefix = Path(opts.output).expanduser() if opts.output else audio.with_suffix("")
    opts.model_resolved = resolve_model(opts.model)
    opts.initial_prompt = resolve_prompt(opts.initial_prompt, opts.language)
    opts.threads = opts.threads or (os.cpu_count() or 4)

    if "words" in opts.formats:
        opts.words = True
    existing = [
        prefix.with_suffix("." + ext)
        for ext in ("txt", "srt", "json", "words.json")
        if prefix.with_suffix("." + ext).exists()
    ]
    if existing and not opts.overwrite:
        lista = "\n".join(f"      - {p}" for p in existing)
        raise SystemExit(
            f"[X] Saída já existe (use --overwrite para substituir):\n{lista}"
        )

    # Só agora exigimos o motor (assim --help e erros de argumento funcionam sempre).
    ensure_engine()

    t0 = time.time()
    print(f"[i] início: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t0))}", file=sys.stderr)
    tmpdir = tempfile.mkdtemp(prefix="voz_")
    try:
        wav = Path(tmpdir) / (audio.stem + ".16k.wav")
        if opts.no_preprocess:
            print("[i] pulando filtros de voz (só resample 16 kHz mono).", file=sys.stderr)
        preprocess_audio(audio, wav, normalize=opts.normalize, filters=not opts.no_preprocess)
        print(f"[i] áudio pronto: {wav.name}", file=sys.stderr)

        if opts.first_chunk:
            total = wav_duration(wav)
            if opts.chunk and opts.chunk > 0 and opts.chunk < total - 0.05:
                first_wav = Path(tmpdir) / (audio.stem + ".chunk1.16k.wav")
                slice_wav(wav, 0.0, opts.chunk, first_wav)
                wav = first_wav
                print(
                    f"[i] --first-chunk ativo: processando apenas [0s..{fmt_short(opts.chunk)}] "
                    f"de {fmt_short(total)}.",
                    file=sys.stderr,
                )
            else:
                print(
                    f"[i] --first-chunk ativo: áudio ({fmt_short(total)}) menor ou igual a "
                    f"--chunk ({opts.chunk}s); processando inteiro.",
                    file=sys.stderr,
                )

        print(f"[i] transcrevendo ({audio.name}, idioma={opts.language})...", file=sys.stderr)
        segments = transcribe_file(wav, opts.model_resolved, opts)
        if not segments:
            raise SystemExit("[X] Nenhuma fala detectada no áudio.")

        words = None
        if opts.words:
            words = transcribe_words(wav, opts.model_resolved, opts)

        dia_segments = None
        if opts.diarize:
            dia_segments = diarize(wav, opts)
            assign_speakers(segments, dia_segments)
            durs = speaker_durations(segments)
            resumo = " | ".join(
                f"{k}: {fmt_short(v)}" for k, v in sorted(durs.items(), key=lambda x: -x[1])
            )
            print(f"[i] {len(durs)} falante(s). Tempo de fala -> {resumo}", file=sys.stderr)

        if opts.keep_wav:
            keep = audio.with_suffix(".16k.wav")
            shutil.copy2(wav, keep)
            print(f"[i] WAV pré-processado mantido em {keep}", file=sys.stderr)

        written = write_outputs(prefix, segments, words, opts, dia_segments)
    finally:
        if not opts.keep_wav:
            shutil.rmtree(tmpdir, ignore_errors=True)

    t1 = time.time()
    dur = t1 - t0
    total_speech = segments[-1]["end"] if segments else 0.0
    print(
        f"\n[ok] {len(segments)} segmentos"
        f"{f' / {len(words)} palavras' if words else ''} "
        f"em {fmt_short(dur)} (áudio ~{fmt_short(total_speech)}).",
        file=sys.stderr,
    )
    for p in written:
        print(f"[ok] {p}", file=sys.stderr)
    print(
        f"[i] fim: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t1))} "
        f"(tempo total: {fmt_short(dur)})",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[!] Interrompido pelo usuário.", file=sys.stderr)
        sys.exit(130)
