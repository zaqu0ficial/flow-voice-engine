"""Local Brazilian Portuguese TTS proof of concept using Paradee-8M Pt-BR.

The input text is processed locally. The only network activity on first run is
downloading the public model/config files from Hugging Face into its local cache.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from huggingface_hub import hf_hub_download
from misaki.espeak import EspeakG2P

MODEL_REPO = "eraldohug/Paradee-8M-PtBr"
MODEL_FILE = "onnx/paradee_alex_int8.onnx"
CONFIG_FILE = "config.json"
SAMPLE_RATE = 24_000


def load_assets() -> tuple[ort.InferenceSession, dict[str, int]]:
    print("Preparando o modelo Paradee-8M PT-BR (voz masculina Alex)...")
    model_path = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE)
    config_path = hf_hub_download(repo_id=MODEL_REPO, filename=CONFIG_FILE)

    with Path(config_path).open("r", encoding="utf-8") as file:
        config = json.load(file)

    vocab = config["vocab"]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 0
    session = ort.InferenceSession(
        model_path,
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    return session, vocab


def synthesize(
    text: str,
    session: ort.InferenceSession,
    vocab: dict[str, int],
    speed: float = 1.0,
) -> np.ndarray:
    if not text.strip():
        raise ValueError("Digite uma frase para gerar o áudio.")
    if not 0.7 <= speed <= 1.3:
        raise ValueError("A velocidade deve ficar entre 0.7 e 1.3.")

    phonemizer = EspeakG2P(language="pt-br")
    phonemes, _ = phonemizer(text.strip())
    unknown = sorted({char for char in phonemes if char not in vocab})
    if unknown:
        print(
            "Aviso: alguns símbolos fonéticos não existem no vocabulário "
            f"do modelo e serão ignorados: {''.join(unknown)}"
        )

    token_ids = [0]
    token_ids.extend(vocab[char] for char in phonemes if char in vocab)
    token_ids.append(0)
    if len(token_ids) <= 2:
        raise ValueError("Não foi possível converter o texto em fonemas.")
    if len(token_ids) > 512:
        raise ValueError(
            "Texto muito longo para uma única geração. "
            "Divida em frases menores (limite de 512 tokens fonéticos)."
        )

    input_ids = np.asarray([token_ids], dtype=np.int64)
    speed_input = np.asarray([speed], dtype=np.float32)
    waveform = session.run(
        None,
        {"input_ids": input_ids, "speed": speed_input},
    )[0][0]
    return np.asarray(waveform, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Gera fala em português brasileiro localmente, sem API de TTS."
    )
    parser.add_argument("text", help="Texto que será convertido em fala.")
    parser.add_argument(
        "--output",
        default="flow-voice-test.wav",
        help="Caminho do arquivo WAV de saída (padrão: flow-voice-test.wav).",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=0.96,
        help="Velocidade da fala entre 0.7 e 1.3 (padrão: 0.96).",
    )
    args = parser.parse_args()

    session, vocab = load_assets()
    audio = synthesize(args.text, session, vocab, args.speed)
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), audio, SAMPLE_RATE, subtype="PCM_16")
    duration = len(audio) / SAMPLE_RATE
    print(f"Áudio gerado: {output_path}")
    print(f"Duração: {duration:.2f}s | Amostragem: {SAMPLE_RATE} Hz")
    print("Processamento de voz executado localmente; nenhuma API de TTS foi chamada.")


if __name__ == "__main__":
    main()
