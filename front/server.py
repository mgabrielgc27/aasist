import argparse
import base64
import io
import json
import os
import subprocess
import sys
import tempfile
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from PIL import Image, ImageDraw
from scipy.signal import resample_poly, stft
from werkzeug.serving import make_server
from werkzeug.wrappers import Request, Response

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "config" / "AASIST-L.conf"
TARGET_SR = 16000
SPEC_SR = 32000
MAX_SAMP = 64600

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_utils import pad  # noqa: E402
from models.AASIST import Model  # noqa: E402


def load_model():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_path = PROJECT_ROOT / config["model_path"]
    model = Model(config["model_config"]).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model, device


def decode_audio(file_bytes: bytes, filename: str) -> tuple[np.ndarray, int]:
    suffix = Path(filename or "audio.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_in:
        tmp_in.write(file_bytes)
        in_path = tmp_in.name

    wav_path = None
    try:
        try:
            data, orig_sr = sf.read(in_path, dtype="float32")
        except Exception:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
                wav_path = tmp_wav.name
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    in_path,
                    "-ac",
                    "1",
                    "-f",
                    "wav",
                    wav_path,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            if proc.returncode != 0:
                err_msg = proc.stderr.decode("utf-8", errors="ignore").strip()
                raise ValueError(f"Não foi possível decodificar o áudio: {err_msg or 'formato inválido'}")
            data, orig_sr = sf.read(wav_path, dtype="float32")
    finally:
        if os.path.exists(in_path):
            os.remove(in_path)
        if wav_path and os.path.exists(wav_path):
            os.remove(wav_path)

    if data.size == 0:
        raise ValueError("O arquivo de áudio está vazio.")

    if data.ndim > 1:
        data = np.mean(data, axis=1)

    return np.asarray(data, dtype=np.float32), int(orig_sr)


def resample_audio(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return audio
    g = gcd(dst_sr, src_sr)
    return resample_poly(audio, dst_sr // g, src_sr // g).astype(np.float32)


def _inferno_lut() -> np.ndarray:
    anchors = np.array(
        [
            [0, 0, 4],
            [40, 11, 84],
            [101, 21, 110],
            [159, 42, 99],
            [212, 72, 66],
            [245, 125, 21],
            [250, 193, 39],
            [252, 255, 164],
        ],
        dtype=np.float32,
    )
    xp = np.linspace(0, 255, len(anchors))
    x = np.arange(256, dtype=np.float32)
    lut = np.stack([np.interp(x, xp, anchors[:, c]) for c in range(3)], axis=1)
    return np.clip(lut, 0, 255).astype(np.uint8)


COLORMAP_LUT = _inferno_lut()


def generate_spectrogram_png_b64(audio: np.ndarray, sr: int = SPEC_SR) -> str:
    nperseg = min(1024, len(audio))
    if nperseg < 32:
        audio = np.pad(audio, (0, 32 - len(audio)))
        nperseg = 32
    noverlap = int(nperseg * 0.75)

    _, _, zxx = stft(audio, fs=sr, nperseg=nperseg, noverlap=noverlap, nfft=1024)
    mag_db = 20.0 * np.log10(np.abs(zxx) + 1e-8)

    max_db = float(np.max(mag_db))
    min_db = max_db - 80.0
    norm = np.clip((mag_db - min_db) / 80.0, 0.0, 1.0)
    idx = (norm * 255.0).astype(np.uint8)
    rgb = COLORMAP_LUT[idx]

    # Flip vertically so 0 kHz is at the bottom
    rgb = np.flipud(rgb)

    plot_w, plot_h = 680, 260
    spec_img = Image.fromarray(rgb, mode="RGB").resize((plot_w, plot_h), Image.Resampling.BILINEAR)

    pad_left, pad_right, pad_top, pad_bottom = 56, 16, 14, 28
    canvas = Image.new("RGB", (plot_w + pad_left + pad_right, plot_h + pad_top + pad_bottom), (255, 255, 255))
    canvas.paste(spec_img, (pad_left, pad_top))

    draw = ImageDraw.Draw(canvas)
    draw.rectangle([pad_left - 1, pad_top - 1, pad_left + plot_w, pad_top + plot_h], outline=(60, 60, 60))

    # Y-axis labels (0 kHz to 16 kHz)
    for frac, label in [(0.0, "16 kHz"), (0.25, "12 kHz"), (0.5, "8 kHz"), (0.75, "4 kHz"), (1.0, "0 kHz")]:
        y = int(pad_top + frac * plot_h)
        draw.line([(pad_left - 4, y), (pad_left - 1, y)], fill=(60, 60, 60))
        draw.text((6, max(0, y - 6)), label, fill=(30, 30, 30))

    # X-axis labels (time in seconds)
    duration = len(audio) / float(sr)
    for frac in [0.0, 0.5, 1.0]:
        x = int(pad_left + frac * (plot_w - 1))
        t_label = f"{duration * frac:.2f}s"
        draw.line([(x, pad_top + plot_h), (x, pad_top + plot_h + 4)], fill=(60, 60, 60))
        tx = x - (24 if frac == 1.0 else (12 if frac == 0.5 else 0))
        draw.text((tx, pad_top + plot_h + 7), t_label, fill=(30, 30, 30))

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def predict_audio(model, device: str, audio: np.ndarray) -> dict:
    padded = pad(audio, MAX_SAMP)
    x_tensor = torch.tensor(padded, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.inference_mode():
        _, out = model(x_tensor)
        probs = torch.softmax(out, dim=1)[0].cpu().numpy()
        logits = out[0].cpu().numpy()

    prob_fake = float(probs[0])
    prob_real = float(probs[1])
    is_real = prob_real >= prob_fake

    return {
        "prediction": "Real" if is_real else "Deepfake",
        "is_real": is_real,
        "confidence": prob_real if is_real else prob_fake,
        "prob_real": prob_real,
        "prob_fake": prob_fake,
        "logits": {
            "spoof": float(logits[0]),
            "bonafide": float(logits[1]),
        },
    }


def create_app():
    model, device = load_model()
    print(f"Modelo AASIST-L carregado em: {device}")

    def app(environ, start_response):
        req = Request(environ)

        if req.method == "GET" and req.path in ("/", "/index.html"):
            html = (FRONT_DIR / "index.html").read_text(encoding="utf-8")
            resp = Response(html, mimetype="text/html; charset=utf-8")
            return resp(environ, start_response)

        if req.method == "GET" and req.path == "/app.js":
            js = (FRONT_DIR / "app.js").read_text(encoding="utf-8")
            resp = Response(js, mimetype="application/javascript; charset=utf-8")
            return resp(environ, start_response)

        if req.method == "POST" and req.path == "/api/analyze":
            uploaded = req.files.get("audio")
            if uploaded is None or not uploaded.filename:
                resp = Response(
                    json.dumps({"error": "Nenhum arquivo de áudio enviado."}),
                    status=400,
                    mimetype="application/json; charset=utf-8",
                )
                return resp(environ, start_response)

            try:
                raw_bytes = uploaded.read()
                audio_orig, orig_sr = decode_audio(raw_bytes, uploaded.filename)
                audio_16k = resample_audio(audio_orig, orig_sr, TARGET_SR)
                audio_32k = resample_audio(audio_orig, orig_sr, SPEC_SR)
                result = predict_audio(model, device, audio_16k)
                spec_b64 = generate_spectrogram_png_b64(audio_32k, SPEC_SR)

                payload = {
                    **result,
                    "filename": uploaded.filename,
                    "duration_sec": round(len(audio_16k) / float(TARGET_SR), 3),
                    "original_sample_rate": orig_sr,
                    "model": "AASIST-L",
                    "spectrogram": f"data:image/png;base64,{spec_b64}",
                }
                resp = Response(
                    json.dumps(payload),
                    status=200,
                    mimetype="application/json; charset=utf-8",
                )
            except Exception as exc:
                resp = Response(
                    json.dumps({"error": str(exc)}),
                    status=400,
                    mimetype="application/json; charset=utf-8",
                )
            return resp(environ, start_response)

        resp = Response("Not Found", status=404, mimetype="text/plain")
        return resp(environ, start_response)

    return app


def main():
    parser = argparse.ArgumentParser(description="Servidor web simples para detecção de deepfake com AASIST-L.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    app = create_app()
    server = make_server(args.host, args.port, app, threaded=True)
    print(f"Servidor rodando em http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
