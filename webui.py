"""Gradio web UI for UniPASE (https://github.com/xiaobin-rong/unipase).

Lives in the launcher folder so the cloned `app` repo stays untouched.
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.join(ROOT, "app")
CKPT_DIR = os.path.join(APP_DIR, "ckpt")
OUT_DIR = os.path.join(ROOT, "outputs")
sys.path.insert(0, APP_DIR)

import numpy as np
import soundfile as sf
import librosa
import torch
import gradio as gr

from models.unipase import UniPASE

SEG_SEC = 8   # segment length used by the official long-form inference
HOP_SEC = 4   # hop between segments (4 s overlap, cross-faded)
SR_CHOICES = ["Same as input", "16000", "22050", "24000", "32000", "44100", "48000"]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[UniPASE] Loading model on {DEVICE} ...")
MODEL = UniPASE(
    dewavlm_ckpt_path=os.path.join(CKPT_DIR, "DeWavLM-Omni.pt"),
    adapter_ckpt_path=os.path.join(CKPT_DIR, "Adapter.pt"),
    vocoder_ckpt_path=os.path.join(CKPT_DIR, "Vocoder_DWO-L1.pt"),
    postnet_ckpt_path=os.path.join(CKPT_DIR, "PostNet.pt"),
).to(DEVICE).eval()
# warm-up pass so the first real request is not slowed down by CUDA kernel setup
with torch.inference_mode():
    for _sr in (16000, 44100):
        MODEL(torch.zeros(1, _sr * 2, device=DEVICE), sr_in=_sr, sr_out=48000)


def _fade(n, ramp_in, ramp_out):
    w = np.ones(n, dtype=np.float32)
    if ramp_in > 0:
        r = min(ramp_in, n)
        w[:r] = np.linspace(1e-3, 1.0, r, dtype=np.float32)
    if ramp_out > 0:
        r = min(ramp_out, n)
        w[n - r:] = np.minimum(w[n - r:], np.linspace(1.0, 1e-3, r, dtype=np.float32))
    return w


@torch.inference_mode()
def enhance_channel(x, sr, sr_out, plc, progress=None):
    """Enhance one mono channel; long audio is split into overlapping 8 s segments."""
    n = len(x)
    out_len = int(round(n * sr_out / sr))
    seg, hop = SEG_SEC * sr, HOP_SEC * sr

    def run(chunk):
        t = torch.from_numpy(np.ascontiguousarray(chunk, dtype=np.float32))[None].to(DEVICE)
        return MODEL(t, sr_in=sr, sr_out=sr_out, enable_plc=plc)[0].float().cpu().numpy()

    if n <= seg + 2 * sr:
        return run(x)[:out_len]

    starts = list(range(0, n - seg + 1, hop))
    if starts[-1] + seg < n:
        starts.append(n - seg)
    ovl = int(round((seg - hop) * sr_out / sr))
    out = np.zeros(out_len, dtype=np.float32)
    wsum = np.zeros(out_len, dtype=np.float32)
    for i, s in enumerate(starts):
        if progress is not None:
            progress((i + 1) / len(starts))
        y = run(x[s:s + seg])
        o = int(round(s * sr_out / sr))
        L = min(len(y), out_len - o)
        w = _fade(L, ovl if i > 0 else 0, ovl if i < len(starts) - 1 else 0)
        out[o:o + L] += y[:L] * w
        wsum[o:o + L] += w
    return out / np.maximum(wsum, 1e-6)


def enhance_file(path, out_sr, plc, keep_stereo, out_dir, progress=None):
    audio, sr = librosa.load(path, sr=None, mono=False)
    audio = np.atleast_2d(audio).astype(np.float32)  # (C, T)
    if not keep_stereo and audio.shape[0] > 1:
        audio = audio.mean(axis=0, keepdims=True)
    sr_out = sr if out_sr in (None, "", SR_CHOICES[0]) else int(out_sr)

    chans = []
    for c, ch in enumerate(audio):
        cb = None
        if progress is not None:
            cb = lambda f, c=c: progress((c + f) / len(audio), desc=f"Channel {c + 1}/{len(audio)}")
        y = enhance_channel(ch, sr, sr_out, plc, cb)
        # match the input peak level, like the official inference script
        y = y / (np.max(np.abs(y)) + 1e-8) * np.max(np.abs(ch))
        chans.append(y)
    n = min(len(y) for y in chans)
    y = np.clip(np.stack([c[:n] for c in chans], axis=-1), -1.0, 1.0)

    os.makedirs(out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(path))[0]
    out_path = os.path.join(out_dir, f"{base}_unipase.wav")
    sf.write(out_path, y.squeeze(-1) if y.shape[-1] == 1 else y, sr_out)
    return out_path


def run_single(audio_path, out_sr, plc, keep_stereo, progress=gr.Progress()):
    if not audio_path:
        raise gr.Error("Please upload or record an audio file.")
    out_dir = os.path.join(OUT_DIR, time.strftime("%Y%m%d-%H%M%S"))
    return enhance_file(audio_path, out_sr, plc, keep_stereo, out_dir, progress)


def run_batch(files, out_sr, plc, keep_stereo, progress=gr.Progress()):
    if not files:
        raise gr.Error("Please add one or more audio files.")
    out_dir = os.path.join(OUT_DIR, time.strftime("%Y%m%d-%H%M%S"))
    outputs = []
    for i, f in enumerate(files):
        path = f if isinstance(f, str) else f.name
        progress(i / len(files), desc=f"{os.path.basename(path)} ({i + 1}/{len(files)})")
        outputs.append(enhance_file(path, out_sr, plc, keep_stereo, out_dir))
    return outputs


def options():
    out_sr = gr.Dropdown(SR_CHOICES, value=SR_CHOICES[0], label="Output sample rate",
                         info="Above 16 kHz, the PostNet performs bandwidth extension up to 48 kHz.")
    plc = gr.Checkbox(value=True, label="Packet loss concealment",
                      info="Fill in dropouts/gaps (e.g. VoIP packet loss).")
    stereo = gr.Checkbox(value=False, label="Keep stereo",
                         info="Process each channel separately instead of mixing to mono.")
    return out_sr, plc, stereo


with gr.Blocks(title="UniPASE") as demo:
    gr.Markdown(
        "# UniPASE — universal speech restoration\n"
        "Removes noise, reverberation, clipping and codec artifacts, conceals packet loss, "
        "and restores bandwidth of **speech** recordings. "
        f"Running on **{DEVICE}**. Results are also saved to the `outputs` folder."
    )
    with gr.Tab("Single file"):
        with gr.Row():
            with gr.Column():
                inp = gr.Audio(type="filepath", label="Degraded speech", sources=["upload", "microphone"])
                o1 = options()
                btn = gr.Button("Restore", variant="primary")
            with gr.Column():
                out = gr.Audio(type="filepath", label="Restored speech", interactive=False)
        btn.click(run_single, [inp, *o1], out, api_name="enhance")
        examples_dir = os.path.join(APP_DIR, "audio", "noisy")
        if os.path.isdir(examples_dir):
            ex = sorted(os.path.join(examples_dir, f) for f in os.listdir(examples_dir)
                        if f.lower().endswith((".wav", ".flac", ".mp3")))
            if ex:
                gr.Examples([[e] for e in ex], inputs=[inp], label="Examples from the UniPASE repo")
    with gr.Tab("Batch"):
        with gr.Row():
            with gr.Column():
                files = gr.File(file_count="multiple", file_types=["audio"], label="Audio files")
                o2 = options()
                bbtn = gr.Button("Restore all", variant="primary")
            with gr.Column():
                bout = gr.File(file_count="multiple", label="Restored files")
        bbtn.click(run_batch, [files, *o2], bout, api_name="enhance_batch")

if __name__ == "__main__":
    demo.queue().launch(server_name="127.0.0.1")
