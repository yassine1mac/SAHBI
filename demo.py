"""Gradio demo for SAHBI.

Launches a minimal UI with both microphone recording and file upload. The
output is a single-line Darija transcription. Defaults to the public Hub
repo; pass ``--model`` (and optionally ``--base-model``) to use a local
adapter instead.
"""

from __future__ import annotations

import argparse

import gradio as gr

from src.inference import SahbiTranscriber


TITLE = "SAHBI — Darija Speech-to-Text"
DESCRIPTION = (
    "Fine-tuned Whisper-small (LoRA) for Moroccan Arabic (Darija).\n\n"
    "Speak into the mic or upload an audio file — the model transcribes to Darija."
)


def build_app(model_id: str, base_model: str | None = None) -> gr.Blocks:
    transcriber = SahbiTranscriber.from_pretrained(
        model_id_or_path=model_id, base_model=base_model
    )

    def _infer(mic_audio, file_audio) -> str:
        source = mic_audio if mic_audio is not None else file_audio
        if source is None:
            return ""
        sr, array = source
        # Gradio returns int16 arrays by default — normalize to float32.
        if array.dtype.kind in ("i", "u"):
            import numpy as np

            array = array.astype("float32") / float(abs(int(array.min())) or 1)
        return transcriber.transcribe(array, sampling_rate=sr)

    with gr.Blocks(title=TITLE) as app:
        gr.Markdown(f"# {TITLE}\n\n{DESCRIPTION}")
        with gr.Row():
            mic = gr.Audio(sources=["microphone"], type="numpy", label="Record")
            upload = gr.Audio(sources=["upload"], type="numpy", label="Upload")
        out = gr.Textbox(label="Transcription (Darija)", lines=3)
        btn = gr.Button("Transcribe", variant="primary")
        btn.click(_infer, inputs=[mic, upload], outputs=out)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the SAHBI Gradio demo")
    parser.add_argument(
        "--model",
        type=str,
        default="ychmirrou/SAHBI-whisper-darija",
        help="HF repo id (merged model) or local adapter path",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default=None,
        help="Base Whisper model id (only for LoRA adapter mode)",
    )
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    app = build_app(model_id=args.model, base_model=args.base_model)
    app.launch(share=args.share)


if __name__ == "__main__":
    main()
