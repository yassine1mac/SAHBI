---
language:
  - ar
license: apache-2.0
tags:
  - whisper
  - darija
  - moroccan-arabic
  - speech-to-text
  - asr
  - lora
  - peft
datasets:
  - atlasia/DODa-audio-dataset
  - atlasia/Moroccan-Darija-Wiki-Audio-Dataset
  - ayoubkirouane/darija-stt-mix
metrics:
  - wer
base_model: openai/whisper-small
pipeline_tag: automatic-speech-recognition
library_name: transformers
model-index:
  - name: SAHBI-whisper-darija
    results:
      - task:
          type: automatic-speech-recognition
          name: Automatic Speech Recognition
        dataset:
          type: atlasia/DODa-audio-dataset
          name: DODa + Darija-Wiki + darija-stt-mix (concatenated, 10% test split)
        metrics:
          - type: wer
            value: null
            name: Word Error Rate
---

# SAHBI — Darija Speech-to-Text

[![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-SAHBI-yellow)](https://huggingface.co/ychmirrou/SAHBI-whisper-darija)
[![Base model](https://img.shields.io/badge/base-whisper--small-blue)](https://huggingface.co/openai/whisper-small)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](https://www.apache.org/licenses/LICENSE-2.0)
[![Language](https://img.shields.io/badge/lang-Darija-red)](#)

> **SAHBI** — *Phase 1 of a Darija voice assistant.* A Whisper-small model fine-tuned with LoRA on Moroccan Arabic (Darija) speech.

---

## العربية

**صاحبي** هو نموذج التعرف على الكلام بالدارجة المغربية، مبني على Whisper-small من OpenAI مع ضبط دقيق باستخدام LoRA.
تم تدريبه على مجموعة من البيانات الصوتية المفتوحة بالدارجة من أجل بناء مساعد صوتي خاص بالسوق المغربي.

## English

**SAHBI** (*"my friend"* in Darija) is a Moroccan-Arabic speech-to-text model. It is a LoRA fine-tune of `openai/whisper-small` trained on a concatenation of three public Darija speech datasets, as the first phase of an end-to-end Darija voice assistant.

---

## How it works

```mermaid
flowchart LR
    D["3 public Darija<br/>speech datasets"] --> P["Load, resample to 16 kHz,<br/>log-Mel features"]
    P --> T["Whisper-small + LoRA adapters<br/>(Seq2SeqTrainer, fp16)"]
    T --> E["WER on a 10% held-out split"]
    T --> M["Merged model<br/>→ Hugging Face Hub"]
    M --> I["SahbiTranscriber · Gradio demo"]
```

## Project status

| Part | Status |
|---|---|
| Data layer (loading, preprocessing, collator) | Done |
| LoRA training pipeline and config | Done |
| WER evaluation script | Done |
| Inference helper, Gradio demo, Hub upload script | Done |
| Published WER figure | Not yet: the model card has no WER value so far. It will be added here once the evaluation run is final. |
| Phase 2: the voice assistant on top of the ASR model | Planned |

## Repository layout

```
configs/train_config.yaml   all hyper-parameters (single source of truth)
src/data/                   dataset loading, preprocessing, collator
src/model/whisper_lora.py   Whisper + LoRA factory (peft)
src/training/trainer.py     Seq2SeqTrainer with WER metric
src/inference/transcribe.py SahbiTranscriber (merged model or base + adapter)
train.py · evaluate.py · demo.py · push_to_hub.py   CLI entry points
notebooks/                  self-contained Colab notebook
```

## Prerequisites

Before training, you must authenticate with HuggingFace to access gated datasets:

1. **Create a token** — go to [HuggingFace Settings > Access Tokens](https://huggingface.co/settings/tokens) and create a fine-grained token with **"Read access to public gated repos"** permission.
2. **Accept dataset terms** — visit <https://huggingface.co/datasets/atlasia/DODa-audio-dataset> and accept the gated access terms.
3. **Log in** — run `huggingface-cli login` and paste your token (or set the `HF_TOKEN` environment variable).

You can verify your setup with:

```bash
python scripts/check_hf_auth.py
```

---

## Usage

### With a merged model (recommended)

```python
from transformers import WhisperForConditionalGeneration, WhisperProcessor
import librosa, torch

model_id = "ychmirrou/SAHBI-whisper-darija"
processor = WhisperProcessor.from_pretrained(model_id, language="arabic", task="transcribe")
model = WhisperForConditionalGeneration.from_pretrained(model_id).eval()

audio, sr = librosa.load("sample.wav", sr=16000, mono=True)
inputs = processor.feature_extractor(audio, sampling_rate=16000, return_tensors="pt")

with torch.inference_mode():
    ids = model.generate(inputs.input_features, max_new_tokens=225)
print(processor.tokenizer.batch_decode(ids, skip_special_tokens=True)[0])
```

### With the SAHBI helper

```python
from src.inference import SahbiTranscriber

transcriber = SahbiTranscriber.from_pretrained("ychmirrou/SAHBI-whisper-darija")
print(transcriber.transcribe("sample.wav"))
```

### Gradio demo

```bash
python demo.py --model ychmirrou/SAHBI-whisper-darija
```

---

## Training details

| | |
|---|---|
| **Base model** | `openai/whisper-small` (244M params) |
| **Method** | LoRA (`peft`) — r=16, α=32, dropout=0.05 |
| **LoRA targets** | `q_proj, v_proj, k_proj, out_proj, fc1, fc2` |
| **Batch size** | 8 × grad_accum 2 |
| **Learning rate** | 1e-4, 100 warmup steps |
| **Max steps** | 2000 |
| **Precision** | fp16 |
| **Eval** | every 200 steps |
| **Metric** | WER (via `evaluate` + `jiwer`) |
| **Sampling rate** | 16 kHz |
| **Split** | 90 / 10 (seed=42) |

Reproduce with:

```bash
python train.py --config configs/train_config.yaml
```

## Datasets

SAHBI is trained on a concatenation of three public Darija speech datasets:

1. [`atlasia/DODa-audio-dataset`](https://huggingface.co/datasets/atlasia/DODa-audio-dataset) — ~12,743 samples
2. [`atlasia/Moroccan-Darija-Wiki-Audio-Dataset`](https://huggingface.co/datasets/atlasia/Moroccan-Darija-Wiki-Audio-Dataset) — ~551 samples
3. [`ayoubkirouane/darija-stt-mix`](https://huggingface.co/datasets/ayoubkirouane/darija-stt-mix) — ~13,178 samples

All credit to the original dataset authors for making Darija ASR possible.

## Limitations

- Phase 1 is trained for a fixed 2000 steps — WER is a baseline, not a final figure.
- Darija is a dialect continuum; the model may underperform on heavy code-switching with French/Spanish or on regional variants under-represented in the training data.
- Background noise and long-form audio (>30 s) are not explicitly handled.

## License

Apache-2.0. Base model weights remain subject to the [OpenAI Whisper license](https://huggingface.co/openai/whisper-small).

## Citation

```bibtex
@misc{sahbi2026,
  title  = {SAHBI: A Darija Speech-to-Text Engine},
  author = {Yassine Chmirrou},
  year   = {2026},
  url    = {https://huggingface.co/ychmirrou/SAHBI-whisper-darija}
}
```
