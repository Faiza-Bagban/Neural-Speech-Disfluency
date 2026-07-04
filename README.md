# Deep Learning FOR SPEECH DISFLUENCY

Deep learning system for stutter/disfluency detection + remediation in speech.

## Core Model
- Fine-tuned **Wav2Vec 2.0 Transformer** on SEP-28k dataset for stutter detection (decision threshold 0.93), PyTorch.
- Millisecond-precision excision on 16kHz audio → real-time remediation of disfluent segments.

## Evaluation
- Acoustic quality: 12th-order **LPC** metrics (LLR, ISD).
- Linguistic quality: **Whisper**-based Silver Standard transcription check (WER < 0.15).
- Robustness: validated across **5–25 dB SNR** bins.
- Perceptual quality: **MOS** study (n=40 raters).

## Project Structure
config/            → config.yaml (training/model config)
data/
raw/             → raw audio (SEP-28k, FluencyBank)
processed/       → preprocessed clips
splits/          → train/val/test splits
*_episodes.csv   → episode metadata
*_labels.csv     → disfluency labels
clips/             → extracted audio clips
outputs/           → model outputs, checkpoints
src/
dataset.py       → dataset loader
model_wav2vec2.py→ Wav2Vec2 model def
train_utils.py   → training helpers

## Scripts (root)

| Script | Purpose |
|---|---|
| `train_wav2vec2.py` / `train_cnn_lstm.py` / `train_whisper_chunks.py` | training variants |
| `infer.py` / `batch_infer.py` / `phase1_inference.py` | inference |
| `evaluate.py` / `phase1_evaluation.py` | model eval |
| `speech_to_text.py` | Whisper transcription |
| `audio_remediation.py` / `audio_remediation_whisper.py` / `remediate.py` | excision/remediation pipeline |
| `lpc_metrics_calculator.py` | LPC (LLR, ISD) computation |
| `mos_player_tool.py` | MOS listening test tool |
| `improvement_metrics.py` / `research_metrics_generator.py` / `Master_results_generator.py` | metrics/results generation |
| `generate_confusion_matrices.py` / `generate_metric_graphs.py` / `generate_results_table.py` | visualization/reporting |
| `category_analyzer.py` / `results_analyzer.py` / `id_discovery.py` | analysis utils |
| `get_disfluent_files.py` / `get_test_samples.py` / `longest_clip.py` | data selection utils |
| `text_cleaner.py` | transcript cleanup |
| `create_demo_reel.py` | demo video/audio generation |
| `diagnose_probs.py` | probability/threshold debugging |
| `batch_processor.py` | batch pipeline runner |

## Setup
```bash
pip install -r requirements.txt
```
Configure params in `config/config.yaml`.

## Results Snapshot
- Detection threshold: 0.93
- WER (Whisper Silver Standard): < 0.15
- SNR robustness: 5–25 dB
- MOS study: n=40