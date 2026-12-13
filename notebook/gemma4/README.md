# Gemma 4 Myanmar ASR fine-tuning

Open [train.ipynb](train.ipynb) to fine-tune the audio-capable `google/gemma-4-E2B-it` checkpoint on the combined Myanmar ASR catalog. The notebook trains BF16 LoRA adapters on the language model's attention projections and keeps the audio tower, vision tower, and base language weights frozen. See the [Gemma audio fine-tuning guide](https://gemma.ai/tuning/audio-qlora/) for the model's audio input format.

## Setup

Use a single BF16-capable CUDA GPU and a separate Python 3.11+ Jupyter environment. Install matching PyTorch (2.6 or later) and torchvision builds for your GPU using the [PyTorch installation selector](https://pytorch.org/get-started/locally/), then run these commands from the repository root.

```sh
python -m pip install -r notebook/gemma4/requirements.txt
python -m ipykernel install --user --name myanmar-asr-gemma4 --display-name "Myanmar ASR Gemma 4"
docker compose -f services/mlflow-notebooks.compose.yml up -d
jupyter lab
```

Select **Myanmar ASR Gemma 4** in Jupyter. Set `MLFLOW_TRACKING_URI` before launching Jupyter if the default `http://127.0.0.1:5050` is unreachable from the kernel. If Hugging Face requires authentication for your checkpoint, sign in with `hf auth login` in the same environment.

The notebook uses `combined/myanmar_asr_all` and its audio-backed manifests for clips up to 30 seconds. Restore the `audio_data/` and `raw/` links on the training machine before starting. The [shared notebook guide](../README.md) covers catalog setup and remote MLflow access.

## Train, resume, and evaluate

Run with `QUICK_RUN=True` first. It loads the real base model, trains for up to 10 optimizer steps, and scores a small validation subset. For a full run, restart the kernel and set `QUICK_RUN=False`. Full runs evaluate every named held-out test separately and write per-clip predictions and aggregate WER/CER. Validation uses prompt-only generation and selects the best checkpoint by whitespace-free CER.

`MAX_NEW_TOKENS` sets the generation budget and the longest reference completion used in training and validation. The notebook logs rejected references and scores all rows in the held-out manifests.

Run files live under `notebook/runs/gemma4/{quick,full}/{RUN_LABEL}/`. Restart the kernel and run the notebook from the top with the same label and settings after an interruption. It reuses the MLflow run and resumes from the newest valid adapter checkpoint. Use a fresh label for a new experiment or changed settings.

`best_adapter/` contains the adapter and processor. For inference, load the base model at the commit recorded in `run_config.json`, then load the adapter with PEFT. Best-adapter files, checkpoints, and prediction CSVs are saved locally. MLflow records run configuration, training and validation metrics, and held-out predictions. Set `LOG_MODEL_ARTIFACTS=True` before starting a run to upload the best adapter as well.
