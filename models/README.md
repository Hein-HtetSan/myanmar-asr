# Myanmar ASR models and training runs

| Saved model | Selected checkpoint | Validation CER without spaces | Size |
| --- | --- | ---: | ---: |
| [Whisper Turbo, Karen-filtered](whisper-turbo-karen-filtered/) | Step 2,500 of 2,892 | 34.22% | 3.1 GiB |
| [Seamless, Karen-filtered, LayerDrop disabled](seamless-karen-filtered-no-layerdrop/) | Step 1,000, run stopped at 1,750 of 3,903 | 15.94% | 5.7 GiB |
| [Dolphin, Karen-filtered, final two decoder layers](dolphin-karen-filtered-last2/) | Step 1,250, run stopped at 2,000 of 2,892 | 119.08% | 5.8 GiB |

These exports include the model weights and processor files. For training recovery, use the checkpoints in the original notebook runs.

## Live testing

From the repository root, start the [inference API](../scripts/deploy/README.md) with the saved exports:

```bash
SERVE_HOST=127.0.0.1 DEFAULT_MODEL=dolphin \
  DOLPHIN_PATH=models/dolphin-karen-filtered-last2 \
  SEAMLESS_PATH=models/seamless-karen-filtered-no-layerdrop \
  python scripts/deploy/inference_server.py
```

Upload the same Burmese audio to `POST /transcribe?model=dolphin` and `POST /transcribe?model=seamless` on port 8080 using the multipart field `file`. To serve the Turbo export, set `WHISPER_TURBO_PATH=models/whisper-turbo-karen-filtered`.

## How data reaches each model

```mermaid
flowchart LR
    A["ASR + UCSY + FLEURS + YODAS"] --> B["Combined catalog · audio references"]
    B --> C["Whisper train and validation manifests · clips up to 30 s"]
    C --> D["Turbo / Dolphin / Seamless · filter Karen captions in YODAS"]
    C --> E["Whisper Small · load curated rows directly"]
    D --> F["Model tokenizer · filter labels that exceed the token limit"]
    E --> F
    F --> G["Load audio on demand · mono, 16 kHz · model features"]
    G --> H["Train and validate · select by CER without spaces"]
    B --> I["Five held-out manifests · full runs"]
    H --> J["Saved model and MLflow run"]
    H --> K["Held-out CER/WER and predictions"]
    I --> K
```

| Training source | Whisper manifest | After Karen filter | Turbo completed run | Seamless configuration |
| --- | ---: | ---: | ---: | ---: |
| Local Myanmar ASR | 7,297 | 7,297 | 3,524 | 7,297 |
| UCSY recordings | 9,327 | 9,327 | 8,907 | 9,327 |
| FLEURS Burmese | 3,044 | 3,044 | 1,846 | 3,044 |
| YODAS captions | 2,137 | 1,134 | 1,132 | 1,134 |
| **Training clips** | **21,805** | **20,802** | **15,409** | **20,802** |
| **Validation clips** | **1,894** | **1,846** | **1,554** | **1,846** |

The Turbo counts come from the completed run. The Seamless counts describe its configured inputs and do not indicate completed training. Dolphin and Whisper Small also apply their own tokenizer limits. Check their run artifacts for final clip counts. Unlabeled VOA and reserved synthetic Gemini speech are outside the supervised manifests. See the [combined catalog report](../combined/myanmar_asr_all/README.md).

## Notebook steps and training settings

| Notebook | Pretrained model and fine-tuning setup | Key steps | Quick run | Full run |
| --- | --- | --- | --- | --- |
| [Whisper Turbo](../notebook/whisper-turbo/train.ipynb) | `openai/whisper-large-v3-turbo`, frozen encoder, LR `1e-5` | Step 3 preflight, Step 5 label filtering, Step 7 train or resume, Step 8 held-out tests | 10 updates, eval every 5 | 3 epochs, eval every 250 updates |
| [Dolphin](../notebook/dolphin/train.ipynb) | `openai/whisper-large-v2`, frozen encoder, final two decoder layers trainable, LR `1e-4` | Same step numbers as Turbo, with the Large v2 tokenizer and model | 10 updates, eval every 5 | 3 epochs, eval every 250 updates |
| [Seamless](../notebook/seamless/train.ipynb) | `facebook/seamless-m4t-v2-large`, speech-to-text with `mya` as the target language, final two decoder layers trainable, decoder LayerDrop disabled, LR `5e-5` | Same step numbers as Turbo, with the Seamless processor and decoder inputs | 10 updates, eval every 5 | 3 epochs, eval every 250 updates |
| [Whisper Small](../notebook/whisper-small/train.ipynb) | `openai/whisper-small`, LR `1e-5` | Step 3 split checks, Step 4 audio spot check, Step 5 label filtering, Step 9 pretrained baseline and training, Step 10 held-out tests | 20 updates, eval at step 20 | 3 epochs, eval every 500 updates |

All four use a per-device batch size of 1 and accumulate 16 batches per optimizer update in full mode. Turbo, Dolphin, and Seamless reduce accumulation to 4 in quick mode. Progress bars count optimizer updates. Checkpoints may also be saved between evaluations for recovery.

For model comparisons, use the same held-out views and compare CER without spaces by source. Tokenizer limits produce different training subsets, and some YODAS videos span splits, so treat YODAS scores separately.
