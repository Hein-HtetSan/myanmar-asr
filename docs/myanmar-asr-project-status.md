# Myanmar ASR project status

**12 December 2026 · Asia/Yangon · `main` at `80dd2b9`**

The project is at **local model evaluation and release preparation**. Whisper Turbo completed all **2,892** planned optimizer updates and has a local inference export. Seamless reached **1,750 of 3,903** planned updates, saved its best model, and has local held-out results. Dolphin has a saved checkpoint at **999 of 2,892** updates and has yet to produce a test result in this workspace. Whisper Small has a documented recipe and no local run record. The checked-in public results snapshot contains **zero runs**, and live MLflow, Vercel, and VPS status could not be verified.

The project goal is to build and compare Burmese speech-to-text models, retain reproducible evidence by dataset and checkpoint, and serve a selected model through an inference API and demo. The repository names no numeric release threshold. This report treats “creating curve” as both the development timeline and the measured training trajectory.

[Current stage](#current-stage-by-track) · [Architecture](#architecture) · [Dataset](#data-snapshots-and-curation) · [Curves and results](#training-curves-and-evaluation) · [Routes](#routes-and-entry-points) · [Stack and services](#technology-and-services) · [Roadmap](#route-to-the-next-milestone) · [History](#milestones-and-record-history)

## Current stage by track

| Track | Goal and milestone reached | Current evidence |
| --- | --- | --- |
| Data and curation | Build a reusable labeled, audio-backed corpus with five held-out views | The combined manifests, summary and audio directories are present locally. 37,296 curated clips / 94.190 hours include 26,465 labeled clips / 64.147 hours. Label availability and grouping differ by source. [Catalog report](../combined/myanmar_asr_all/README.md) |
| Whisper Large v3 Turbo | Complete a full combined-catalog training run and export an inference candidate | `karen-filtered` reached 2,892/2,892 (3 epochs), selected step 2,500 at 34.22% validation no-space CER, and produced five prediction CSVs and metric JSON. A separate 10-step quick run and 3.1 GiB inference export are present. [Notebook](../notebook/whisper-turbo/train.ipynb) · [Full run](../notebook/runs/whisper-turbo/full/karen-filtered/) · [Model inventory](../models/README.md) |
| SeamlessM4T v2 Large | Compare a separate multilingual architecture for Burmese speech-to-text | Earlier `karen-filtered` directory has configuration and MLflow run ID only. Its successor `karen-filtered-no-layerdrop` returned from training at 1,750/3,903 (1.35/3 epochs), selected step 1,000 at 15.94% validation no-space CER, and has a local best model plus five prediction CSVs and metric JSON. The recorded output includes an early-stopping metric warning. The exact stop reason and the MLflow outcome are unverified. [Notebook](../notebook/seamless/train.ipynb) · [Run](../notebook/runs/seamless/full/karen-filtered-no-layerdrop/) |
| Dolphin / Whisper Large v2 | Adapt Large v2 with a limited decoder update | `karen-filtered-last2` resumed from 500 in the saved cell output. Local state ends at 999/2,892 (about 1.04/3 epochs), with step 750 the best recorded checkpoint at 176.42% validation no-space CER. No final model or held-out metrics were found for this run. [Notebook](../notebook/dolphin/train.ipynb) · [Run](../notebook/runs/dolphin/full/karen-filtered-last2/) |
| Whisper Small | Establish a lower-memory reference with pretrained baseline and full-catalog fine-tune | Full mode is configured. No baseline metrics, trainer state or held-out outputs were found for its current recipe. [Notebook](../notebook/whisper-small/train.ipynb) · [Guide](../notebook/whisper-small/README.md) |
| NVIDIA Canary-1B | Explore a NeMo alternative | Trainer and audio manifest exporter exist. Burmese support and a scored run are unverified. [Trainer](../scripts/training/train_canary.py) · [NeMo export](../scripts/data/export_nemo_manifest.py) |
| Annotation and unlabeled data | Review transcripts and convert suitable VOA recordings into supervised data | Label Studio and Argilla helpers exist. VOA contributes 30.043 hours of unlabeled inventory. A historical pseudo-label script exists. No reviewed VOA labels are included in this supervised snapshot. [Data guide](../scripts/data/README.md) · [Infrastructure guide](../scripts/infra/README.md) |
| Inference and demo | Serve transcriptions locally or through a GPU host | FastAPI and Streamlit entry points exist, and the Turbo export is on disk. Service uptime and a real inference request are unverified. [Deployment guide](../scripts/deploy/README.md) |
| K80 compatibility | Run a feasible model on CentOS 7 / Tesla K80 | Separate environment, CUDA checker and systemd runbook exist. The target VPS acceptance table is pending, including a real Burmese audio request. [K80 runbook](CentOS7_K80_Compatibility_Decision.md#vps-test-record) |
| Research site and tracking | Retain checkpoint-level metrics and publish approved aggregate results | Local run IDs and metrics exist. The repository has an MLflow exporter and static Vercel build. GitHub Actions workflows were removed, and the published deployment is unverified. [Results snapshot](../web/results.json) · [Research web guide](../web/README.md) |

## Architecture

### Catalog to scored model

```mermaid
flowchart LR
    sources["Labeled audio · ASR, UCSY, FLEURS, YODAS"]
    catalog["Combined catalog · Source splits + curation"]
    train["Train and validation · Duration + label filters"]
    tests["Five held-out views · Complete references"]
    model["GPU training · Select by CER"]
    score["Test scoring · CSV + metric JSON"]
    voa["VOA audio · Unlabeled inventory"]
    sources --> catalog
    catalog --> train
    catalog --> tests
    train --> model
    model --> score
    tests --> score
    catalog --> voa
```

The builder preserves source splits, checks audio metadata and exact encoded-audio hashes, and excludes training text that duplicates held-out normalized text. Turbo, Dolphin and Seamless apply a Karen-caption exclusion on YODAS rows used for training and validation. Whisper Small starts from the curated duration views without that filter. Each tokenizer applies its own label limit. Test scoring uses complete references and generated transcripts. [Catalog builder](../scripts/data/build_combined_catalog.py) · [Shared training helpers](../notebook/training_common.py) · [Model inventory](../models/README.md)

### Tracking, publication and serving

```mermaid
flowchart LR
    gpu["Jupyter GPU host · Train and evaluate"]
    tracker["MLflow tracking · SQLite + artifact storage"]
    weights["Training host files · Best models + checkpoints"]
    export["Manual results export · Aggregate results.json"]
    api["FastAPI / Uvicorn · GPU or CPU transcription"]
    web["Static Vercel site · Curves and public experiment records"]
    demo["Streamlit demo / API clients · Remote requests or local inference"]
    gpu --> tracker
    gpu --> weights
    tracker --> export
    export --> web
    weights --> api
    demo --> api
    weights --> demo
```

Notebook checkpoints, selected models and prediction CSVs persist on the training host. The notebook-only MLflow deployment uses a SQLite database and a server-managed artifacts directory in the same volume. The optional full Compose stack uses a separate MLflow instance with S3-compatible MinIO artifacts and annotation tools. Either tracker may use host port 5050 by default. The public results site reads a static aggregate JSON snapshot. The Streamlit demo is a separate client with local inference and a cloud API mode. [Notebook tracker](../services/mlflow-notebooks.compose.yml) · [Full Compose stack](../services/docker-compose.yml) · [Research web guide](../web/README.md) · [Demo source](../scripts/deploy/streamlit_app.py)

## Data snapshots and curation

| Snapshot | Counts and purpose | Source |
| --- | --- | --- |
| Early thesis | 12,299 clips / 24.34 h, with 11,661 train, 319 validation and 319 test. FLEURS, OpenSLR-80 and YODAS after cleaning and speed augmentation. | Historical dataset statistics and March report |
| Later thesis | 22,705 clips / about 54.2 h reported across three sources after cleaning and augmentation. The later corpus manifest and test predictions are unavailable here. | Thesis figures and reproducibility note |
| Combined inventory, 9 November | 37,487 rows / 94.373 h before curation. Curated result is 37,296 clips / 94.190 h, including 10,831 unlabeled VOA clips / 30.043 h. Local ASR and UCSY join FLEURS Burmese and YODAS Burmese. OpenSLR-80 appears in the older workflow. | Local summary and catalog report |
| Supervised views | Curated train is 22,011 clips / 52.845 h. The ≤30 s view has 21,805 train / 50.679 h and 1,894 validation / 4.084 h. The large-model YODAS filter leaves 20,802 train and 1,846 validation before token filtering. | Local manifests and run configs |
| Actual large-model inputs | Turbo and Dolphin each retain 15,409 train / 28.697 h and 1,554 validation / 2.788 h after token filtering. Seamless retained all 20,802 train / 49.952 h and 1,846 validation / 4.046 h. | Local `run_config.json` from each full run |

The catalog quarantined six conflicting-transcript rows and excluded 185 training rows with normalized text overlap. It still records 20 inferred YODAS video groups shared between training and YODAS test, and 21 supplied or inferred UCSY recorder labels shared between training and UCSY test. Grouping and permitted data use matter for any release claim. Reserved synthetic Gemini speech and unlabeled VOA are outside the supervised views. [Catalog report](../combined/myanmar_asr_all/README.md) · [Local summary](../combined/myanmar_asr_all/summary.json) · [Reproducibility note](REPRODUCIBILITY.md)

## Training curves and evaluation

### Combined-catalog validation

```mermaid
xychart-beta
    title "Turbo full validation CER without spaces"
    x-axis "Optimizer update" [250, 500, 750, 1000, 1250, 1500, 1750, 2000, 2250, 2500, 2750]
    y-axis "CER (%)" 0 --> 200
    line [111.00, 75.43, 50.63, 42.21, 41.22, 39.21, 34.28, 36.58, 36.18, 34.22, 35.06]
```

```mermaid
xychart-beta
    title "Seamless full-mode validation CER without spaces"
    x-axis "Optimizer update" [250, 500, 750, 1000, 1250, 1500, 1750]
    y-axis "CER (%)" 0 --> 200
    line [24.00, 19.41, 16.24, 15.94, 16.29, 16.91, 17.50]
```

```mermaid
xychart-beta
    title "Dolphin full-mode validation CER without spaces"
    x-axis "Optimizer update" [250, 500, 750]
    y-axis "CER (%)" 0 --> 200
    line [194.91, 190.11, 176.42]
```

The horizontal axis is optimizer updates. Vertical values are validation CER with all whitespace removed. Turbo and Dolphin retained the same training and validation clip counts, while Seamless retained more clips. The curves use each run’s recorded validation subset. The best values occur at step 2,500 for Turbo, step 1,000 for Seamless and step 750 for Dolphin. The last recorded evaluation can differ from the last saved update. The full evaluation records, including raw CER, WER and loss, are in [the appendix](#recorded-validation-points).

### Combined-catalog held-out scores

Metric columns are percentages. Both runs have a prediction CSV for each test view and use the catalog’s ≤30 s test views. The source-level results show where the difference matters for deployment.

| Held-out view | Clips | Turbo WER % | Turbo raw CER % | Turbo no-space CER % | Seamless WER % | Seamless raw CER % | Seamless no-space CER % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Local Myanmar ASR | 193 | 93.22 | 51.14 | 49.13 | 46.19 | 9.56 | 6.64 |
| User study | 153 | 98.86 | 48.76 | 44.87 | 42.17 | 7.05 | 3.92 |
| UCSY | 1171 | 74.64 | 31.54 | 31.43 | 120.57 | 25.13 | 20.82 |
| FLEURS | 870 | 98.98 | 48.04 | 48.14 | 228.84 | 19.74 | 10.58 |
| YODAS | 129 | 110.16 | 122.21 | 124.95 | 158.82 | 118.03 | 117.27 |

Seamless has lower no-space CER on four of five views, while Turbo has lower WER on FLEURS, UCSY and YODAS. Both models exceed 100% no-space CER on YODAS. WER is computed on whitespace-delimited tokens, and either error rate can exceed 100% when insertions are frequent. These are descriptive results given the dataset overlap and source differences above. The saved Turbo and Seamless notebook outputs show kernel crashes in the held-out cells. Later local evidence includes all five prediction files and score JSONs for both runs. [Turbo test metrics](../notebook/runs/whisper-turbo/full/karen-filtered/test_metrics.json) · [Seamless test metrics](../notebook/runs/seamless/full/karen-filtered-no-layerdrop/test_metrics.json) · [Scoring code](../notebook/training_common.py)

### Historical thesis comparison

| Historical model | Reported test WER | Reported test CER | README training time |
| --- | ---: | ---: | ---: |
| Whisper Large v3 Turbo | 53.50% | 34.78% | 159 min |
| Dolphin / Whisper Large v2 | 33.02% | 28.00% | 335 min |
| SeamlessM4T v2 Large | 49.12% | 13.04% | 239 min |

These scores belong to the earlier research dataset and metric policy. The archived MLflow export records all three older runs as `FINISHED` and supplies 29 Turbo, 27 Dolphin and 22 Seamless validation CER points. The README runtimes align with `train_runtime` rounded to minutes. The historical chart instead shows 349 min for Dolphin and 242 min for Seamless, which match the export’s separate `training_time_min` field rounded to minutes. Historical test scores are reported results without the original prediction files for rescoring. [README](../README.md#research-results) · [Reproducibility note](REPRODUCIBILITY.md) · Git snapshot `ed97328`, `viz/mlflow_metrics.json` and `scripts/viz/presentation_charts.py`.

## Routes and entry points

All commands are relative to the repository root. Listed hosts and ports are configured defaults or documented local routes.

| Task | Where to go |
| --- | --- |
| Build the current catalog | `python scripts/data/build_combined_catalog.py --audio-data-root /path/to/audio-data` → `combined/myanmar_asr_all/`. [Data guide](../scripts/data/README.md) |
| Train or resume the large models | Open the selected `notebook/{whisper-turbo,dolphin,seamless}/train.ipynb`. Steps 3, 5, 7 and 8 cover preflight, labels, training/resume and held-out evaluation. Run evidence is under `notebook/runs/<model>/<full-or-quick>/<run-label>/`. [Notebook guide](../notebook/README.md) |
| Train the small reference | Open [Whisper Small](../notebook/whisper-small/train.ipynb). Step 9 does the pretrained baseline and fine-tuning, and step 10 runs held-out evaluation. Outputs go to `notebook/whisper-small/run_combined_{quick,full}/`. |
| Track curves and artifacts | `docker compose -f services/mlflow-notebooks.compose.yml up -d` → [http://127.0.0.1:5050](http://127.0.0.1:5050). Experiment `myanmar-asr-notebooks`. Keep the same tracker and `mlflow_run_id.txt` when resuming. For a remote GPU kernel, use a reachable tracking URI or the documented SSH tunnel. [Tracker guide](../notebook/README.md#1-start-docker-mlflow) |
| Run historical trainers and evaluators | `scripts/training/` takes a saved HF `DatasetDict`, or NeMo JSONL for Canary. `scripts/evaluation/quick_eval.py` and `evaluate_models.py` score separate script-trained models on the matching dataset. [Training guide](../scripts/training/README.md) · [Evaluation guide](../scripts/evaluation/README.md) |
| Inference API | `python scripts/deploy/inference_server.py`, default port **8080**. Set `SERVE_HOST=127.0.0.1` for local access and `WHISPER_TURBO_PATH=models/whisper-turbo-karen-filtered` to serve the local export. [API source](../scripts/deploy/inference_server.py) |
| Inspect or call API routes | `GET /health` checks service state, `GET /models` lists configured keys, and `POST /transcribe?model=whisper-turbo` takes a multipart `file`. Keys are `whisper-small`, `whisper-turbo`, `whisper-baseline`, `dolphin` and `seamless`. FastAPI default interactive API documentation is `/docs`. [Deployment guide](../scripts/deploy/README.md) |
| Run the demo | `streamlit run scripts/deploy/streamlit_app.py`. Local inference can load model weights, and cloud mode uses `CLOUD_INFERENCE_URL`. [Streamlit source](../scripts/deploy/streamlit_app.py) |
| Build or publish research results | `python scripts/deploy/export_mlflow_results.py` → `web/results.json` → `python scripts/deploy/build_research_site.py` → `.vercel/output/static/`. The local preview in the guide uses port **8765**. Manual production command is `vercel deploy --prebuilt --prod`. [Research web guide](../web/README.md) |
| Run on the K80 host | Use the [VPS runbook](CentOS7_K80_Compatibility_Decision.md#vps-deployment-runbook). It includes the `myanmar-asr` systemd service, smoke tests and audio acceptance record. |

The checked-out notebooks have `QUICK_RUN=False`. Use `QUICK_RUN=True` explicitly to run the small test configuration described by the notebook guides. The run labels in the status table reflect the actual notebook configuration and local directories.

## Technology and services

### Runtime and libraries

| Layer | Stack and role |
| --- | --- |
| Current notebook training | Python/JupyterLab/IPykernel, CUDA PyTorch ≥2.6, Transformers 4.57.1, Datasets 4.3.0, Accelerate, Hugging Face Hub, SentencePiece/Protobuf, safetensors. Current large-model notebook outputs identify an RTX 5080 with 15.5 GiB visible VRAM. [Training requirements](../notebook/requirements-training.txt) |
| Data and evaluation | CSV and Hugging Face datasets/Arrow, NumPy, pandas, SoundFile, librosa, on-demand 16 kHz mono, jiwer 4.0.0 for notebook WER/CER, and Hugging Face evaluate in historical trainers. FFmpeg and openai-whisper support legacy pseudo-labeling. Matplotlib and seaborn support analyses. [Data guide](../scripts/data/README.md) · [Evaluation guide](../scripts/evaluation/README.md) |
| Fine-tuning | Full large-model runs use batch size 1, gradient accumulation 16, 3 planned epochs, frozen encoder, gradient checkpointing, and generated validation. Turbo LR is `1e-5` with its decoder trainable. Dolphin and Seamless restrict training to two decoder layers at `1e-4` and `5e-5`, respectively. Seamless uses `mya` and disables decoder LayerDrop for its current run. Whisper Small uses `1e-5`, 500-update evals and 50-update recovery saves in full mode. [Model inventory](../models/README.md) · [Small guide](../notebook/whisper-small/README.md) |
| Training recovery | Large runs evaluate every 250 full-mode updates, with extra saves every 50 full-mode steps, after 15 minutes or just before eval. Recovery validates trainer step, optimizer/scheduler/RNG archive CRCs and model headers, then reuses the saved run ID and configuration. PowerShell can start a headless notebook through Windows Task Scheduler on logon. [Shared helper](../notebook/training_common.py) · [Windows resume script](../scripts/infra/autoresume_train.ps1) |
| Historical accelerator stack | Vast.ai RTX 4090 24 GiB, bf16, PyTorch 2.5.1 / CUDA 12.1, Transformers 5.2.0, MLflow and TensorBoard. Canary experiment uses NeMo and PyTorch Lightning. Apple Silicon/MPS appears in the original local workflow and legacy VOA pseudo-labeling. [Research README](../README.md#research-results) · [Training guide](../scripts/training/README.md) |
| K80 compatibility | CentOS 7, CUDA 11.4 host driver environment, Python 3.10, PyTorch 1.12.1+cu113 wheel, Transformers 4.46.3 and float32 on K80. [Pinned requirements](../requirements-k80.txt) · [Runbook](CentOS7_K80_Compatibility_Decision.md) |
| App and release | FastAPI, Uvicorn and python-multipart serve audio uploads. Streamlit and requests support the demo. Static HTML/CSS/JavaScript reads the JSON export for Vercel. Git and GitHub retain code history. [Deploy guide](../scripts/deploy/README.md) · [Research web guide](../web/README.md) |

### Service inventory

| Service | Role and configured route | Evidence of use or status |
| --- | --- | --- |
| JupyterLab and IPykernel | Runs notebook code on a local or remote GPU host, outside tracker containers | Current notebooks include saved execution and GPU records. |
| Docker Engine / Compose and GHCR | Compose launches local services. Both trackers use `ghcr.io/mlflow/mlflow:v2.19.0`. | Service definitions exist. Local Docker status inspection was denied. |
| Notebook MLflow and SQLite | `127.0.0.1:5050` by default → container 5000. SQLite metadata and proxied artifacts in `mlflow_notebook_data`. Notebook client is `mlflow-skinny==2.19.0`. | Local run IDs and configs exist. Live run statuses and artifact uploads were not verified. |
| Full-stack MLflow and SQLite | Host **5050** → container 5050. SQLite metadata in `mlflow_data`, S3 artifact root in MinIO. | Historical tracking is evidenced by the archived export. This Compose instance’s live state is unverified. |
| MinIO S3 and console | Host **9002** → S3 API **9000** in Docker. Web console **9001**. Stores audio and full-stack MLflow artifacts. | Initial March commit history records a MinIO upload. Current bucket contents and uptime are unverified. |
| MinIO Client initializer | One-shot `minio-init` creates `mlflow-artifacts` and `myanmar-asr-data`. | Optional Compose component. |
| Label Studio | Host **8081** → container 8080, with mounted audio exports and PostgreSQL | Annotation project and upload scripts exist. Review task count is unverified. |
| PostgreSQL 15 | Host and container **5432**, Label Studio database and dependency | Optional Compose component. MLflow metadata uses SQLite. |
| Argilla and Elasticsearch storage | Host and container **6900**, dataset feedback and transcript review. Quickstart image has its own PostgreSQL and Elasticsearch persistence mounts. | March history adds dataset setup. Current review jobs and store state are unverified. |
| Redis 7 | Host and container **6379**, provisioned for tasks/caching | Compose declares it. Active integration with current notebook or annotation flows is unverified. |
| Hugging Face Hub | Downloads pretrained model revisions and FLEURS, YODAS and VOA mirrors. Optional model/data publication is available from legacy scripts. | Recorded model revisions and audio/catalog provenance show consumption. Current publication status is unverified. |
| OpenSLR and original recording sources | OpenSLR-80 in historical data, local ASR/UCSY mappings and downloaded sources in current data | Provenance in catalog and archived report. |
| Vast.ai and SSH/rsync | Historical GPU rentals, dataset sync, remote logging and result retrieval | RTX 4090 research runs are reported. Helper launch paths still assume older flattened layouts. No current instance was verified. |
| FastAPI/Uvicorn and Streamlit | GPU/CPU HTTP transcription on **8080**, independently launched demo, with optional MLflow views | Code and model files exist. Live API, demo and request execution are unverified. |
| Vercel | Prebuilt static research site. The tracker is contacted by the exporter before deployment. | Empty checked-in JSON and manual deployment flow. Live publisher and deployment status are unverified. |
| GitHub Actions and Dependabot | Historical CI/results deployment workflows and presentation dependency branches | Workflow files were removed in `6827583`. Five dependency-update commits remain visible in local remote refs. |
| Windows Task Scheduler and CentOS systemd | Optional unattended resume after power loss and service startup on a K80 VPS | Automation script and service template exist. Their host registration or uptime is unverified. |
| Historical presentation bundle | Next.js 15, React 19, Tailwind, Framer Motion and PPTX export tooling. Docker, Nginx and Supervisor served slides at `/` and proxied Streamlit at `/demo/`. | Historical Git evidence. The current research site has its own static stack. |

[Compose services](../services/docker-compose.yml) · [Notebook tracker](../services/mlflow-notebooks.compose.yml) · [Infrastructure scripts](../scripts/infra/README.md) · [Research site](../web/README.md) · Historical bundle in Git snapshot `ed97328`.

## Route to the next milestone

This sequence is inferred from the available evidence. It is a proposed release path.

| Order | Milestone | Evidence that closes it |
| --- | --- | --- |
| 1 | Reconcile local and MLflow records | On the training host, match each local run ID to the tracker. Check the run status, metric histories, `configuration/run.json`, and `metrics/test_metrics.json` for Turbo and Seamless. Keep the training step evidence with the results. |
| 2 | Close the remaining comparison gaps | Decide whether to continue the partial Dolphin run or record it as stopped, using the saved validation trajectory and sample review. Run the Whisper Small baseline and quick check before any full reference run. Record Seamless as an evaluated partial-budget run unless the planned budget is completed. |
| 3 | Pick a deployment candidate | Compare CER/WER by source, audit YODAS captions and overlapping groups, and review representative Burmese transcripts. Test the chosen export on the serving host with API health, known audio and latency/memory measurements. Apply the separate K80 checklist if that host is a target. |
| 4 | Publish the research snapshot | Re-export eligible finished runs, verify the static page includes the approved results, then build and publish through the manual Vercel route. Confirm the hosted page displays the expected snapshot. |

## Milestones and record history

| Date | Milestone | Evidence |
| --- | --- | --- |
| 1 Mar 2026 | Early training report documents the public-source dataset, full-model Turbo v2 baseline and frozen-encoder v3 experiment. At step 546, v3 validation CER reached 64.89% on the earlier dataset. | `docs/Myanmar_ASR_Training_Progress_Report.md` in the historical Git tree |
| 3 Mar 2026 | Original toolkit lands with training, data preparation, local services, Streamlit and Docker presentation. The original M5 plan covered setup, containers, data, visualization, local demo, Vast.ai and advanced model experiments. | `579ebd6` through `223c17f` |
| Mar–May 2026 | Presentation and dependency maintenance. Thesis artifacts record three complete historical model runs. Run timestamps are not inferred from commit dates. | Presentation refs and archived MLflow export |
| 29–30 Oct 2026 | K80 compatibility and public research cleanup. Repository reorganized, and Whisper Small became the local-data notebook entry point. | `ed97328`, `42f017e`, `3ba1393`, `60948c6` |
| 4–9 Nov 2026 | Whisper Small work adds lower-memory settings, full-dataset training, checkpoint updates and corrupted-archive fallback. Combined catalog and the three larger model notebooks share tracking support. | `3fb34d2` through `f3af1a5` |
| 11–13 Nov 2026 | Shared MLflow and research web experiments. A Seamless failure is recorded, generated results are removed, and its checkpoint cadence is changed. | `4b672e1` through `a5b6a3a` |
| 25–27 Nov 2026 | Saved-run and checkpoint problems are addressed. Seamless restores 250-step evaluation compatibility, CI/CD is removed, and extra saves plus disk flushing are added for power loss. | `bbbdc2b` through `0a33f0e` |
| 11 Dec 2026 | Latest committed change adjusts MLflow endpoints and notebook helpers. | `80dd2b9` |
| 12 Dec 2026 | Workspace audit finds full Turbo, partial-budget Seamless with held-out results, and resumable Dolphin checkpoints. Local model documentation and two notebooks have work in progress. | Ignored run artifacts, checked-out code and working-tree changes |

### Evidence scope and verification

- The local clone is not shallow. The commit appendix covers all **43 commits reachable from local refs**, including experimental and Dependabot refs. `main` and the local remote-tracking ref `origin/main` resolve to `80dd2b9`. Remote freshness was unverified.
- Before the report, the working tree had changes to `.gitignore`, the Dolphin and Seamless notebooks, and untracked `models/README.md`. Data, weights and runs live in ignored paths. Report references to ignored paths require this workspace or a copy of the corresponding run artifacts.
- The repository unittest run executed **32 tests with three failures**. All three failures come from the clean-notebook assertion because Turbo, Dolphin and Seamless have saved outputs. A separate syntax check compiled the code cells from all four notebooks. The suite did not train a full model or exercise a production endpoint. No pre-existing files were changed for this report.
- The repository checkpoint finder structurally validated Turbo steps 2,892 and 10 (full and quick), Seamless step 1,750 and Dolphin step 999. No GPU model or optimizer state was restored. WER and both CER variants were recomputed from all ten local prediction CSVs and matched the JSON to within `1e-9` percentage points. The two models used the same ordered sample IDs and references in each of the five views.
- All five saved notebook configurations match the SHA-256 of the local catalog summary and seven duration-view manifests. They record bf16 training, pinned model revisions and run-specific selection hashes.
- Service checks were blocked by local socket/permission restrictions. The report uses repository definitions, saved outputs, historical Git artifacts and the local files inspected on disk. It cannot enumerate runs that exist only in a live tracker or separate archive.

## Recorded validation points

| Run | Step | Train loss | Validation loss | WER % | Raw CER % | No-space CER % |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| Turbo full | 250 | — | 2.1332 | 114.81 | 106.92 | 111.00 |
| Turbo full | 500 | — | 1.8331 | 95.25 | 73.06 | 75.43 |
| Turbo full | 750 | — | 1.7390 | 92.70 | 50.00 | 50.63 |
| Turbo full | 1000 | — | 1.7021 | 87.46 | 42.05 | 42.21 |
| Turbo full | 1250 | — | 1.6824 | 87.28 | 41.16 | 41.22 |
| Turbo full | 1500 | — | 1.6681 | 85.20 | 39.21 | 39.21 |
| Turbo full | 1750 | — | 1.6551 | 82.52 | 34.48 | 34.28 |
| Turbo full | 2000 | — | 1.6497 | 82.50 | 36.53 | 36.58 |
| Turbo full | 2250 | — | 1.6441 | 83.09 | 36.22 | 36.18 |
| Turbo full | 2500 | — | 1.6416 | 81.77 | 34.50 | 34.22 |
| Turbo full | 2750 | — | 1.6401 | 82.75 | 35.28 | 35.06 |
| Seamless full-mode | 250 | — | 3.5311 | 143.97 | 31.04 | 24.00 |
| Seamless full-mode | 500 | — | 3.1424 | 127.02 | 25.50 | 19.41 |
| Seamless full-mode | 750 | — | 3.0511 | 116.56 | 21.72 | 16.24 |
| Seamless full-mode | 1000 | — | 3.0191 | 115.06 | 21.38 | 15.94 |
| Seamless full-mode | 1250 | — | 2.9725 | 107.60 | 21.10 | 16.29 |
| Seamless full-mode | 1500 | — | 2.9509 | 103.83 | 21.35 | 16.91 |
| Seamless full-mode | 1750 | — | 2.9362 | 100.80 | 21.65 | 17.50 |
| Dolphin full-mode | 250 | — | 2.1121 | 101.09 | 179.83 | 194.91 |
| Dolphin full-mode | 500 | — | 1.9170 | 96.96 | 175.43 | 190.11 |
| Dolphin full-mode | 750 | — | 1.8337 | 103.89 | 164.34 | 176.42 |
| Turbo quick | 5 | — | 3.3396 | 636.63 | 272.39 | 234.74 |
| Turbo quick | 10 | — | 3.0431 | 100.00 | 212.68 | 235.99 |

### Historical validation export

These validation series use the historical CER definition and the recorded optimizer step. Fields are paired by step where the historical export supplies them. This preserves the historical measurements without merging them into the current notebook curves.

#### Whisper Turbo v3

| Step | WER % | CER % | Validation loss |
| ---: | ---: | ---: | --- |
| 182 | 99.91 | 87.62 | 1.8963 |
| 364 | 97.17 | 67.41 | 1.6968 |
| 546 | 101.16 | 64.89 | 1.6448 |
| 728 | 89.91 | 52.74 | 1.6184 |
| 910 | 87.85 | 50.29 | 1.5921 |
| 1092 | 83.08 | 48.32 | 1.5764 |
| 1274 | 81.49 | 46.62 | 1.5668 |
| 1456 | 79.86 | 44.82 | 1.5543 |
| 1638 | 78.57 | 44.47 | 1.5438 |
| 1820 | 76.26 | 43.72 | 1.5263 |
| 2002 | 72.35 | 42.96 | 1.5176 |
| 2184 | 71.15 | 41.81 | 1.5067 |
| 2366 | 66.85 | 40.10 | 1.5008 |
| 2548 | 65.35 | 39.97 | 1.4913 |
| 2730 | 64.62 | 38.79 | 1.4836 |
| 2912 | 62.73 | 38.46 | 1.4771 |
| 3094 | 60.37 | 37.65 | 1.4746 |
| 3276 | 59.25 | 37.29 | 1.4706 |
| 3458 | 57.92 | 37.06 | 1.4693 |
| 3640 | 55.82 | 36.79 | 1.4673 |
| 3822 | 54.96 | 36.53 | 1.4689 |
| 4004 | 56.98 | 36.81 | 1.4661 |
| 4186 | 56.25 | 36.84 | 1.4676 |
| 4368 | 54.49 | 36.00 | 1.4673 |
| 4550 | 55.99 | 36.45 | 1.4685 |
| 4732 | 55.30 | 36.30 | 1.4684 |
| 4914 | 56.85 | 36.54 | 1.4693 |
| 5096 | 56.25 | 36.41 | 1.4695 |
| 5278 | 56.76 | 36.57 | 1.4697 |

#### Dolphin (Whisper-large-v2)

| Step | WER % | CER % | Validation loss |
| ---: | ---: | ---: | --- |
| 243 | 89.61 | 53.11 | 1.6529 |
| 486 | 81.11 | 48.02 | 1.5831 |
| 729 | 74.24 | 43.14 | 1.5486 |
| 972 | 71.96 | 41.54 | 1.5151 |
| 1215 | 64.36 | 38.34 | 1.4975 |
| 1458 | 64.28 | 37.64 | 1.4868 |
| 1701 | 58.95 | 35.66 | 1.4769 |
| 1944 | 57.92 | 36.04 | 1.4713 |
| 2187 | 55.35 | 34.73 | 1.4723 |
| 2430 | 51.57 | 34.21 | 1.4631 |
| 2673 | 50.45 | 33.53 | 1.4637 |
| 2916 | 48.30 | 32.99 | 1.4581 |
| 3159 | 48.91 | 33.13 | 1.4613 |
| 3402 | 45.90 | 32.36 | 1.4564 |
| 3645 | 42.89 | 31.81 | 1.4552 |
| 3888 | 41.31 | 31.12 | 1.4529 |
| 4131 | 39.97 | 30.79 | 1.4508 |
| 4374 | 39.42 | 31.08 | 1.4508 |
| 4617 | 37.48 | 29.75 | 1.4481 |
| 4860 | 38.43 | 29.97 | 1.4483 |
| 5103 | 37.23 | 29.61 | 1.4487 |
| 5346 | 34.95 | 29.55 | 1.4494 |
| 5589 | 36.15 | 29.68 | 1.4490 |
| 5832 | 35.85 | 29.95 | 1.4494 |
| 6075 | 36.20 | 29.98 | 1.4505 |
| 6318 | 35.29 | 29.49 | 1.4511 |
| 6561 | 35.17 | 29.58 | 1.4515 |

#### SeamlessM4T v2 Large

| Step | WER % | CER % | Validation loss |
| ---: | ---: | ---: | --- |
| 364 | 87.87 | 21.54 | 2.7337 |
| 546 | 63.15 | 17.30 | 2.5314 |
| 728 | 60.82 | 17.04 | 2.4319 |
| 910 | 59.70 | 15.49 | 2.3644 |
| 1092 | 56.79 | 15.11 | 2.3145 |
| 1274 | 56.17 | 15.05 | 2.2662 |
| 1456 | 54.05 | 14.50 | 2.2320 |
| 1638 | 53.76 | 14.24 | 2.2029 |
| 1820 | 53.72 | 14.10 | 2.1752 |
| 2002 | 52.43 | 13.72 | 2.1545 |
| 2184 | 52.01 | 13.49 | 2.1286 |
| 2366 | 51.18 | 16.00 | 2.1078 |
| 2548 | 50.93 | 13.25 | 2.0902 |
| 2730 | 49.44 | 13.27 | 2.0754 |
| 2912 | 49.77 | 13.19 | 2.0654 |
| 3094 | 48.53 | 12.60 | 2.0559 |
| 3276 | 47.99 | 12.68 | 2.0482 |
| 3458 | 49.11 | 12.95 | 2.0430 |
| 3640 | 48.32 | 12.67 | 2.0365 |
| 3822 | 48.19 | 12.56 | 2.0340 |
| 4004 | 48.90 | 12.99 | 2.0312 |
| 4186 | 48.65 | 13.02 | 2.0295 |

## Complete Git commit ledger

Commit dates are Git author dates. The notes retain all visible commits, including those reachable through locally recorded side branches.

| Date | Commit | Recorded change |
| --- | --- | --- |
| 2026-12-11 | `80dd2b9` | fix: mlflow endpoints and func adjusment in teaining notebook |
| 2026-11-27 | `0a33f0e` | feat: protection on the electricity cutoff problem based on myanmar situation |
| 2026-11-27 | `a690211` | fix: save checkpoint after each step |
| 2026-11-27 | `d707af0` | break: while saving the checkpoint 500 |
| 2026-11-25 | `6827583` | chore: remove CI/CD workflows |
| 2026-11-25 | `64a5ac5` | fix(seamless): restore EVAL_SAVE_STEPS=250 to resume baseline |
| 2026-11-25 | `bbbdc2b` | bug: tracked-run error with the saved checkpoint |
| 2026-11-13 | `a5b6a3a` | Merge branch 'main' of https://github.com/Hein-HtetSan/myanmar-asr |
| 2026-11-13 | `568cc74` | save the checkpoint after each 100 instead of 250 |
| 2026-11-13 | `fcdcd60` | remove research result |
| 2026-11-13 | `130fe2f` | fix: check and format |
| 2026-11-13 | `35d63d3` | trained seamless m4t failed |
| 2026-11-11 | `25b652d` | update: research web result page |
| 2026-11-11 | `b058616` | udpate wishper-small train notebook and ci, cd for research research |
| 2026-11-11 | `ee2a915` | fix: remove unnecessary cache file and update trianing with mlflow tracking" |
| 2026-11-11 | `4b672e1` | feat: exp: 11112026 |
| 2026-11-09 | `f3af1a5` | feat: seamless, dolphin, whisper and mlflow tracking setup |
| 2026-11-09 | `b33c765` | add: readme for scripts |
| 2026-11-09 | `16f3bfd` | fix: skip the damaged checkpoint archive |
| 2026-11-09 | `7211a4d` | bug: pytrochstreamreader failed reading zip archive |
| 2026-11-06 | `8b99c0e` | feat: checkpoint updated |
| 2026-11-06 | `915a733` | add full train on all dataset |
| 2026-11-06 | `fafbffe` | retry with lower memory |
| 2026-11-06 | `b811774` | bug: train block |
| 2026-11-04 | `58e110e` | add gradient_checkpoints |
| 2026-11-04 | `7b79157` | update: whisper-small notebook |
| 2026-11-04 | `3fb34d2` | update: whisper-small train notebook for local dataset |
| 2026-10-30 | `60948c6` | feat: folder re-organize and update notebook for whisper-small train |
| 2026-10-30 | `3ba1393` | feat(chore): preparing for training with given audio dataset |
| 2026-10-29 | `42f017e` | chore: prepare public research release and K80 deployment |
| 2026-10-29 | `ed97328` | refactor: update the runtime and configuration to tesla k80 cuda 11.4 GPU server |
| 2026-05-28 | `b994130` | Bump postcss from 8.5.6 to 8.5.10 in /presentation |
| 2026-05-12 | `b811ea4` | Bump next from 15.5.12 to 15.5.18 in /presentation |
| 2026-05-07 | `075906f` | Bump ip-address from 10.1.0 to 10.2.0 in /presentation |
| 2026-04-10 | `2bbfc6c` | Bump basic-ftp from 5.2.0 to 5.2.2 in /presentation |
| 2026-04-07 | `4572a19` | feat: update |
| 2026-03-26 | `7248e4a` | Bump picomatch in /presentation |
| 2026-03-03 | `223c17f` | remove unnecessary files and added pptx slides |
| 2026-03-03 | `c9dc95e` | fix: app and scripts |
| 2026-03-03 | `446a651` | Readme and req updated |
| 2026-03-03 | `b5d4b40` | Enable local+cloud inference in Docker, remove Jupyter, fix .env.example |
| 2026-03-03 | `d3c0c39` | Remove .vastai_state, add Argilla dataset setup, upload data to MinIO |
| 2026-03-03 | `579ebd6` | Initial commit: Myanmar ASR system with presentation, Streamlit demo, and Docker deployment |
