<p align="center">
  <strong>A I R A M E E T</strong><br>
  <sub>AI ENGINE</sub>
</p>

<h1 align="center">AiraMeet AI Engine</h1>

<p align="center">
  The AI processing and intelligence engine behind the AiraMeet platform.
</p>

<p align="center">
  Designed to process meeting content through Automatic Speech Recognition (ASR), including Egyptian Arabic and English code-switching, and speaker diarization with speaker-attributed transcription. The planned intelligence workflows extract decisions, tasks, deadlines, and unresolved issues from meetings.
</p>

<p align="center">
  <strong>Project status:</strong> Dataset inspection, normalization, grouped release manifests, audio quality auditing, standardization, reporting, and handoff are implemented. AI services are planned.
</p>

<p align="center">
  <a href="https://github.com/AiraMeet/airameet-ai-engine"><img src="https://img.shields.io/badge/Repository-AiraMeet%2Fairameet--ai--engine-181717?logo=github" alt="AiraMeet AI Engine repository"></a>
</p>

---

## Project Objectives

The AI Engine aims to:

- Convert meeting audio into accurate text transcripts.
- Identify and distinguish individual speakers.
- Support Egyptian Arabic and English technical terminology, including code-switching.
- Generate structured meeting summaries.
- Extract decisions, action items, deadlines, and unresolved issues.
- Provide intelligent knowledge retrieval across meetings.

## Architecture Overview

Production code lives under `src/airameet_ai`. The AI-DS-01 workflow is implemented as reusable stages coordinated by `DataEngineeringPipeline`.

```text
src/airameet_ai/
├── core/                      # Settings, logging, base exceptions
└── data_engineering/
    ├── conversion/            # WAV mono 16 kHz PCM standardization
    ├── normalization/         # Reusable Arabic-English text normalization
    ├── validation/            # Metadata inspection and path checks
    ├── inspection/            # Metadata loaders (CSV / Excel)
    ├── quality/               # Audio audit + WADA-SNR
    ├── grouped_release/        # Grouped release orchestration and validation
    │   ├── metadata/          # Cleaned source loading and recording identity
    │   ├── grouping/          # Recording and exact-audio grouping
    │   ├── splitting/         # Split generation and integrity checks
    │   ├── statistics/        # Partition statistics
    │   └── release/           # Manifest serialization and checksums
    └── pipeline.py            # End-to-end orchestration
notebooks/
└── AI-DS-01.py                # Interactive # %% cells for the same pipeline
```

## Project Structure

### 1. `src/airameet_ai/core/`

Application configuration, logging, and shared exceptions.

### 2. `src/airameet_ai/data_engineering/`

| Directory | Responsibility |
|---|---|
| `inspection/` | Load CSV/Excel metadata without modifying sources. |
| `validation/` | Schema, quality, and audio-path validation. |
| `conversion/` | Convert audio to WAV / mono / 16 kHz / PCM_16. |
| `normalization/` | Unicode, Arabic, English preservation, code-switching, and punctuation stages. |
| `quality/` | Full-file audio audit and WADA-SNR. |
| `pipeline.py` | Ordered stages: load → inspect → audit → convert → report → handoff. |

Source datasets remain read-only. Converted audio and handoff trees are written under `data/processed/`. Data Engineering reports are stored under `artifacts/data_engineering/reports/`, categorized by type and release or run. Release snapshots retain their own report copies so their checksums remain self-contained.

### 3. `src/airameet_ai/model_development/asr/`

AI-ASR-01 is implemented as a manifest-driven, zero-shot Whisper evaluation
pipeline. Its modules separate local model validation/loading, audio conversion,
baseline normalization and language grouping, inference, corpus metrics,
profiling, checkpoint recovery, and orchestration. Whisper is not loaded when
the package or application starts. Evaluation is opt-in through its CLI.
The original `notebooks/ai-asr-01.ipynb` remains available as the source record;
the reusable implementation follows its normalization, grouping, audio,
decoding, and scoring behavior.

Model discovery checks the configured local directory first, then valid
Hugging Face cache snapshots, then downloads the official
`openai/whisper-medium` snapshot into the persistent Hugging Face cache. The
default local path is `/home/abdelrahmanelhelbawy/models/whisper-medium`; use
`AIRAMEET_WHISPER_MODEL_PATH` or `--model-path` to configure it. Set
`AIRAMEET_HF_CACHE_DIR` to choose another cache outside the repository. Every
candidate is validated before it is loaded, and processor/model loading uses
`local_files_only=True` against the validated local snapshot. Hugging Face
snapshot downloads resume through the persistent cache after interruption.
Weights are never downloaded into the repository.

Hardware selection is automatic by default. A usable CUDA context selects the
detected GPU with float16; unavailable CUDA, probe errors, or initialization
errors select CPU with float32. Explicit `--device cpu` remains available and
does not probe or initialize CUDA. If moving/loading on CUDA fails, the loader
retries the same local weights on CPU. CPU scorecards report null VRAM values.
Restored scorecards retain historical values, while restore metadata records
the old machine under `historical_hardware` rather than presenting it as the
current execution device.

#### AI-ASR-01 baseline recovery and execution

The recovery source is
`/home/abdelrahmanelhelbawy/Downloads/AI_ASR_01_Baseline_Backup`, containing
`predictions.jsonl` and `baseline_scorecard.json` or the archive
`AI_ASR_01_Baseline_Backup.zip`. Restore and validate it without loading a model:

```bash
python scripts/restore_baseline_results.py
python scripts/restore_baseline_results.py --backup /path/to/backup --output-dir /path/to/checkpoints
```

Valid extracted files take precedence; otherwise the expected ZIP is inspected.
Invalid/missing backups are reported so the evaluation can be run. Partial
records are preserved, successful utterance IDs are skipped, and missing or
failed IDs are retried. JSONL updates are atomic and duplicate IDs are rejected.
An invalid checkpoint stops without replacing files; use the explicit
`--force-recompute --yes` path only after deciding to discard that output.
The restored scorecard is copied byte-for-byte and is never regenerated during
restoration. Historical recovery metadata has `evaluation_source: restored`;
new full runs say `recomputed`, and completed/resumed runs say `resumed`.

The default manifest is `data/asr-dataset/manifests/test.jsonl`; results are
stored in `checkpoints/ai_asr_01/`. These are evaluation artifacts, not model
weights. The preserved baseline uses Arabic (`ar`) transcription, temperature
0, greedy decoding (`do_sample=False`, `num_beams=1`), 225 maximum new tokens,
and 16 kHz audio.

```bash
python scripts/run_baseline_eval.py --manifest data/asr-dataset/manifests/test.jsonl
python scripts/run_baseline_eval.py --resume
python main.py --task AI-ASR-01 --resume
```

`--force-recompute` clears only the selected output directory and requires the
additional explicit `--yes` flag. Without it, existing predictions are
protected and complete successful results do not load Whisper again. A fresh
or partial run validates pending audio paths before model discovery. Install
the optional runtime with `python -m pip install -e '.[asr]'`.

Run ASR unit and local-backup integration tests with:

```bash
pytest tests/model_development/asr -v
```

### ASR Dataset Setup

Create a `data/` directory in the repository root:

```text
data/
├── ArZen_Prepared/               # metadata.csv (+ audio/)
├── Arabic-English-ASR/           # metadata.xlsx (+ audio/)
└── processed/
```

`AIRAMEET_RAW_DATA_DIR` defaults to `data` (relative to the project root). Nested layouts such as `data/ArZen/ArZen_Prepared/` are still accepted. Configure alternate locations with `AIRAMEET_RAW_DATA_DIR`, `AIRAMEET_PROCESSED_DATA_DIR`, and `AIRAMEET_ARTIFACTS_DIR`.

## Technology Stack

- **Python** `>= 3.10`
- **NumPy, Pandas, OpenPyXL, SoundFile, SciPy**
- **Pytest** for tests

## Running the Application

```bash
python -m pip install -e ".[dev]"
python main.py
```

Copy `.env.example` to `.env` for local configuration.

To run stages interactively, open `notebooks/AI-DS-01.py` in VS Code and execute the `# %%` cells in order.

## Development Roadmap

### Phase 1 – Initial Setup

- [x] Establish the project package layout.
- [x] Add dependency management via `pyproject.toml`.
- [x] Implement configuration and logging.
- [x] Implement the dataset engineering workflow.

### Phase 2 – Automatic Speech Recognition

- [ ] Audio preprocessing.
- [ ] Initial ASR model integration.
- [ ] Transcription inference and postprocessing.
- [ ] Quality evaluation.

### Future Development

- Speaker Diarization.
- Meeting Summarization.
- Meeting Intelligence.
- Action Item and Decision Extraction.
- Knowledge Retrieval.

## Testing and Quality Assurance

See [docs/testing.md](docs/testing.md).

```bash
pytest
pytest -m 'unit and not integration'
pytest -m integration
pytest --cov=airameet_ai --cov-branch --cov-report=term-missing --cov-report=xml --cov-report=html
ruff check src tests main.py notebooks/AI-DS-01.py .github/scripts/ci_summary.py
ruff format --check src tests main.py notebooks/AI-DS-01.py .github/scripts/ci_summary.py
mypy src tests main.py
bandit -r src
pip-audit
```

See [docs/testing.md](docs/testing.md) for category markers, JUnit output, detailed report commands, and CI artifact guidance.

## Integration with AiraMeet

The AI Engine processes audio and produces structured outputs for the AiraMeet Core backend. Core remains responsible for business logic, users, meetings, and persistence.

## Development Guidelines

- Keep AI modules independent and modular.
- Separate model training from production inference.
- Keep large datasets and model weights outside Git.
- Store configuration examples without secrets.
- Add tests when implementing new functionality.

---

**Repository:** [AiraMeet/airameet-ai-engine](https://github.com/AiraMeet/airameet-ai-engine)

**Project:** AiraMeet – AI-Powered Meeting and Knowledge Management Platform.

## AI-DS-02: Arabic-English Text Normalization

`notebooks/AI-DS-02.ipynb` is the source implementation. Its Unicode cleanup,
Arabic diacritic and orthographic rules, punctuation handling, transformation
order, and regression examples are preserved in reusable modules under
`src/airameet_ai/data_engineering/normalization/`. Modules cover Arabic
orthography, unchanged English and mixed text, selected punctuation, and the
ordered Unicode/text processor. It exposes `TextProcessor` and `normalize_text`; import with
`from airameet_ai.data_engineering.normalization.text_processor import TextProcessor`.
Dataset input reuses the
existing inspection loader; validation and CSV export live in `validation/`
and `exporting/`. `text_pipeline.py`
coordinates these stages and also reproduces the
notebook's in-memory unified schema checks. Only the `text` column is changed;
input rows and other columns are retained in the exported source metadata.

The input directory must contain the notebook files `Erzen_metadata.csv` and
`arabic-english-metadata.xlsx`, or the repository layout
`ArZen_Prepared/metadata.csv` and `Arabic-English-ASR/metadata.xlsx`. The task
uses UTF-8 CSV input and exports `Erzen_cleaned_metadata.csv` and
`Arabic_English_cleaned_metadata.csv` as UTF-8 with BOM under
`data/processed/Arabic-English-ASR/`. Raw input files are never overwritten.

Run only this task with:

```bash
python main.py --list-tasks
python main.py --task AI-DS-02
python main.py --task AI-DS-02 --verbose
python main.py --task AI-DS-02 --input /path/to/dataset
python main.py --task AI-DS-02 --output /path/to/output
pytest tests/unit/ -v
pytest tests/integration/ -v
pytest tests/ -v
pytest tests/unit/data_engineering/normalization/ -v
```

AI-DS-02 runs independently of AI-DS-01. Future tasks can register an ID in
`main.py` and reuse these technical components without task-specific packages.

## AI-DS-03: Leak-Free Grouped Dataset Release

`python main.py --task DATASET-RELEASE` reads AI-DS-02 cleaned CSV exports from
`data/processed/Arabic-English-ASR/` and creates a new `data-v1.1` release under
`data/releases/data-v1.1/`. Its required inputs are
`Erzen_cleaned_metadata.csv` and `Arabic_English_cleaned_metadata.csv`, plus the
source audio under `data/ArZen_Prepared/` and `data/Arabic-English-ASR/`.
Override the metadata input directory with `--input` and the new release
directory with `--output`. Existing release directories are never overwritten.
After release generation, run
`python main.py --task DATASET-CONSOLIDATION --mode merge` to create the
portable `data/asr-dataset/` dataset. Then `python main.py --task AI-DS-03`
validates its manifests and audio and writes consolidated statistics.
The v1.1 workflow parses Erzen interview sessions from
verified source recording identifiers, gives each Arabic-English WAV a distinct
recording ID, and links it to an Erzen session only after an exact SHA256 match.
Unmatched Arabic-English session IDs remain unknown. Exact duplicate audio stays
in one split, while transcript mismatches are retained and reported for review.
Audio is copied and harmonized to mono 16 kHz PCM16 in the new release. The
release report does not claim session independence for unmatched Arabic-English
records and marks unresolved transcript conflicts.

The prior v1.0 artifacts remain in place. The original v1.0 implementation is
still available as `GroupedReleasePipeline`. The
release includes corrected CSV metadata, harmonized audio copies, deterministic
JSONL manifests, SHA256 checksums, and JSON/Markdown audit reports. Its split
targets 80/10/10 recording-group proportions using seed 42; utterance shares can
differ because Erzen interview sessions contain unequal numbers of utterances.
The exact-hash duplicate report retains both copies and every transcript pair.
Its 593 normalized-text mismatches are left unadjudicated and the release is
marked as requiring review before model training. No unmatched Arabic-English
record is claimed to have session-level independence. The output directory is
created atomically and an existing destination causes a failure. Central report
copies are stored under the categorized `artifacts/data_engineering/reports/`
tree; report archival refuses to replace different content.
