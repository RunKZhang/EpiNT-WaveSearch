# EpiNTWaveSearch

**Interactive waveform retrieval for scalp EEG and intracranial EEG (iEEG), powered by EpiNT.**

EpiNTWaveSearch is an interactive application for finding similar waveforms in long-duration EEG recordings using pretrained EpiNT representations, without additional task-specific training.

Users can select a waveform of interest, retrieve similar events across selected channels, compare aligned waveforms, navigate to their original locations in the recording, and organize confirmed events into collections for further review.


![EpiNTWaveSearch interface showing waveform selection, ranked events, and aligned waveform comparisons](assets/EpiNTWaveSearch.png)

## Quick start

From the root directory of the repository, run:

```bash
conda create -n epintwavesearch python=3.10 pip -y
conda activate epintwavesearch
python -m pip install .
python -m streamlit run app.py --server.address 127.0.0.1
```

Open the local URL displayed by Streamlit in your browser.

## Usage

1. **Open a recording.** The application loads a synthetic scalp EEG recording (`data/synthetic/scalp_demo.edf`) by default. To open another recording, click **Open EDF**.
2. **Build an index.** Open **Analysis settings**, select the recording modality, review the recommended channels, and configure the preprocessing settings. Click **Preprocess and build index** to preprocess the selected channels and extract EpiNT embeddings.
3. **Search for similar waveforms.** Select a waveform of interest on a single channel and click **Find similar waveforms**. The application retrieves and ranks similar events across the selected channels.
4. **Review retrieved events.** Select a candidate to compare its aligned waveform with the query. Click **Locate** to inspect the event in the context of the original recording.
5. **Organize events.** Click **Add to collection** to save an event together with its matching channels. Use **Load more** to retrieve additional candidates and **Search history** to revisit previous searches under the current recording and analysis settings.

To explore iEEG retrieval, open `synthetic/intracranial_demo.edf` and select iEEG under **Analysis settings**.

## Supported recordings

EpiNTWaveSearch supports standard EDF and continuous EDF+ (EDF+C) files, processing one recording at a time.

Users can select voltage channels and optionally apply a 50 or 60 Hz notch filter.

Two synthetic recordings are included for demonstration:

| Example recording | Modality | Duration | Signal channels |
|---|---|---:|---:|
| `scalp_demo.edf` | Scalp EEG | 65 s | 19 |
| `intracranial_demo.edf` | iEEG | 65 s | 8 |

## How it works

### Feature indexing

EpiNT encodes each window of 3,072 samples into twelve 512-dimensional patch embeddings.

Scalp EEG and iEEG are resampled to 256 Hz and 1,024 Hz, respectively, while maintaining a common input length.

| Modality | Sampling rate | Window duration | Patch duration |
|---|---:|---:|---:|
| Scalp EEG | 256 Hz | 12 s | 1 s |
| iEEG | 1,024 Hz | 3 s | 0.25 s |

The frozen EpiNT encoder extracts patch-level representations from the selected channels and stores them in a reusable feature index. Encoding uses CUDA when available and falls back to CPU execution otherwise.

### Waveform retrieval

A query representation is constructed by aggregating patch embeddings overlapping the selected waveform, accounting for temporal overlap and the original embedding norms.

Indexed embeddings are ranked by cosine similarity, excluding the query interval across all channels.

Within successive pools of 500 candidate matches, normalized cross-correlation is used for waveform alignment, and amplitude agreement is incorporated into candidate reranking.

Temporally adjacent matches are grouped into events, with at most one match per channel within each event. Up to five ranked events are displayed per page.

Once the index is built, retrieval runs entirely on the CPU without additional model inference.

## Model weights and local storage

The pretrained EpiNT checkpoint is included at:

```text
weight/model.safetensors
```

Set the `EPINT_WEIGHTS` environment variable to specify an alternative path to the same checkpoint.

By default, application data are stored locally in `var/`. Set the `EPINT_STORE` environment variable to change the storage directory.

| Path | Contents |
|---|---|
| `var/index/` | Reusable feature indices |
| `var/review.sqlite` | Search history, event collections, and review decisions |

Feature indices can be rebuilt when needed. Back up `var/review.sqlite` to preserve review data.


## License and intended use

The source code is licensed under the [Apache License 2.0](LICENSE).

EpiNTWaveSearch is a research prototype developed to demonstrate the potential practical applications of pretrained EpiNT representations in EEG waveform retrieval.

The application is intended for research and exploratory use.