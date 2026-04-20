# Urdu Speech Transcription Pipeline

An automated pipeline for extracting, transcribing, and transliterating Urdu speech from video recordings using OpenAI Whisper, designed to run on Google Colab with GPU acceleration.

---

## Project Overview

This pipeline processes MP4 video clips containing Urdu speech and produces structured CSV transcripts with word-level confidence scoring. Each word is classified by transcription confidence, and a full accuracy report is generated per clip and across all clips combined.

**Pipeline capabilities:**
- Extracts and preprocesses audio from MP4 video files
- Transcribes Urdu speech using Whisper large-v3-turbo
- Assigns confidence labels to every transcribed word (HIGH / MEDIUM / LOW / VERY LOW)
- Transliterates Urdu script to Roman Urdu
- Saves results to Google Drive after every clip (crash-safe)
- Automatically skips clips already processed on resumption
- Generates a combined accuracy report across all 48 clips
- Extracts low-confidence words for dictionary-driven accuracy improvement

---

## Output Format

Each clip produces a CSV file (`clipN_transcript.csv`) with the following columns:

| Column | Description |
|---|---|
| `clip_number` | Numeric clip identifier |
| `clip_name` | Source video filename |
| `timestamp` | Time of the word in the clip (M:SS) |
| `segment_start` | Start time of the containing segment |
| `segment_end` | End time of the containing segment |
| `segment_avg_logprob` | Average log-probability of the segment |
| `word` | Transcribed Urdu word |
| `word_confidence` | Whisper confidence score (0–100) |
| `status` | Confidence label: HIGH / MEDIUM / LOW / VERY LOW |
| `urdu_sentence` | Full Urdu sentence containing the word |
| `roman_sentence` | Roman Urdu transliteration of the sentence |
| `correction` | Reserved for manual corrections by a reviewer |

**Confidence thresholds:**

| Label | Score Range | Meaning |
|---|---|---|
| HIGH | ≥ 90% | Reliable transcription |
| MEDIUM | 70–89% | Acceptable transcription |
| LOW | 50–69% | Uncertain — review recommended |
| VERY LOW | < 50% | Unreliable — manual correction needed |

An accuracy summary block is appended at the bottom of each CSV file.

---

## Results

The pipeline was run across 48 video clips (~30 minutes each) using multiple Google Colab accounts.

| Metric | Value |
|---|---|
| Total clips processed | 48 |
| Total words transcribed | 186,388 |
| Overall accuracy (HIGH + MEDIUM) | **89.4%** (baseline) |
| Clean word rate (HIGH only) | 70.2% |
| Error rate (LOW + VERY LOW) | 10.6% |

> **Note:** The 89.4% figure is the baseline accuracy before dictionary expansion. After running Cell 13 and updating the WORD_DICT in Cell 9 with verified low-confidence words, accuracy on future clips is expected to improve. A significant portion of LOW and VERY LOW words were identified as correct Urdu words affected by a Unicode variant issue described in the Technical Details section.

---

## Notebook Structure

The pipeline is organised into 13 cells. Run Cells 1–11 in order on first use. On subsequent runs after a disconnection, only **Cell 2 and Cell 11** need to be re-run. Cells 12 and 13 are run once at the end after all clips are complete.

| Cell | Purpose | When to run |
|---|---|---|
| **Cell 1** | Install libraries | Once per session |
| **Cell 2** | Configuration — set clip list for this account | Once per session + after disconnection |
| **Cell 3** | GPU detection and local folder setup | Once per session |
| **Cell 4** | Google Drive authentication and clip inventory | Once per session |
| **Cell 5** | Define `download_clip()` | Once per session |
| **Cell 6** | Define `extract_audio()` | Once per session |
| **Cell 7** | Load Whisper model and define `transcribe()` | Once per session |
| **Cell 8** | Define `filter_and_clean()` | Once per session |
| **Cell 9** | Define `transliterate()` and WORD_DICT | Once per session |
| **Cell 10** | Define `build_and_save()` | Once per session |
| **Cell 11** | Main processing loop — runs all clips | Once per session + after disconnection |
| **Cell 12** | Generate combined report from all 48 clips | Once — after all clips complete |
| **Cell 13** | Extract low-confidence words for dictionary review | Once — after all clips complete |

---

## Setup Instructions

### Prerequisites

- A Google account with Google Colab access
- GPU runtime enabled in Colab (Runtime → Change runtime type → T4 GPU)
- Access to the shared Google Drive folder containing the source clips

### Step 1 — Open the notebook in Colab

Upload `urdu_speech_transcription_pipeline.ipynb` to Google Colab or open it directly from GitHub.

### Step 2 — Configure your clip assignment (Cell 2)

Edit the `CLIPS_TO_PROCESS` list to include only the clips assigned to your account:

```python
CLIPS_TO_PROCESS = [
    'clip1.mp4',
    'clip2.mp4',
    'clip3.mp4',
    # add your assigned clips here
]
```

### Step 3 — Authenticate Google Drive (Cell 4)

When Cell 4 runs, Colab will display a Google account authorisation prompt. Click the link, sign in with the Google account whose Drive should receive the transcript files, and paste the authorisation code back into the notebook.

### Step 4 — Run all cells in order

Run Cells 1 through 11 in sequence. Cell 11 will process all assigned clips and save each transcript to Drive immediately upon completion.

### Step 5 — Generate the combined report (Cell 12)

After all 48 clips have been processed across all accounts and their CSV files collected into a single folder, run Cell 12 to produce `FINAL_COMBINED_REPORT.csv`.

### Step 6 — Extract low-confidence words (Cell 13)

Run Cell 13 to produce `low_confidence_words.csv`. Share this file with the developer to update the transliteration dictionary in Cell 9 and improve accuracy on future runs.

---

## Multi-Account Processing

The 48 clips can be distributed across multiple Google Colab accounts to stay within session time limits. Each account processes a separate subset of clips defined in Cell 2.

**Suggested distribution across 4 accounts:**

| Account | Clips |
|---|---|
| Account 1 | clip1.mp4 – clip12.mp4 |
| Account 2 | clip13.mp4 – clip24.mp4 |
| Account 3 | clip25.mp4 – clip36.mp4 |
| Account 4 | clip37.mp4 – clip48.mp4 |

All accounts write their results to the same shared Google Drive folder. The pipeline automatically skips clips that already have a completed transcript, so accounts can be run in any order and restarted at any time without producing duplicate output.

**To share the results folder between accounts:**
1. In Google Drive, right-click the results folder
2. Select Share → add the second account as Editor
3. In Cell 4 of the second account's notebook, update `PERSONAL_RESULTS_DIR` to the shared folder path

---

## Resuming After a Disconnection

If a Colab session disconnects mid-run:

1. Reopen the notebook
2. Run **Cell 2** to reload the configuration
3. Run **Cell 11** to resume processing

The pipeline checks for existing transcript files before processing each clip. Any clip with a completed CSV on Drive will be skipped automatically. No data is lost and no clip is processed twice.

---

## Continuous Accuracy Improvement

The pipeline includes a built-in accuracy improvement cycle driven by Cell 13 and the `WORD_DICT` in Cell 9.

### How it works

After each batch of clips is processed, Cell 13 analyses all transcript CSVs and produces a ranked list of LOW and VERY LOW confidence words sorted by frequency. A developer reviews this list and adds verified correct words to the `WORD_DICT` in Cell 9. On the next pipeline run, those words receive direct dictionary matches and their confidence scores improve.

### The improvement cycle

```
Process clips (Cell 11)
        ↓
Extract low-confidence words (Cell 13)
        ↓
Developer reviews low_confidence_words.csv
        ↓
Verified words added to WORD_DICT in Cell 9
        ↓
Next batch of clips runs with improved accuracy
```

### Why words receive low confidence scores

**Cause 1 — Unicode variant mismatch (ھ vs ہ)**

This is the most significant cause identified from the 48-clip analysis. Whisper frequently transcribes Urdu words using do-chashmi-he (ھ, U+06BE) instead of the standard gol-he (ہ, U+06C1). For example:

| Whisper output | Standard spelling | Meaning |
|---|---|---|
| ھے | ہے | is / are |
| وھ | وہ | he / she / it |
| ھیں | ہیں | are (plural) |
| یھ | یہ | this |
| نھیں | نہیں | no / not |

Both spellings represent the same word but because the Unicode characters differ at the byte level, the dictionary lookup fails and the word receives no confidence boost. The expanded WORD_DICT in Cell 9 includes both variants for all high-frequency affected words.

**Cause 2 — Genuine missing vocabulary**

Common Urdu words, grammatical particles, proper nouns, city names, and domain-specific terms not yet present in WORD_DICT. These are correct transcriptions but the dictionary cannot confirm them, so they score lower.

### What not to add to the dictionary

Do not add words that are LOW or VERY LOW because Whisper transcribed them incorrectly. If Whisper wrote the wrong word entirely, adding it to the dictionary would permanently lock in the error. Use the `correction` column in the transcript CSV to flag such words for human review instead.

---

## Generating the Combined Report (Cell 12)

Once all 48 clip transcripts have been collected into a single folder, run Cell 12.

**Cell 12 produces `FINAL_COMBINED_REPORT.csv` containing:**
- All word-level transcription rows from all 48 clips in clip-number order
- Per-clip accuracy statistics
- Grand accuracy summary across all 48 clips

**To share the combined report:**
1. Open Google Drive
2. Right-click `FINAL_COMBINED_REPORT.csv`
3. Select Share → enter the recipient's email address

---

## Technical Details

### Audio Preprocessing

Each clip undergoes two-stage audio processing before transcription:

1. **Raw extraction** — ffmpeg extracts the audio track and converts it to 16 kHz mono PCM WAV, the native input format expected by Whisper
2. **Signal enhancement** — a high-pass filter (80 Hz cutoff) removes low-frequency background noise, followed by EBU R128 loudness normalisation to ensure consistent input levels across all clips

### Hallucination Filtering

Whisper occasionally produces hallucinated segments — text that does not correspond to actual speech. The pipeline detects and removes these using five quality signals. Segments failing two or more signals are discarded:

- Average log-probability below -1.0
- No-speech probability above 0.6
- Compression ratio above 2.4 (repetitive output pattern)
- Speaking rate outside 0.3–7.0 words per second
- Segment text shorter than 3 characters

### Transliteration

Urdu text is transliterated to Roman Urdu using a three-level priority system:

1. **WORD_DICT** — direct word lookup covering common words, grammatical particles, proper nouns, and domain vocabulary. Always checked first. Includes both standard ہ and Whisper-variant ھ spellings
2. **COMBINATIONS** — multi-character pattern substitution applied before individual character mapping. Handles aspirated consonants and common letter clusters
3. **CHAR_MAP** — character-by-character substitution for any remaining Urdu characters

### Unicode Variant Handling

Whisper was trained on mixed data sources and inconsistently uses two different Unicode characters for the Urdu letter "he":

- **ہ** (gol-he, U+06C1) — standard Urdu orthography
- **ھ** (do-chashmi-he, U+06BE) — frequently output by Whisper for common words

The WORD_DICT in Cell 9 explicitly maps both variants to ensure consistent transliteration regardless of which character Whisper uses. Cell 8 also applies a Unicode normalisation map that corrects Arabic Unicode characters to their Urdu equivalents where applicable.

---

## Repository Structure

```
urdu_speech_transcription_pipeline.ipynb   Main notebook (13 cells)
README.md                                  This file
```

---

## Dependencies

| Package | Purpose |
|---|---|
| `faster-whisper` | Whisper model inference |
| `ctranslate2` | Optimised CTranslate2 inference engine |
| `soundfile` | Audio file metadata |
| `google-api-python-client` | Google Drive API |
| `google-auth` | Google service account authentication |
| `ffmpeg` | Audio extraction and preprocessing (system package) |
| `torch` | GPU detection and memory management |

All Python dependencies are installed automatically by Cell 1.

