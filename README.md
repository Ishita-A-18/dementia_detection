# Dementia Detection from Speech Transcripts (DementiaBank Pitt, Cookie Theft)

Binary classification of **dementia vs. healthy control** from transcripts of
the Cookie Theft picture description task, using handcrafted linguistic
features, TF-IDF and pretrained sentence embeddings, with leakage-safe
evaluation.

> **Note on earlier results.** Versions of this repository before the
> rebuild reported 93.4% accuracy. That number was invalid: the AD class
> was ~90% *sentence-construction and story-recall* transcripts while the
> control class was ~99% Cookie Theft, so the classifiers were mostly
> recognising the task. In addition, the pylangacq participant filter had
> silently stopped working, so investigator speech was included, and filler
> words were stripped (making the disfluency features all zero). All three
> problems are fixed; see [THESIS_REPORT.md](THESIS_REPORT.md) for the
> current results.

## Data

Read directly from `datasets/` (unzipped DementiaBank corpora):

| Cohort (`--cohort`) | Dementia | Control |
|---|---|---|
| `dementia` (default) | all of `Pitt/Dementia/cookie` (309 transcripts, 194 speakers: probable AD 234, possible AD 21, MCI 42, vascular 5, other 7) | `Pitt/Control/cookie` (243 transcripts, 99 speakers) |
| `ad` | probable + possible AD only (255 transcripts, 168 speakers) | same |

* Only the participant's speech (`*PAR` tier) is used; the investigator is excluded.
* Many participants have several visits (`003-0.cha`, `003-2.cha`, ...). All
  transcripts of one speaker are always in the same CV fold.
* `Lu` (54 speakers, Cookie Theft, dementia vs control) is used as an
  external test set. The other corpora in `datasets/` use different tasks
  or diagnoses (aphasia, MCI-only, unlabelled), so they are not comparable.

**Data use:** DementiaBank data may not be redistributed (see the
DementiaBank data use agreement). Keep `datasets/` and the `.zip` files out
of any public repository.

## Code layout

```
dementia/                     shared package (used by every script)
  data.py                     CHAT parser + corpus loader (no pylangacq dependency)
  features.py                 linguistic features, grouped
  evaluation.py               models + repeated speaker-grouped CV
  timing.py                   speech-timing features from CHAT utterance time-stamps
  audio.py                    acoustic features + wav2vec2 embeddings, PAR segments only
  fusion.py                   per-modality pipelines, early and late fusion
dementia_detection_pipeline.py  main text experiment
multimodal_fusion.py          text + speech (timing / acoustic / wav2vec2) fusion
feature_ablation.py           univariate stats, group ablation, permutation importance
asr_robustness.py             simulated ASR errors, features re-extracted from noisy text
asr_whisper.py                real ASR (faster-whisper) on the participant's speech, WER + classification
adress_benchmark.py           ADReSS 2020 official train/test benchmark (dementia/adress.py loader)
significance.py               corrected repeated-CV t-test + speaker bootstrap for key comparisons
make_figures.py               thesis figures -> results/figures/
embeddings_baseline.py        sentence-transformer embeddings
cross_corpus_eval.py          train Pitt -> test Lu
age_confound.py               age-only baseline + age-matched evaluation
cha_to_txt.py                 export participant speech as plain text
results/                      all CSV outputs (+ logs/)
```

## Features

| Group | Features | From ASR? |
|---|---|---|
| lexical | n_words, n_utterances, mean utterance length, TTR, MATTR (w=25), Brunet's W, Honoré's R, mean word length | yes |
| pos | noun / verb / pronoun / adjective / adverb / determiner rates, pronoun:noun, verb:noun (from the CHAT `%mor` tier, or NLTK for plain text) | yes (NLTK) |
| disfluency | filler rate (uh, um, ...), immediate word repetition rate | partly (ASR often drops fillers) |
| semantic | Cookie Theft information units (21 concepts: boy, cookie, stool, overflowing, ...) and their density | yes |
| annotation | retracing `[/]`, reformulation `[//]`, fragments `&+`, pauses `(.)`, error codes `[*]`, incomplete / off-task / ungrammatical utterances | **no**: only a human transcriber provides these |

### Speech features

| Modality | Features | Needs |
|---|---|---|
| timing (10) | task duration, speaking time, speaking ratio, speech rate (words/s), mean / max utterance duration, mean / max pause between utterances, long pauses (> 2 s) per minute, response latency after the investigator | CHAT time-stamps only (all 552 Pitt Cookie Theft files have them) |
| acoustic (52) | pauses inside utterances, voiced ratio, F0 mean / SD / range (semitones), intensity mean / SD, spectral centroid / bandwidth / flatness / roll-off, ZCR, 13 MFCC means / SDs + delta-MFCC SDs; or eGeMAPSv02 (88) with `--acoustic egemaps` | recordings |
| wav2vec2 (768) | mean-pooled `facebook/wav2vec2-base` hidden states | recordings |

Recordings contain the investigator too: all acoustic features are computed
on the participant's utterances only, cut out using the CHAT time-stamps.

### Getting the audio

The recordings are not in this repository. Download the Pitt **Cookie
Theft** media from the DementiaBank media server (same DementiaBank
membership as the transcripts) and keep the folder structure:

```
<audio_dir>/Dementia/cookie/001-0.mp3 ...
<audio_dir>/Control/cookie/002-0.mp3 ...
```

`download_pitt_audio.py` does this for exactly the 552 recordings that match
the transcripts, preferring the noise-removed `.wav` files and skipping
files already downloaded. The server uses the TalkBank browser login, so
pass the `Cookie` header from your logged-in browser (steps in
`python download_pitt_audio.py --help`):

```bash
python download_pitt_audio.py --cookie "PASTE-THE-COOKIE-VALUE"
```

The media folder is https://media.talkbank.org/dementia/English/Pitt/
(`Dementia/cookie/`, `Control/cookie/`). Use `Pitt`, not `Pitt-orig`: the
transcript time-stamps belong to the noise-removed `Pitt` recordings.
`pitt_audio/` is git-ignored.

`.mp3` is read directly by `soundfile` (no ffmpeg needed). Then:

```bash
python multimodal_fusion.py --audio_dir <audio_dir>              # + acoustic (~10 min)
python multimodal_fusion.py --audio_dir <audio_dir> --wav2vec2   # + wav2vec2 (~45 min on CPU, cached)
```

Features are cached in `results/audio_*.csv`, so interrupted runs resume.

## Evaluation

* Stratified, **speaker-grouped** 5-fold CV, **repeated 10 times** with
  different shuffles; every metric is reported as mean ± std over repeats.
  All models are compared on identical folds.
* Positive class = **dementia** (sensitivity = dementia detected, specificity = controls correctly cleared).
* Baselines: majority class and transcript length only, as sanity checks
  that the task can't be solved by a trivial cue.

## Running

```bash
pip install -r requirements.txt

python dementia_detection_pipeline.py              # main results  (~7 min)
python dementia_detection_pipeline.py --cohort ad
python feature_ablation.py                         # feature analysis
python asr_robustness.py                           # simulated ASR errors
python embeddings_baseline.py                      # needs sentence-transformers
python cross_corpus_eval.py                        # Pitt -> Lu
python age_confound.py                             # after the main pipeline
python multimodal_fusion.py                        # text + timing fusion (audio: see above)
```

Every script accepts `--help`, `--cohort`, `--out_dir`, and (where relevant) `--n_repeats`.

## Limitations / next steps

* **ASR** is simulated (random substitutions / deletions / insertions plus
  filler removal). The real experiment is to transcribe the Pitt audio
  (DementiaBank media access) with e.g. Whisper and rerun the main pipeline
  on the ASR text; `features_from_utterances()` already handles plain text.
* **Audio**: the acoustic and wav2vec2 paths have been tested end to end
  on synthetic recordings only. They have no real-data results until the
  DementiaBank media is downloaded.
* Pitt's control group is smaller and the groups differ in age and
  education; the official ADReSS subset is age/gender-balanced and is the
  standard benchmark split if you can obtain it.
