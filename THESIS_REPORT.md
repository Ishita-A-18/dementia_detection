# Dementia Detection from Picture-Description Transcripts — Results

All numbers in this report are produced by the scripts in this repository
and saved under `results/`. Unless stated otherwise: Pitt corpus, Cookie
Theft task, participant speech only, **10 × repeated stratified
speaker-grouped 5-fold cross-validation**, mean ± standard deviation over
the 10 repeats, positive class = dementia.

---

## 0. Correction to the mid-semester results

The mid-semester pipeline reported 93.4% accuracy. That result is not valid
and is superseded by this report. Three defects were found:

1. **Task confound.** The "AD" folder was 236 sentence-construction, 43
   story-recall, 3 fluency, 2 DePaul (PPA) and only 31 Cookie Theft
   transcripts, while the "HC" folder was 241 Cookie Theft transcripts.
   The classifiers were largely identifying *which task* was being
   performed.
2. **Investigator speech included.** The pylangacq call
   `words(participants="PAR")` raises an error in pylangacq ≥ 0.19; a bare
   `except` fell back to all speakers, so the interviewer's prompts (which
   differ by task) were part of every "participant" text.
3. **Disfluencies erased.** pylangacq strips CHAT filler codes (`&-uh`),
   so `filler_count`/`filler_rate` were 0 for nearly every transcript.

Further issues fixed: the positive class was HC rather than AD (so reported
F1 / precision / recall referred to controls); `SelectKBest(k=20)` on 11
features did nothing; the "ASR robustness" script added Gaussian noise to
feature values instead of corrupting text; ablation differences were 1–2
test samples on a single 106-sample split.

The rebuilt pipeline reads `datasets/Pitt/{Dementia,Control}/cookie`
directly with a purpose-written CHAT parser.

---

## 1. Data

| | Transcripts | Speakers | Diagnoses |
|---|---|---|---|
| Dementia | 309 | 194 | probable AD 234, possible AD 21, MCI 42, vascular 5, memory 3, other/unknown 4 |
| Control | 243 | 99 | — |
| **Total** | **552** | **292**¹ | |

¹ One speaker ID appears in both groups (diagnosis changed between
visits); it is treated as one speaker, so it never spans train and test.

Demographics (transcripts with recorded age): dementia 71.3 ± 8.7 years,
control 64.2 ± 8.0 years; 61% / 63% female. The age difference is a
potential confound; see §5.

A stricter **AD-only cohort** (probable + possible AD vs control; 498
transcripts, 267 speakers) is reported in §7.

---

## 2. Features (29 handcrafted)

| Group | Features |
|---|---|
| Lexical (8) | words, utterances, mean utterance length, TTR, MATTR (window 25), Brunet's W, Honoré's R, mean word length |
| Part of speech (8) | noun, verb, pronoun, adjective, adverb, determiner rates; pronoun:noun and verb:noun ratios (from the CHAT `%mor` tier) |
| Disfluency (2) | filler rate, immediate word-repetition rate |
| Semantic (2) | Cookie Theft information units (21 concepts, adapted from the list in Croisile et al. 1996, as also used by Fraser et al. 2016) and information-unit density |
| Transcriber annotation (9) | rates of retracing `[/]`, reformulation `[//]`, fragments, pauses, word errors `[*]`, unintelligible words; proportion of incomplete, off-task `[+ exc]` and ungrammatical `[+ gram]` utterances |

The annotation group depends on manual CHAT transcription and would not be
available from an automatic speech recogniser, so results are reported with
and without it.

---

## 3. Main classification results

`results/main_results_dementia.csv`

| Model | Accuracy | Balanced acc. | Sensitivity | Specificity | F1 | AUC |
|---|---|---|---|---|---|---|
| Majority class | 0.560 | 0.500 | 1.000 | 0.000 | 0.718 | 0.500 |
| Transcript length only + LR | 0.537 ± 0.003 | 0.525 | 0.626 | 0.423 | 0.602 | 0.554 ± 0.009 |
| Age only + LR² | 0.648 ± 0.004 | 0.647 | 0.653 | 0.642 | 0.690 | 0.717 ± 0.002 |
| **Handcrafted (29) + Logistic Regression** | **0.780 ± 0.014** | 0.784 | 0.754 | 0.813 | 0.794 | **0.852 ± 0.009** |
| Handcrafted (29) + SVM (RBF) | 0.745 ± 0.007 | 0.749 | 0.713 | 0.786 | 0.758 | 0.841 ± 0.006 |
| Handcrafted (29) + Random Forest | 0.753 ± 0.009 | 0.752 | 0.765 | 0.738 | 0.777 | 0.836 ± 0.005 |
| Handcrafted w/o annotation (20) + LR | 0.755 ± 0.009 | 0.758 | 0.733 | 0.783 | 0.770 | 0.826 ± 0.005 |
| Handcrafted w/o annotation (20) + SVM | 0.744 ± 0.006 | 0.746 | 0.727 | 0.766 | 0.761 | 0.821 ± 0.004 |
| Handcrafted w/o annotation (20) + RF | 0.743 ± 0.012 | 0.740 | 0.763 | 0.718 | 0.769 | 0.813 ± 0.006 |
| **TF-IDF (1–2-grams) + Logistic Regression** | **0.788 ± 0.006** | 0.790 | 0.776 | 0.803 | 0.804 | 0.861 ± 0.005 |
| TF-IDF (1–2-grams) + Linear SVM | 0.786 ± 0.005 | 0.789 | 0.768 | 0.810 | 0.801 | **0.862 ± 0.005** |
| MiniLM-L6 sentence embeddings + LR³ | 0.752 ± 0.011 | 0.752 | 0.755 | 0.749 | 0.773 | 0.821 ± 0.009 |
| MiniLM-L6 sentence embeddings + SVM³ | 0.762 ± 0.008 | 0.763 | 0.755 | 0.770 | 0.780 | 0.853 ± 0.004 |

² 459 transcripts with recorded age (`results/age_confound_dementia.csv`).
³ `all-MiniLM-L6-v2`, utterance embeddings mean-pooled (`results/embeddings_all-MiniLM-L6-v2_dementia.csv`).

**Observations**

* The trivial baselines (majority, transcript length) are near chance, so
  the task cannot be solved from a superficial cue in the rebuilt data.
* Interpretable handcrafted features with logistic regression (78.0%,
  AUC 0.85) are close to bag-of-words TF-IDF (78.8%, AUC 0.86), and to
  frozen sentence embeddings. The differences between the best systems
  (~1 accuracy point) are within about one standard deviation and are
  not statistically significant (§10).
* Linear models do as well as or better than RBF-SVM / random forest,
  which is expected with ~440 training transcripts per fold.
* Removing the manual-annotation features costs 2.5 accuracy points
  (AUC 0.852 → 0.826), the cost of losing transcriber-coded disfluency
  information.

**Context.** These figures are in the range reported for text-only
models on Pitt Cookie Theft. Fraser et al. (2016) reached 81.92%
(10-fold CV, logistic regression) with the 35 top-ranked of 370
linguistic and acoustic features, selected inside each fold; with all 370
features their accuracy fell to 58.51%. On the balanced ADReSS 2020
benchmark the official linguistic baseline is 75.0% test accuracy (Luz et
al. 2020). Direct comparison with those numbers requires the same split,
which is done in §7.1.

---

## 4. Which linguistic markers matter?

### 4.1 Univariate group differences
`results/feature_stats_dementia.csv` — one transcript per speaker (first
visit, n = 292), Mann–Whitney U, rank-biserial effect size r (positive =
higher in dementia), Benjamini–Hochberg FDR. **19 of 29 features differ at
q < 0.05.** Strongest:

| Feature | Dementia mean | Control mean | r | q (FDR) |
|---|---|---|---|---|
| Information units (of 21) | 9.5 | 13.2 | −0.56 | 1.4 × 10⁻¹³ |
| Reformulation rate `[//]` | 0.021 | 0.011 | +0.33 | 2.1 × 10⁻⁵ |
| Fragment rate | 0.016 | 0.006 | +0.33 | 1.4 × 10⁻⁵ |
| Word-error rate `[*]` | 0.009 | 0.002 | +0.32 | 2.0 × 10⁻⁶ |
| Retracing rate `[/]` | 0.016 | 0.006 | +0.29 | 6.9 × 10⁻⁵ |
| Word-repetition rate | 0.014 | 0.005 | +0.29 | 6.5 × 10⁻⁵ |
| Mean word length | 4.0 | 4.1 | −0.28 | 4.5 × 10⁻⁴ |
| Noun rate | 0.191 | 0.214 | −0.27 | 7.1 × 10⁻⁴ |
| Information-unit density | 0.118 | 0.139 | −0.25 | 1.3 × 10⁻³ |
| Pause rate | 0.022 | 0.011 | +0.24 | 1.4 × 10⁻³ |
| Pronoun:noun ratio | 0.76 | 0.55 | +0.24 | 1.8 × 10⁻³ |
| Pronoun rate | 0.132 | 0.114 | +0.22 | 4.2 × 10⁻³ |

The pattern matches the clinical literature: people with dementia convey
less picture content, use fewer nouns and more pronouns (word-finding
difficulty / "empty speech"), and produce more repetitions, self-corrections
and pauses.

### 4.2 Group ablation
`results/group_ablation_dementia.csv` — logistic regression, same folds for
every condition; Δ is paired over the 10 repeats.

| Condition | Features | AUC | ΔAUC vs all |
|---|---|---|---|
| All features | 29 | 0.852 | — |
| without lexical | 21 | 0.850 | −0.003 ± 0.003 |
| without POS | 21 | 0.835 | −0.018 ± 0.004 |
| without disfluency | 27 | 0.854 | +0.002 ± 0.002 |
| without semantic | 27 | 0.842 | −0.010 ± 0.003 |
| without annotation | 20 | 0.826 | −0.027 ± 0.006 |
| only lexical | 8 | 0.699 | |
| only POS | 8 | 0.706 | |
| only disfluency | 2 | 0.641 | |
| only semantic | 2 | **0.776** | |
| only annotation | 9 | 0.756 | |

Two information-unit features alone reach AUC 0.78. Removing the
disfluency group costs nothing because the annotation group carries the
same information (`[/]` retracing ≈ word repetition).

### 4.3 Permutation importance
`results/permutation_importance_dementia.csv` — AUC drop when a feature is
shuffled in the test fold (mean over 50 folds): information units 0.101,
verb rate 0.048, off-task utterances 0.035, noun rate 0.023, mean word
length 0.020, word-error rate 0.016, reformulation rate 0.013.

---

## 5. Is the model just detecting age?

`results/age_confound_dementia.csv` (`age_confound.py`)

| Analysis | AUC |
|---|---|
| Age only | 0.717 ± 0.002 |
| Handcrafted features (same 459 transcripts) | 0.858 ± 0.004 |
| Handcrafted + age | 0.878 ± 0.004 |
| **Age-matched subset**⁴: age only | 0.420 ± 0.025 |
| **Age-matched subset**: handcrafted + LR | **0.826 ± 0.031** |
| **Age-matched subset**: TF-IDF + LR | **0.835 ± 0.025** |

⁴ 166 speakers / 281 transcripts; within each 5-year age bin the larger
class is randomly subsampled (5 subsamples × 2 CV repeats); mean age 66.2
(dementia) vs 65.7 (control).

When age carries no information, the language models keep most of their
performance. The linguistic signal is therefore not an age proxy. Age adds
a little complementary information (0.858 → 0.878).

---

## 6. Generalisation to another corpus (Pitt → Lu)

`results/cross_corpus_dementia.csv` — trained on all of Pitt, tested on Lu
(54 speakers, Cookie Theft, 28 dementia / 26 control). POS tags from NLTK
for both corpora; annotation features excluded because transcription
conventions differ between sites. 95% CI by bootstrap over Lu speakers.

| Model | Accuracy | AUC (95% CI) | Sensitivity | Specificity | Within-Lu CV AUC |
|---|---|---|---|---|---|
| Handcrafted (no annotation) + LR | 0.667 | 0.777 (0.64–0.89) | 0.786 | 0.538 | 0.802 |
| TF-IDF + LR | 0.741 | 0.827 (0.70–0.93) | 0.964 | 0.500 | 0.834 |

Ranking (AUC) transfers well, close to what Lu achieves with its own
data. The decision threshold does not transfer: both models over-call
dementia on Lu (specificity ≈ 0.5), so a deployed system would need
site-specific calibration. Lu is small, so the intervals are wide.

---

## 7. AD-only cohort

Probable + possible AD (255 transcripts, 168 speakers) vs control (243,
99). `results/main_results_ad.csv`, `results/embeddings_all-MiniLM-L6-v2_ad.csv`,
`results/group_ablation_ad.csv`, `results/cross_corpus_ad.csv`.

| Model | Accuracy | Sensitivity | Specificity | F1 | AUC |
|---|---|---|---|---|---|
| Majority class | 0.512 | 1.000 | 0.000 | 0.677 | 0.500 |
| Transcript length only + LR | 0.529 ± 0.005 | 0.625 | 0.427 | 0.576 | 0.547 ± 0.012 |
| **Handcrafted (29) + LR** | **0.822 ± 0.010** | 0.797 | 0.847 | 0.821 | **0.902 ± 0.006** |
| Handcrafted (29) + SVM (RBF) | 0.789 ± 0.009 | 0.781 | 0.798 | 0.791 | 0.891 ± 0.005 |
| Handcrafted (29) + RF | 0.791 ± 0.009 | 0.789 | 0.792 | 0.794 | 0.876 ± 0.006 |
| Handcrafted w/o annotation (20) + LR | 0.798 ± 0.005 | 0.785 | 0.810 | 0.799 | 0.869 ± 0.004 |
| **TF-IDF + LR** | 0.838 ± 0.009 | 0.816 | 0.862 | 0.838 | 0.920 ± 0.005 |
| **TF-IDF + Linear SVM** | **0.840 ± 0.010** | 0.815 | 0.865 | 0.839 | **0.921 ± 0.005** |
| MiniLM-L6 embeddings + LR | 0.809 ± 0.011 | 0.804 | 0.816 | 0.812 | 0.896 ± 0.006 |
| MiniLM-L6 embeddings + SVM | 0.813 ± 0.007 | 0.807 | 0.819 | 0.815 | 0.906 ± 0.005 |

* Every model improves by 4–5 accuracy points over the broad dementia
  cohort. The 42 MCI cases (and a few vascular / other diagnoses) are the
  hardest to separate from controls, as expected for milder impairment.
* The feature analysis is unchanged in shape: information units remain
  the strongest single feature (r = −0.60, q = 5 × 10⁻¹⁵; permutation
  AUC drop 0.133), followed by off-task utterances, verb rate, mean word
  length and word-error rate. Ablation: without annotation ΔAUC −0.033,
  without lexical −0.016, without semantic −0.014, without POS −0.012.
* Cross-corpus (Pitt → Lu AD-only: 16 AD / 26 control): TF-IDF accuracy
  0.833, AUC 0.827 (95% CI 0.67–0.95); handcrafted accuracy 0.619, AUC 0.721
  (0.55–0.87). With only 42 Lu speakers these intervals are wide.

### 7.1 ADReSS 2020 benchmark (official split)

`adress_benchmark.py` → `results/adress_benchmark.csv`

ADReSS 2020 (Luz et al. 2020) is a subset of Pitt Cookie Theft, balanced
for age and gender: 108 training speakers (54 AD / 54 control) and 48 test
speakers (24 / 24), one transcript each. Test labels from DementiaBank's
`2020Labels.txt`. ADReSS writes fillers and word fragments in an older CHAT
form (`&uh`, `&lit`); `dementia/adress.py` rewrites them to the Pitt
convention so every feature has the same meaning.

**Protocol.** Models are trained only on the ADReSS training set (the test
speakers are also in Pitt, so no Pitt-trained model may be used). Each
model is fitted once on all 108 training speakers and evaluated once on
the test set; nothing is tuned on it. Cross-validation on the training set
(10 × 10-fold) is reported alongside, as many ADReSS papers do. The
pre-specified primary system is the best system of the main study (late
fusion of handcrafted + TF-IDF + timing), fixed before the test set was
used.

| Model | Train CV acc. | Train CV AUC | **Test acc.** (correct / 48) | 95% CI | Test F1 | Test AUC [95% CI] | Sens. / Spec. |
|---|---|---|---|---|---|---|---|
| Handcrafted (29) | 0.811 ± 0.019 | 0.911 | **0.813** (39) | 0.68–0.90 | 0.800 | 0.875 [0.77, 0.96] | 0.75 / 0.88 |
| Handcrafted w/o annotation (20) | 0.833 ± 0.025 | 0.909 | 0.750 (36) | 0.61–0.85 | 0.714 | 0.896 [0.80, 0.97] | 0.62 / 0.88 |
| TF-IDF | 0.881 ± 0.009 | 0.960 | 0.771 (37) | 0.63–0.87 | 0.732 | 0.885 [0.78, 0.96] | 0.62 / 0.92 |
| Speech timing (10) | 0.762 ± 0.019 | 0.804 | 0.625 (30) | 0.48–0.75 | 0.625 | 0.682 [0.52, 0.83] | 0.62 / 0.62 |
| Late: handcrafted + TF-IDF | 0.864 ± 0.023 | 0.948 | 0.792 (38) | 0.66–0.88 | 0.773 | 0.889 [0.79, 0.97] | 0.71 / 0.88 |
| **Late: handcrafted + TF-IDF + timing** (primary) | 0.881 ± 0.019 | 0.954 | **0.792** (38) | 0.66–0.88 | 0.783 | 0.859 [0.73, 0.96] | 0.75 / 0.83 |
| Late, ASR-feasible: w/o annot. + TF-IDF + timing | 0.896 ± 0.010 | 0.955 | 0.771 (37) | 0.63–0.87 | 0.756 | 0.873 [0.76, 0.96] | 0.71 / 0.83 |

Accuracy CI: Wilson; AUC CI: bootstrap over test speakers.

**Observations**

* The primary system reaches **79.2% test accuracy** (38/48), and the
  interpretable handcrafted model alone 81.3% (39/48). Both are above the
  official linguistic baseline of 75.0% (Luz et al. 2020), by 2–3 test
  speakers. With 48 test speakers one speaker is 2.1 points and the 95%
  intervals span ~0.65–0.90, so all text models are statistically
  indistinguishable on this test set and none is clearly better than the
  baseline.
* **Train-CV overestimates test accuracy**, by up to 11 points for TF-IDF
  (88.1% → 77.1%) — a gap also widely reported in the ADReSS literature.
  Bag-of-words models fit speaker- and session-specific vocabulary
  that transfers less well; the handcrafted features generalise best
  (81.1% CV → 81.3% test).
* The results are consistent with the main Pitt study: text ≫ timing
  (62.5% test), fusion and handcrafted features ≈ TF-IDF, and removing
  the annotation codes costs a few points.
* **Context (official test set, accuracy).** Challenge baselines
  (Luz et al. 2020): linguistic 75.0% (LDA), acoustic 62.5%. Balagopalan
  et al. (2020): fine-tuned BERT 83.3%, best feature-based model
  (SVM-RBF) 81.3%. Yuan et al. (2020): 89.6% with ERNIE fine-tuned on
  transcripts encoding pauses. The interpretable handcrafted model here
  (81.3%) equals the best feature-based result of Balagopalan et al.; the
  fine-tuned transformers are 2–8 points higher, i.e. 1–4 test speakers.

---

## 8. Robustness to ASR errors (simulation)

`results/asr_robustness_dementia.csv` — dementia cohort. The manual
transcript is converted to plain text and corrupted: fillers removed (as
Whisper-style ASR does), then each word substituted / deleted / followed by
an insertion with probability = WER (60 / 30 / 10%). Features are
re-extracted from the corrupted text (plain-text features only: lexical,
NLTK POS, disfluency, semantic; 20 features). 5 noise draws × grouped
5-fold CV. *Mismatched* = train on manual text, test on noisy; *matched* =
train and test on noisy text. The realised WER matched the target to within
0.1 points.

| Condition | Handcrafted acc. (mism. / matched) | Handcrafted AUC (mism. / matched) | TF-IDF acc. (mism. / matched) | TF-IDF AUC (mism. / matched) |
|---|---|---|---|---|
| Manual transcript (fillers kept) | 0.759 | 0.835 | 0.788 | 0.861 |
| Fillers removed, WER 0% | 0.757 / 0.760 | 0.835 / 0.836 | 0.785 / 0.787 | 0.859 / 0.860 |
| WER 10% | 0.753 / 0.749 | 0.819 / 0.819 | 0.779 / 0.774 | 0.856 / 0.858 |
| WER 20% | 0.714 / 0.718 | 0.788 / 0.788 | 0.769 / 0.765 | 0.847 / 0.844 |
| WER 30% | 0.699 / 0.700 | 0.764 / 0.766 | 0.755 / 0.753 | 0.835 / 0.835 |
| WER 40% | 0.671 / 0.683 | 0.730 / 0.735 | 0.728 / 0.737 | 0.821 / 0.811 |
| WER 50% | 0.652 / 0.651 | 0.701 / 0.712 | 0.699 / 0.724 | 0.807 / 0.796 |

* **Removing fillers alone costs almost nothing** (AUC 0.835 → 0.835), so
  an ASR system that drops "uh/um" is not a problem for these models. A
  second run that keeps fillers in the noisy text
  (`results/asr_keep_fillers/asr_robustness_dementia.csv`) gives the same
  curve within ±0.01 AUC at every WER.
* **Handcrafted features degrade roughly linearly** with WER, losing about
  0.13 AUC at 50% WER. **TF-IDF is markedly more robust** (−0.05 AUC at
  50% WER). Random errors perturb global statistics such as TTR, POS rates
  and information units, while the discriminative n-grams survive on
  average.
* **Training on noisy text does not help** (matched ≈ mismatched): with
  random errors there is no systematic distortion to adapt to. Real ASR
  errors are systematic, so this conclusion should be re-tested with real
  ASR output.
* At typical modern ASR error rates on elderly speech (roughly 10–30% WER),
  the text-only system keeps AUC 0.76–0.86.
* The manual-transcript handcrafted AUC here (0.835) differs slightly from
  the 20-feature "w/o annotation" row in §3 (0.826) because POS tags come
  from NLTK here and from the CHAT %mor tier there; the difference is
  within noise.

### 8b. Real ASR: Whisper small.en

`asr_whisper.py` → `results/asr_whisper_<cohort>_small.en.csv`. The 549
recordings were transcribed with Whisper small.en (faster-whisper, CPU,
int8, greedy decoding, beam 1). Each participant utterance was cut from the
recording using the CHAT time-stamps and transcribed on its own. The
segmentation is therefore *oracle*: the manual transcript decides where the
participant speaks and removes the investigator. Features are then
re-extracted from the Whisper text: the 20 plain-text handcrafted features
and TF-IDF. The CV setup is the same as in §3 (10 × 5-fold
speaker-grouped). Transcribing 316 min of speech took 332 min on the laptop
CPU.

**Word error rate** (reference = participant words of the manual transcript):

| | All | Dementia | Control |
|---|---|---|---|
| WER | 37.7% | 40.7% | 34.3% |
| WER, fillers excluded | 35.9% | 39.0% | 32.5% |

Whisper outputs almost no fillers: 71, against 1,817 in the reference.
In the AD-only cohort WER is 38.3% overall and 42.6% for AD speakers. The
per-recording WER varies widely (median 34%, interquartile range 22–54%).
117 recordings have WER below 20%, and 27 are above 90%.

**Classification, dementia cohort** (549 transcripts; AUC mean ± SD over 10
repeats):

| Model | Manual | ASR, train on ASR | ASR, train on manual |
|---|---|---|---|
| Handcrafted, text-only (20) | 0.831 ± 0.004 | 0.746 ± 0.005 | 0.753 ± 0.004 |
| TF-IDF | 0.860 ± 0.004 | 0.798 ± 0.004 | 0.806 ± 0.004 |
| Late: handcrafted + TF-IDF | 0.869 ± 0.004 | 0.807 ± 0.005 | 0.803 ± 0.004 |
| Late: handcrafted + TF-IDF + timing | 0.875 ± 0.004 | **0.822 ± 0.005** | 0.818 ± 0.004 |
| Speech timing alone | 0.687 ± 0.007 | | |

Accuracy of the fused system: manual 80.3%, ASR 74.5% (train on ASR).

**AD-only cohort** (495 transcripts): TF-IDF 0.919 → 0.868; fusion with
timing 0.929 → **0.873** (79.6% accuracy).

* **Real ASR costs about 0.05–0.08 AUC.** The best fully automatic system
  (fusion with timing, trained on ASR text) reaches AUC 0.822 (dementia)
  and 0.873 (AD only), against 0.875 and 0.929 on manual transcripts.
* **The simulation predicted this well.** At the observed WER of about 38%,
  the simulated curves (§8, fig5) give about 0.74 (handcrafted) and 0.82
  (TF-IDF). Real ASR gives 0.746 and 0.798. Handcrafted features fall on
  the simulated curve. TF-IDF does about 0.02 worse, which fits systematic
  rather than random errors. A plausible cause, not tested here, is that
  Whisper tends to turn disfluent speech into fluent text, which removes
  some of the discriminative n-grams.
* **TF-IDF is still more robust than handcrafted features** and is the
  better text model under ASR.
* **Training on ASR text does not help** (matched ≈ mismatched, within
  ±0.01), as in the simulation.
* **ASR errors are larger for the dementia group** (+6 WER points). The
  WER itself is therefore partly a marker of impairment, but a matched
  model can only use it indirectly through the text.
* **Caveat: oracle segmentation and oracle timing.** The utterance
  boundaries and the timing features come from the manual transcript. A
  truly end-to-end system also needs voice-activity detection and speaker
  diarisation (participant vs investigator). That would add its own errors,
  so 0.822 is an upper bound for a fully automatic pipeline with this ASR
  model.

---

## 9. Text + speech: multimodal fusion

`multimodal_fusion.py` → `results/multimodal_<cohort>.csv`,
`results/speech_feature_stats_<cohort>.csv`

### 9.1 Speech-timing features

Every Pitt Cookie Theft transcript is time-aligned to its recording, so
participant timing can be measured without the audio files: 10 features
(`dementia/timing.py`) from the time-stamps of the participant's
utterances (93% of utterances carry one). Dementia vs control, first visit
per speaker, Mann–Whitney U, BH-FDR:

| Timing feature | Dementia median | Control median | r | q (FDR) |
|---|---|---|---|---|
| Speaking ratio (time talking / task time) | 0.50 | 0.60 | −0.28 | 0.001 |
| Mean pause between utterances (s) | 2.25 | 1.71 | +0.22 | 0.010 |
| Speech rate (words / s) | 3.08 | 3.37 | −0.19 | 0.020 |
| Response latency after investigator (s)⁵ | 1.65 | 1.04 | +0.22 | 0.020 |
| Task duration (s) | 56.8 | 50.9 | +0.14 | 0.11 |
| Speaking time, utterance duration, max pause, long-pause rate | — | — | \|r\| < 0.07 | > 0.5 |

⁵ 234 speakers have a timed investigator turn before a participant utterance.

People with dementia talk more slowly, leave longer silences between
utterances and take longer to respond, while total speaking time is
the same. They take longer to say less, which is consistent with the
lower information-unit count in §4.

### 9.2 Fusion results

Ten-times-repeated speaker-grouped 5-fold CV on the same folds as §3. Late
fusion = average of the per-modality logistic-regression probabilities
(equal weights, nothing tuned). Δ = paired difference over the 10 repeats.

| Model | Dementia vs control: Acc. | AUC | AD only: Acc. | AUC |
|---|---|---|---|---|
| Speech timing alone (10) | 0.642 ± 0.012 | 0.692 ± 0.010 | 0.675 ± 0.007 | 0.724 ± 0.009 |
| Text: handcrafted (29) | 0.780 ± 0.014 | 0.852 ± 0.009 | 0.822 ± 0.010 | 0.902 ± 0.006 |
| Text: TF-IDF | 0.788 ± 0.006 | 0.861 ± 0.005 | 0.838 ± 0.009 | 0.920 ± 0.005 |
| Early: handcrafted + timing | 0.784 ± 0.016 | 0.862 ± 0.010 | 0.826 ± 0.006 | 0.912 ± 0.005 |
| Late: handcrafted + timing | 0.782 ± 0.012 | 0.861 ± 0.009 | 0.825 ± 0.009 | 0.911 ± 0.006 |
| Late: TF-IDF + timing | 0.800 ± 0.007 | 0.867 ± 0.005 | 0.847 ± 0.008 | 0.926 ± 0.005 |
| Late: handcrafted + TF-IDF | 0.799 ± 0.009 | 0.878 ± 0.006 | 0.859 ± 0.007 | 0.929 ± 0.005 |
| **Late: handcrafted + TF-IDF + timing** | **0.804 ± 0.006** | **0.886 ± 0.006** | **0.863 ± 0.010** | **0.939 ± 0.005** |
| Late, ASR-feasible⁶: handcrafted w/o annot. + TF-IDF + timing | 0.797 ± 0.009 | 0.875 ± 0.005 | 0.856 ± 0.007 | 0.928 ± 0.004 |

⁶ Only information obtainable from a recording plus a speech recogniser
(no transcriber annotation codes).

Full metrics, including sensitivity / specificity: dementia cohort, best
model: sensitivity 0.768, specificity 0.850; AD-only: 0.827 / 0.900.

**Observations**

* **Best overall system:** late fusion of handcrafted text features,
  TF-IDF and speech timing, with accuracy 80.4% / AUC 0.886 (dementia) and
  86.3% / AUC 0.939 (AD only). That is +0.025 / +0.019 AUC over the best
  single modality (TF-IDF), and it is better in every repeat. With a
  test that accounts for overlapping CV training sets this gain is only
  borderline (§10).
* **Timing adds consistent information beyond text.** Adding timing to the
  text-only late fusion improves AUC by +0.008 ± 0.002 (dementia) and
  +0.010 ± 0.001 (AD only), positive in 10/10 repeats in both cohorts
  (but not significant after correction, §10: the repeats share data, so
  10/10 is not 10 independent confirmations).
  Adding it to TF-IDF alone gives +0.006 (10/10). The gain is small
  because timing alone is weak (AUC 0.69–0.72), but it is complementary.
* **Early fusion does not help** (handcrafted + timing concatenated ≈
  handcrafted alone). With ~440 training transcripts, a single linear model
  over a larger feature set does not exploit the extra block; averaging
  separately trained per-modality models works better.
* **A recording-plus-ASR system loses little:** without transcriber
  annotation the fused model still reaches AUC 0.875 / 0.928. Combined with
  §8, this suggested a fully automatic pipeline is viable. Real Whisper ASR
  (§8b) confirms it with a larger cost: AUC 0.822 / 0.873.

### 9.3 Acoustic and wav2vec2 features from the recordings

`multimodal_fusion.py --audio_dir pitt_audio --wav2vec2` →
`results/multimodal_<cohort>_audio.csv`,
`results/speech_feature_stats_<cohort>_audio.csv`

549 of the 552 Pitt Cookie Theft recordings were obtained (noise-removed
`.wav` from the DementiaBank media server; missing: Control 015-4, 171-1,
Dementia 257-0). The recordings contain the investigator, so every audio
feature is computed on the participant's utterances only, cut out with the
CHAT time-stamps. Two representations:

* **acoustic (52):** pauses inside utterances, voiced ratio, F0 mean / SD /
  range, intensity, spectral centroid / bandwidth / flatness / roll-off,
  ZCR, MFCC means / SDs and delta-MFCC SDs (`dementia/audio.py`);
* **wav2vec2 (768):** mean-pooled `facebook/wav2vec2-base` hidden states.

All models in this section are re-run on the 549 transcripts with audio,
on the same folds, so the text and timing rows differ slightly from §9.2.

**Univariate differences.** No acoustic feature survives FDR correction in
the dementia cohort (smallest q = 0.085) and one does in the AD-only cohort
(delta-MFCC-5 SD, q = 0.045). The effects that are there are small
(|r| ≈ 0.16–0.23): the dementia group has less spectral movement
(lower delta-MFCC SDs), a narrower pitch range (18.5 vs 19.8 semitones), a
lower spectral centroid and higher recorded intensity. The timing features
remain the strongest speech markers (speaking ratio r = −0.28 / −0.33).

| Model | Dementia vs control: Acc. | AUC | AD only: Acc. | AUC |
|---|---|---|---|---|
| Speech: timing (10) | 0.645 ± 0.007 | 0.687 ± 0.007 | 0.671 ± 0.004 | 0.716 ± 0.009 |
| Speech: acoustic (52) | 0.589 ± 0.021 | 0.619 ± 0.019 | 0.593 ± 0.011 | 0.620 ± 0.019 |
| Speech: wav2vec2 (768) | 0.631 ± 0.010 | 0.672 ± 0.013 | 0.656 ± 0.015 | 0.703 ± 0.018 |
| Text: TF-IDF | 0.787 ± 0.006 | 0.860 ± 0.004 | 0.839 ± 0.009 | 0.917 ± 0.002 |
| **Late: handcrafted + TF-IDF + timing** | **0.803 ± 0.003** | **0.883 ± 0.004** | **0.862 ± 0.004** | **0.936 ± 0.003** |
| Late: handcrafted + TF-IDF + timing + acoustic | 0.803 ± 0.007 | 0.883 ± 0.007 | 0.863 ± 0.007 | 0.933 ± 0.005 |
| Late: + acoustic + wav2vec2 | 0.795 ± 0.008 | 0.874 ± 0.007 | 0.853 ± 0.008 | 0.926 ± 0.005 |
| Early: handcrafted + timing + acoustic | 0.776 ± 0.016 | 0.858 ± 0.011 | 0.818 ± 0.012 | 0.901 ± 0.006 |
| Late, ASR-feasible⁶: w/o annot. + TF-IDF + timing | 0.796 ± 0.007 | 0.873 ± 0.004 | 0.855 ± 0.004 | 0.924 ± 0.003 |
| Late, ASR-feasible⁶: … + acoustic | 0.791 ± 0.006 | 0.873 ± 0.007 | 0.850 ± 0.007 | 0.922 ± 0.004 |

Paired AUC change from adding audio to the best text + timing system
(10 repeats):

| Added to late fusion | Dementia ΔAUC | AD only ΔAUC |
|---|---|---|
| + acoustic | −0.000 ± 0.003 (better in 5/10) | −0.003 ± 0.003 (0/10) |
| + acoustic + wav2vec2 | −0.009 ± 0.004 (0/10) | −0.010 ± 0.005 (0/10) |
| + acoustic, ASR-feasible system | +0.000 ± 0.004 (4/10) | −0.002 ± 0.003 (4/10) |

**Observations**

* **Acoustic and wav2vec2 features carry some signal** (AUC 0.62–0.70,
  above chance), but **less than the timing features** that come free with
  the time-stamped transcript, and much less than text.
* **They add nothing to the text + timing system.** Adding acoustic
  features leaves AUC unchanged; adding wav2vec2 lowers it in every
  repeat. With equal-weight late fusion, a weak modality dilutes the
  stronger ones, and with ~440 training transcripts per fold a 768-d
  embedding is hard to exploit even with strong regularisation.
* **Likely reasons:** the Pitt recordings are 1980s–90s cassette audio
  with varying microphones, rooms and noise, and the versions used here
  have been through DementiaBank's noise-reduction processing, which can
  itself distort spectral and voice-quality measures, so voice-quality and spectral
  features are dominated by recording conditions; and much of what is
  dementia-related in the acoustics (slowness, pausing) is already captured
  by the timing features.
* **Conclusion:** on this corpus the useful speech information is
  *temporal* (how much and how fast the person speaks), not
  *acoustic* (how the voice sounds). The best system remains late fusion
  of handcrafted text features, TF-IDF and timing.

---

## 10. Statistical significance of the key comparisons

`significance.py` → `results/significance_<cohort>.csv`

Repeated cross-validation makes small differences look reliable: the 10
repeats (and 50 folds) reuse the same transcripts, so "better in 10/10
repeats" is not 10 independent confirmations. Each comparison was
re-run on the same folds and tested two ways:

* **Corrected repeated k-fold t-test** (Nadeau & Bengio 2003; Bouckaert &
  Frank 2004) on the 50 per-fold differences, with the variance inflated
  for the overlap between training sets (df = 49). This is the
  conservative test, and it accounts for variability due to training.
* **Speaker-level cluster bootstrap** (2000 resamples of speakers) of the
  AUC difference, on out-of-fold scores averaged over the repeats. It
  respects repeated visits but treats the fitted models as fixed, so it is
  less conservative.

p-values are Holm-corrected over the 9 comparisons within each cohort.

| Comparison (A vs B) | Dementia ΔAUC | t-test p (Holm) | bootstrap 95% CI, p (Holm) | AD-only ΔAUC | t-test p (Holm) | bootstrap 95% CI, p (Holm) |
|---|---|---|---|---|---|---|
| TF-IDF vs handcrafted (29) | +0.009 | 0.62 (1.00) | [−0.019, +0.039], 0.53 (1.00) | +0.019 | 0.10 (0.38) | [−0.005, +0.043], 0.12 (0.37) |
| Handcrafted with vs without annotation codes | +0.026 | 0.07 (0.53) | [+0.003, +0.050], 0.02 (0.19) | +0.031 | 0.010 (0.09) | [+0.012, +0.053], 0.002 (**0.016**) |
| Best fusion (hand + TF-IDF + timing) vs TF-IDF | +0.025 | 0.04 (0.37) | [+0.006, +0.041], 0.004 (**0.036**) | +0.017 | 0.04 (0.19) | [+0.003, +0.032], 0.009 (0.06) |
| Adding timing to hand + TF-IDF | +0.008 | 0.23 (0.93) | [−0.003, +0.019], 0.16 (0.64) | +0.009 | 0.15 (0.44) | [−0.000, +0.020], 0.05 (0.20) |
| Full fusion vs ASR-feasible fusion | +0.011 | 0.11 (0.53) | [−0.001, +0.022], 0.06 (0.41) | +0.011 | 0.03 (0.17) | [+0.002, +0.020], 0.015 (0.09) |
| Timing alone vs acoustic alone⁷ | +0.070 | 0.07 (0.53) | [−0.003, +0.137], 0.06 (0.41) | +0.098 | 0.02 (0.17) | [+0.010, +0.168], 0.03 (0.13) |
| wav2vec2 alone vs acoustic alone⁷ | +0.051 | 0.07 (0.53) | [−0.002, +0.110], 0.06 (0.41) | +0.081 | 0.02 (0.13) | [+0.031, +0.145], 0.001 (**0.009**) |
| Adding acoustic to best fusion⁷ | −0.001 | 0.91 (1.00) | [−0.009, +0.011], 0.93 (1.00) | −0.004 | 0.57 (0.63) | [−0.011, +0.005], 0.54 (0.54) |
| Adding acoustic + wav2vec2 to best fusion⁷ | −0.009 | 0.31 (0.93) | [−0.025, +0.007], 0.30 (0.89) | −0.010 | 0.31 (0.63) | [−0.025, +0.005], 0.24 (0.48) |

⁷ On the 549 / 495 transcripts with a recording.

**What can and cannot be claimed**

* **No difference between the text representations.** TF-IDF and the 29
  interpretable features are statistically indistinguishable (p ≥ 0.10
  uncorrected). The interpretable model can be preferred at no measurable
  cost.
* **Fusion helps, but modestly.** The best late fusion beats TF-IDF by
  ~0.02 AUC; this is significant under the speaker bootstrap in the
  dementia cohort (Holm p = 0.036) and borderline in the AD-only cohort,
  but not under the corrected t-test. The most defensible wording is
  "a small, consistent improvement", not "a significant improvement".
* **The contribution of timing on top of text is not established.**
  Positive in every repeat (§9.2), but not significant in either test.
* **Transcriber annotation codes matter more than any modality added
  afterwards** (+0.03 AUC; significant in the AD-only cohort under the
  bootstrap). Correspondingly, the ASR-feasible fusion is ~0.01 AUC below
  the full one, not significant after correction.
* **Audio adds nothing**: the confidence intervals for adding acoustic or
  wav2vec2 features are centred on zero or below.
* Across 9 comparisons × 2 cohorts × 2 tests, **no difference survives
  Holm correction under the corrected t-test.** With ~290 speakers, this
  study can detect large effects (e.g. text vs speech, ΔAUC ≈ 0.2) but
  not differences of 0.01–0.03 AUC between strong systems.

---

## 11. Limitations

* **ASR.** The simulation (§8) uses random word errors. The real-ASR
  experiment (§8b) uses a single, mid-sized model (Whisper small.en,
  greedy decoding) with oracle utterance segmentation and oracle timing
  features. Larger ASR models, ASR fine-tuned on elderly speech, and
  automatic diarisation were not tested.
* **Recording quality.** The Pitt audio is old cassette material with
  varying conditions; the null result for acoustic / wav2vec2 features
  (§9.3) may not hold for modern, controlled recordings. Fine-tuning a
  speech model (rather than frozen embeddings) was not attempted.
* **Small benchmark test set.** The main Pitt results are not age/gender
  balanced (addressed in §5); the balanced ADReSS benchmark (§7.1) has
  only 48 test speakers, so its accuracies carry ±10-point intervals.
* **Heterogeneous dementia group** (includes MCI and vascular); §7 reports
  the AD-only cohort.
* **Repeated visits.** Speakers with more visits contribute more
  transcripts; grouping prevents leakage but does not reweight speakers.

## 12. Reproducing

Figures (`results/figures/`, PNG + PDF): fig1 model comparison (AUC, both
cohorts), fig2 ROC curves, fig3 permutation importance, fig4 group
ablation, fig5 ASR robustness, fig6 significance forest plot.

```bash
python dementia_detection_pipeline.py            # §3   (--cohort ad for §7)
python feature_ablation.py                       # §4
python age_confound.py                           # §5   (after the pipeline)
python cross_corpus_eval.py                      # §6
python embeddings_baseline.py                    # §3 embeddings rows
python asr_robustness.py                         # §8
python asr_whisper.py --audio_dir pitt_audio --model small.en --beam_size 1 [--cohort ad]   # §8b (~5.5 h CPU)
python multimodal_fusion.py [--cohort ad]        # §9.1-9.2
python multimodal_fusion.py --audio_dir pitt_audio --wav2vec2 [--cohort ad]   # §9.3
python significance.py [--cohort ad]             # §10  (after the audio run)
python adress_benchmark.py                       # §7.1 (needs datasets/ADReSS-IS2020 + 2020Labels.txt)
python make_figures.py                           # figures -> results/figures/
```

---

## References

All entries checked against the paper, the publisher / proceedings page or
an index record (December 2026). ⚠ marks a detail that could not be
confirmed; check it before submission.

* Baevski, A., Zhou, Y., Mohamed, A. & Auli, M. (2020). wav2vec 2.0: A
  framework for self-supervised learning of speech representations.
  *Advances in Neural Information Processing Systems 33 (NeurIPS 2020)*.
  arXiv:2006.11477. ⚠ Second author is "Yuhao Zhou" in the NeurIPS
  proceedings and "Henry Zhou" on arXiv; use the form your style guide
  prefers (NeurIPS is the version of record).
* Balagopalan, A., Eyre, B., Rudzicz, F. & Novikova, J. (2020). To BERT or
  not to BERT: Comparing speech and language-based approaches for
  Alzheimer's disease detection. *Proc. Interspeech 2020*. arXiv:2008.01551.
* Becker, J. T., Boller, F., Lopez, O. L., Saxton, J. & McGonigle, K. L.
  (1994). The natural history of Alzheimer's disease: Description of study
  cohort and accuracy of diagnosis. *Archives of Neurology*, 51, 585–594.
  (Source of the Pitt corpus.)
* Bouckaert, R. R. & Frank, E. (2004). Evaluating the replicability of
  significance tests for comparing learning algorithms. In *Advances in
  Knowledge Discovery and Data Mining (PAKDD 2004)*, LNCS 3056, 3–12.
  doi:10.1007/978-3-540-24775-3_3
* Brunet, E. (1978). *Le vocabulaire de Jean Giraudoux: structure et
  évolution*. Genève: Slatkine. (Brunet's W)
* Covington, M. A. & McFall, J. D. (2010). Cutting the Gordian knot: The
  moving-average type–token ratio (MATTR). *Journal of Quantitative
  Linguistics*, 17(2), 94–100. ⚠ DOI not confirmed (look up on Taylor &
  Francis / Crossref).
* Croisile, B. et al. (1996). Comparative study of oral and written
  picture description in patients with Alzheimer's disease. *Brain and
  Language*, 53(1), 1–19. doi:10.1006/brln.1996.0033 ⚠ Co-authors not
  confirmed (likely Ska, Brabant, Duchêne, Lepage, Aimard & Trillet; check
  on PubMed).
* Eyben, F., Scherer, K. R., Schuller, B. W., Sundberg, J., André, E.,
  Busso, C., Devillers, L. Y., Epps, J., Laukka, P., Narayanan, S. S. &
  Truong, K. P. (2016). The Geneva Minimalistic Acoustic Parameter Set
  (GeMAPS) for voice research and affective computing. *IEEE Transactions
  on Affective Computing*, 7(2), 190–202. doi:10.1109/TAFFC.2015.2457417
* Fraser, K. C., Meltzer, J. A. & Rudzicz, F. (2016). Linguistic features
  identify Alzheimer's disease in narrative speech. *Journal of
  Alzheimer's Disease*, 49(2), 407–422. doi:10.3233/JAD-150520
* Goodglass, H. & Kaplan, E. (1983). *The Assessment of Aphasia and
  Related Disorders* (2nd ed.; Boston Diagnostic Aphasia Examination).
  (Cookie Theft picture.) ⚠ Publisher (Lea & Febiger) not confirmed.
* Holm, S. (1979). A simple sequentially rejective multiple test
  procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
  JSTOR 4615733.
* Honoré, A. (1979). Some simple measures of richness of vocabulary.
  *Association for Literary and Linguistic Computing Bulletin*, 7(2),
  172–177. (Honoré's R)
* Luz, S., Haider, F., de la Fuente, S., Fromm, D. & MacWhinney, B.
  (2020). Alzheimer's dementia recognition through spontaneous speech:
  The ADReSS challenge. *Proc. Interspeech 2020*. arXiv:2004.06833.
* MacWhinney, B. (2000). *The CHILDES Project: Tools for Analyzing Talk*
  (3rd ed.). Mahwah, NJ: Lawrence Erlbaum Associates. (CHAT format)
* Nadeau, C. & Bengio, Y. (2003). Inference for the generalization error.
  *Machine Learning*, 52, 239–281.
* Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C. &
  Sutskever, I. (2023). Robust speech recognition via large-scale weak
  supervision. *Proc. 40th International Conference on Machine Learning
  (ICML 2023)*, PMLR 202, 28492–28518. (Whisper)
* Reimers, N. & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings
  using Siamese BERT-networks. *Proc. EMNLP-IJCNLP 2019*, 3982–3992.
  doi:10.18653/v1/D19-1410 (sentence-transformers / MiniLM embeddings)
* Yuan, J., Bian, Y., Cai, X., Huang, J., Ye, Z. & Church, K. (2020).
  Disfluencies and fine-tuning pre-trained language models for detection
  of Alzheimer's disease. *Proc. Interspeech 2020*, 2162–2166.
  doi:10.21437/Interspeech.2020-2516
* Yuan, J., Cai, X., Bian, Y., Ye, Z. & Church, K. (2021). Pauses for
  detection of Alzheimer's disease. *Frontiers in Computer Science*, 2,
  624488. doi:10.3389/fcomp.2020.624488 (extended version of the above).
