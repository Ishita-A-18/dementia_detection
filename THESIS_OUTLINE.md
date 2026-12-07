# Thesis outline: Dementia Detection from Speech and Text

Working outline for discussion with the supervisor. "Source" points to
the section of [THESIS_REPORT.md](THESIS_REPORT.md) or the figure in
`results/figures/` that the chapter is written from.

Status: **Done** = results and analysis exist; needs prose only.
**Running** = experiment in progress. **To write** = no draft material yet.

---

## Research questions

1. **RQ1 (detection).** How accurately can dementia be detected from
   Cookie Theft picture descriptions, using interpretable linguistic
   features compared with bag-of-words and sentence embeddings?
2. **RQ2 (markers).** Which linguistic markers drive the detection, and is
   the signal more than an age effect?
3. **RQ3 (speech).** Does the speech signal (timing, acoustics,
   self-supervised embeddings) add information beyond the transcript?
4. **RQ4 (automation).** How much is lost when the manual transcript is
   replaced by automatic speech recognition?
5. **RQ5 (robustness).** Do the results hold on the official ADReSS 2020
   benchmark, on another corpus, and under proper significance testing?

---

## Chapter plan

| # | Chapter | Content | Source | Status | Pages (est.) |
|---|---|---|---|---|---|
| 1 | Introduction | Motivation (dementia prevalence, need for cheap screening); why language; research questions; contributions; structure | — | To write | 4–5 |
| 2 | Background and related work | 2.1 Dementia and Alzheimer's disease: language changes. 2.2 Picture description, Cookie Theft, information units (Goodglass & Kaplan 1983; Croisile et al. 1996). 2.3 DementiaBank, Pitt corpus (Becker et al. 1994), CHAT. 2.4 Prior detection work: feature-based (Fraser et al. 2016), ADReSS challenge (Luz et al. 2020), transformers (Balagopalan et al. 2020; Yuan et al. 2020). 2.5 Speech features and ASR. 2.6 Evaluation pitfalls: leakage, task confounds, repeated speakers | References section of the report | To write (citations verified) | 10–12 |
| 3 | Data | Pitt Cookie Theft (552 transcripts, 292 speakers, diagnoses, demographics); AD-only cohort; Lu (external); ADReSS 2020 (official split); recordings (549 of 552); data-use constraints | Report §1, §6, §7, §7.1, §9.3 | Done | 4–5 |
| 4 | Methods | 4.1 Preprocessing: CHAT parser, participant speech only, fillers kept. 4.2 Features: 29 handcrafted in 5 groups; TF-IDF; MiniLM embeddings; 10 timing; 52 acoustic; wav2vec2. 4.3 Models: logistic regression, SVM, RF; early and late fusion. 4.4 Evaluation: 10 × 5-fold speaker-grouped CV, metrics. 4.5 Statistics: corrected t-test, speaker bootstrap, Holm. 4.6 ASR: simulation and Whisper | Report §2, §8, §9, §10; code in `dementia/` | Done | 10–12 |
| 5 | Results I: text-based detection (RQ1, RQ2) | Main comparison; feature analysis (univariate, ablation, permutation); age confound; AD-only cohort | Report §3, §4, §5, §7; fig1, fig3, fig4 | Done | 8–10 |
| 6 | Results II: speech and fusion (RQ3) | Timing markers; acoustic and wav2vec2 features; early vs late fusion; why audio adds nothing here | Report §9; fig1, fig2 | Done | 6–8 |
| 7 | Results III: towards automatic transcription (RQ4) | Simulated ASR errors; real Whisper ASR (WER by group, loss vs manual, fillers dropped); fully automatic system | Report §8, §8b; fig5 | Done | 5–6 |
| 8 | Results IV: robustness and benchmarking (RQ5) | ADReSS 2020 official test; Pitt → Lu transfer; significance of all key comparisons | Report §6, §7.1, §10; fig2, fig6 | Done | 6–8 |
| 9 | Discussion | Answer each RQ; interpretable vs black-box models; what "no significant difference" means at this sample size; clinical relevance (calibration, sensitivity vs specificity); lessons from the mid-semester result | Report §0, observation bullets throughout | To write | 6–8 |
| 10 | Limitations and future work | Simulated vs real ASR, recording quality, small benchmark test set, heterogeneous dementia group, oracle speaker segmentation; future: fine-tuned transformers, modern recordings, longitudinal data | Report §11 | Partly drafted | 2–3 |
| 11 | Conclusion | One paragraph per RQ, main contribution | — | To write | 1–2 |
| — | Appendices | A: full feature definitions. B: complete result tables (all metrics, both cohorts). C: reproducibility (commands, environment, data access) | Report §2, §12; `results/*.csv` | Done (tables exist) | 5+ |

Estimated total: 70–85 pages before appendices.

---

## Figures and tables

| Figure | File | Chapter |
|---|---|---|
| Model comparison (AUC, both cohorts) | `fig1_model_comparison` | 5, 6 |
| ROC curves | `fig2_roc` | 5, 8 |
| Permutation feature importance | `fig3_permutation_importance` | 5 |
| Feature-group ablation | `fig4_group_ablation` | 5 |
| ASR robustness (+ Whisper points) | `fig5_asr_robustness` | 7 |
| Significance forest plot | `fig6_significance` | 8 |

Still to make: a pipeline / method overview diagram (chapter 4) and
an example transcript excerpt with annotation codes (chapter 3). The
excerpt must be short and paraphrased or used with DementiaBank's
permission, since transcripts may not be redistributed.

---

## Main findings to carry through the thesis

1. Interpretable features ≈ TF-IDF ≈ sentence embeddings (AUC 0.85–0.86;
   no significant difference). The interpretable model can be preferred at
   no measurable cost.
2. Information units (content) are the strongest single marker; the
   signal survives age matching (AUC 0.83 with age carrying none).
3. Speech timing adds a small, consistent but non-significant gain;
   acoustic and wav2vec2 features add nothing on this corpus.
4. ADReSS 2020: 79.2% (primary fusion) and 81.3% (handcrafted) test
   accuracy vs a 75.0% baseline; equal to the best published feature-based
   result (81.3%); handcrafted features generalise best from CV to test.
5. The mid-semester 93.4% was a task-confound artefact; the corrected
   evaluation is itself a contribution (methodological lesson).
6. Real ASR (Whisper small.en, WER 37.7%; 40.7% dementia vs 34.3% control)
   costs 0.05–0.08 AUC. The best fully automatic system reaches AUC 0.822
   (dementia) and 0.873 (AD only), with oracle segmentation. The simulation
   predicted the loss well.

---

## Questions for the supervisor

1. **Chapter split.** Four results chapters as above, or one combined
   results chapter?
2. **The mid-semester correction.** As a section in Discussion, or a short
   dedicated chapter? (Recommendation: a clear subsection in Discussion,
   plus one paragraph in the Introduction.)
3. **Scope.** Is a fine-tuned transformer (BERT/RoBERTa) expected as a
   comparison, or is citing published ADReSS transformer results enough?
4. **Whisper on ADReSS.** Is a fully automatic ADReSS result needed (about
   1.5 h of extra computation)?
5. **Length, citation style and template** required by the department.
