# VoiceGuard: speech deepfake detection under phone-line conditions

[![tests](https://github.com/MHKhan50/voiceguard-crosslingual-audio-deepfake-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/MHKhan50/voiceguard-crosslingual-audio-deepfake-detection/actions/workflows/tests.yml)

**Working title:** Beyond Clean Audio: Calibrated Cross-Lingual Detection of AI-Generated Speech under Telephony Degradation and Unseen Voice Generators.

**Status:** v0.5.0: baseline experiments on ASVspoof 2019 LA under simulated phone-line conditions (v0.4), an out-of-domain test on In-the-Wild, a browser demo and a paper draft in [`paper/`](paper/). This is a research prototype, not a validated forensic detector.

## In-the-Wild recalibration (v0.6.0)
Refitting only the two-parameter LLR calibration on In-the-Wild clips from other speakers (20 speaker-disjoint splits per size, three seeds; full numbers in [`results/in_the_wild/itw_tables.md`](results/in_the_wild/itw_tables.md)):

| WavLM model | Cllr, ASVspoof calibration | 100 clips | 500 clips | 2,000 clips | minCllr (2,000-clip splits) |
|---|---|---|---|---|---|
| L6 + MLP | 1.38 | unstable | 0.72 | 0.68 | 0.59 |
| L6 + LogReg | 1.33 | unstable | 0.81 | 0.72 | 0.58 |
| L3 + MLP | 0.96 | unstable | 0.80 | 0.76 | 0.64 |
| L12 + LogReg | 3.09 | unstable | 4.47 | 1.74 | 0.72 |

![In-the-Wild calibration](paper/figures/itw_calibration.png)

## Problem
AI-generated and cloned speech can support impersonation and social-engineering attacks. Detectors can fail when the generator, language, recording channel, codec, or noise differs from training data.

## Application
A browser demo (below) takes a short audio clip and returns a three-way verdict (likely real / uncertain / likely
AI-generated) with a calibrated score and its limitations. It does not claim forensic certainty and must not replace
bank or law-enforcement checks.

## Demo
**Try it: [huggingface.co/spaces/MHkhan50/voiceguard-fake-voice-check](https://huggingface.co/spaces/MHkhan50/voiceguard-fake-voice-check)**

A research demo of the layer 6 + MLP model runs in the browser as a static Hugging Face Space (upload or record a
clip; the audio never leaves the device). Its source is in [`demo/`](demo/); it is built and checked against the
experiment pipeline by [`notebooks/voiceguard_publish_space.ipynb`](notebooks/voiceguard_publish_space.ipynb), and
the ONNX model is stored in the Space, not in git.

The same ONNX model is on [Hugging Face](https://huggingface.co/MHkhan50/voiceguard-wavlm-l6-mlp) and [Kaggle Models](https://www.kaggle.com/models/muzammalhussain11/voiceguard-wavlm-l6-mlp); [`notebooks/voiceguard_model_quickstart.ipynb`](notebooks/voiceguard_model_quickstart.ipynb) scores 40 ASVspoof 2019 LA evaluation clips with it on a CPU.

Informal checks by the author with the first demo model (v0.3 features; a handful of clips, not a benchmark): his
own voice recorded on a laptop microphone scored 0.3% "AI voice", but a real English WhatsApp voice note uploaded as
a file scored 97.4%, and 99.9% when the same note was played through a speaker and recorded again. A detector
trained only on ASVspoof 2019 LA studio recordings can therefore flag real voices that passed through a messaging app
or a loudspeaker.

After the padding fix (v0.4 demo model), the same WhatsApp file scored 93.6% ("Uncertain"), a new replayed recording of
the note 95.5% ("Likely AI-generated") and a new laptop recording 0.0%: better, but the false alarm on replayed audio
remains.

## Main findings (paper)
- **The layer matters more than the classifier.** Across four WavLM Base+ layers, two classifiers, three seeds and
  four channel conditions, layer 6 with a small MLP keeps a mean EER of 1.7%, 2.2% and 2.1% on clean, phone and
  Opus audio and 8.1% with noise, where layers 3 and 12 reach 23.6% and 27.0%.
- **Out of domain it holds its rank, not its error.** On In-the-Wild (31,779 clips) the same model reaches 18.0% EER.
- **Calibration fitted on clean data does not transfer**, and the dominant error on real-world audio is real speech
  called fake (30.7% of real clips against 7.0% of fakes missed). Refitting two calibration parameters on 2,000
  clips from other speakers repairs most of it; 100 clips are not enough.
- **Zero-padding inside a batch changes WavLM Base+ features**: for clips under 2 s the log-likelihood ratio moved by
  2.98 on average and 11% of verdicts changed. Clips are now grouped by exact length.

What is and is not new is set out in [`docs/related_work.md`](docs/related_work.md).

## Research questions
1. How much does performance degrade on unseen voice generators?
2. How do telephone filtering, codecs, background noise, and reverberation affect errors?
3. How stable are results across languages and speaker populations represented in the data?
4. Can calibration and abstention reduce high-confidence errors under distribution shift?
5. What accuracy/latency/memory trade-off is achievable with a compact model?

## Method
Each clip is cut to 4 s, passed through the channel condition (clean, simulated narrow-band phone line, the same
line with 15 dB noise, Opus at 16 kbps) and normalised. Hidden states 3, 6, 9 and 12 of frozen WavLM Base+ are
mean-pooled; an MFCC baseline is included. Each feature set feeds logistic regression and a one-hidden-layer MLP
(seeds 42-44). Calibration is fitted on the development split only. Paper: [`paper/`](paper/).

## Baseline experiments (v0.4)
A pilot on one well-documented dataset before the cross-lingual stage.

| Part | Choice |
|---|---|
| Data | ASVspoof 2019 LA (Kaggle input `awsaf49/asvpoof-2019-dataset`; audio is not copied into this repo). Its train, dev and eval sets have different speakers. |
| Unseen generators | Training contains attacks A01-A06. Eval contains A07-A19; A16 and A19 reuse the A04 and A06 algorithms, so they are reported as known and left out of the unseen-attack EER. |
| Sample | All 25,380 training clips; dev 1,000 bona fide + up to 170 per attack (calibration only); eval up to 600 clips per attack + 2,000 bona fide, fixed seed 42. Clip IDs are saved in `manifest.json`. |
| Channel conditions | Clean; simulated phone line (8 kHz, 300-3400 Hz band, G.711-style mu-law); phone line with white noise at 15 dB SNR; low-bitrate Opus (16 kbps, VoIP mode, encoded and decoded with ffmpeg/libopus) (`src/voiceguard/channel.py`). Training uses clean audio only. |
| Features | Frozen WavLM Base+ hidden states (layers 3, 6, 9, 12, mean-pooled over the first 4 s); MFCC mean and standard deviation as an acoustic baseline. From v0.4 each batch holds clips of equal length, so no clip is zero-padded (see below). |
| Classifiers | Logistic regression (balanced classes) and a one-hidden-layer MLP. v0.2: Platt calibration fitted on dev only. v0.3: an affine map to log-likelihood ratios fitted on dev with equal class weights, then a probability at the stated spoof share of the eval sample (Platt kept for comparison). |
| Metrics | EER with bootstrap 95% CI, Cllr and minCllr (v0.3; independent of the class mix), EER per attack and on unseen attacks, ROC-AUC, ECE (before and after calibration), Brier score, error at 100/90/80/70/50% coverage (abstention). A majority-class baseline is included. |

### Run on Kaggle
1. New notebook, *File > Import notebook*, paste the GitHub link to `notebooks/voiceguard_kaggle_baseline.ipynb`.
2. Settings: GPU T4 x2 or P100, Internet on; *Add Input*: `awsaf49/asvpoof-2019-dataset`.
3. Run all. The pilot cell checks the whole pipeline on a small sample first; the full run prints progress and an ETA.
4. Download `voiceguard_results.zip` from the Output panel.

### Run the tests locally (no GPU, no audio)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```
The tests cover protocol parsing, the phone-line simulation, the metrics, the classifiers and a full mock run of the Kaggle runner with a fake feature extractor.

### Results (v0.4: Kaggle run, 9 Nov 2026, GPU T4 x2, 37.5 min)
Sample: 25,380 training clips, 2,020 dev clips, 9,800 eval clips (2,000 bona fide, 600 per attack), each eval clip in
four conditions. Full tables: [`results/tables.md`](results/tables.md); all numbers: [`results/results.json`](results/results.json);
clip IDs: [`results/manifest.json`](results/manifest.json).

EER % [bootstrap 95% CI], seed 42, lower is better:

| Features + classifier | Clean | Phone line | Phone + noise 15 dB | Opus 16 kbps |
|---|---|---|---|---|
| MFCC + logistic regression | 19.7 [19.0, 20.6] | 50.3 [48.9, 51.7] | 37.3 [36.4, 38.4] | 15.3 [14.5, 16.0] |
| MFCC + MLP | 15.0 [14.3, 16.0] | 40.3 [39.5, 41.2] | 50.0 [49.9, 50.0] | 12.6 [11.8, 13.2] |
| WavLM layer 3 + MLP | 1.8 [1.4, 2.3] | 9.2 [8.5, 10.2] | 24.6 [23.6, 25.7] | 2.3 [1.9, 2.8] |
| WavLM layer 6 + logistic regression | 2.6 [2.2, 3.1] | 3.2 [2.7, 3.6] | 10.5 [9.8, 11.2] | 3.3 [2.8, 3.7] |
| **WavLM layer 6 + MLP** | **2.1 [1.8, 2.4]** | **2.2 [1.8, 2.5]** | **9.5 [8.8, 10.2]** | **2.4 [2.1, 3.0]** |
| WavLM layer 9 + MLP | 3.4 [3.0, 3.9] | 5.7 [5.1, 6.3] | 9.5 [8.9, 10.3] | 3.6 [3.2, 4.0] |
| WavLM layer 12 + logistic regression | 5.2 [4.7, 5.8] | 13.2 [12.3, 14.1] | 39.3 [38.4, 40.3] | 4.6 [4.3, 5.2] |

Three classifier seeds (42, 43, 44; same clips and features). EER % mean (sd):

| Features + classifier | Clean | Phone line | Phone + noise 15 dB | Opus 16 kbps |
|---|---|---|---|---|
| MFCC + MLP | 16.3 (1.1) | 40.6 (3.5) | 50.8 (0.8) | 13.4 (0.7) |
| WavLM layer 3 + MLP | 2.1 (0.4) | 6.9 (2.2) | 23.6 (1.3) | 2.5 (0.4) |
| **WavLM layer 6 + MLP** | **1.7 (0.3)** | **2.2 (0.1)** | **8.1 (1.4)** | **2.1 (0.3)** |
| WavLM layer 9 + MLP | 3.5 (0.1) | 5.8 (0.3) | 8.9 (0.8) | 3.7 (0.1) |
| WavLM layer 12 + MLP | 5.6 (0.1) | 6.0 (0.4) | 27.0 (5.0) | 5.6 (0.1) |

Logistic regression is fitted deterministically, so its results are identical across seeds (sd 0). Three seeds give
only a rough spread; per-seed values are in `results/results.json` (`seed_summary`).

What the run shows:
- **The layer matters more than the classifier under shift.** On clean audio layers 3 and 6 are close (2.1% and 1.7%
  mean with the MLP), but on the phone line layer 3 rises to 6.9% while layer 6 stays at 2.2%. With noise, layers 3
  and 12 reach 24-27% while layers 6 and 9 stay at 8-9%. Layer 6 + MLP is the most stable model in every condition.
- **The phone line alone breaks the MFCC baseline** (EER 40-50%, close to chance), while the best WavLM features
  barely move. Adding noise is the hardest condition for every model.
- **Low-bitrate Opus costs little on this data.** For layer 6 + MLP the mean EER is 2.1% with Opus against 1.7% clean,
  and its Cllr stays low (0.11). Only the MFCC models are badly calibrated after Opus (Cllr 1.0-1.7). The real
  WhatsApp voice note that the browser demo misjudged (see the demo section) is therefore not explained by a 16 kbps
  Opus round trip alone; the recording device and app processing also differ from ASVspoof 2019 LA.
- **Single MLP runs are unreliable with noise.** Across seeds, layer 12 + MLP ranged from 23.1% to 32.6% and layer 3
  + MLP from 22.1% to 24.6%; layer 6 + MLP stayed between 6.8% and 9.5%.
- **Per attack (layer 6 + MLP):** with noise, A18 rises from 3.2% to 26.3%, A17 from 1.1% to 20.9% and A19 from 4.6%
  to 18.0%; the other attacks stay below 9%. A19 reuses a training algorithm (A06) and is still among the hardest.
- **Abstention helps only when the model is uncertain in the right places.** For layer 6 + MLP with noise, the error
  falls from 9.0% on all clips to 4.1% on the 80% it is most confident about and 1.9% at 50%. For layer 3 + logistic
  regression with noise, the error stays between 45% and 51% at every coverage: the model is confidently wrong.
- **Calibration does not transfer to the noisy phone line.** Cllr is the cost of the scores as evidence (in bits; 0
  is perfect, 1 equals always answering "I don't know") and minCllr is the same after the best possible recalibration.
  In 12 of 40 model and condition pairs (seed 42; 11 of 40 for the mean over seeds, as in the paper) Cllr was above 1, including five of the eight WavLM models with noise (all
  except layer 6 with either classifier and layer 3 + MLP at 0.97), while
  minCllr stayed much lower: for layer 12 + MLP with noise, Cllr 3.49 against minCllr 0.64. The scores still rank clips
  reasonably, but a calibration fitted on clean dev audio is far too confident on the noisy line. The log-likelihood
  ratio calibrator (equal class weights on dev) gave lower ECE than Platt scaling in 25 of 40 pairs.

| Layer 6 + MLP | Clean | Phone line | Phone + noise 15 dB | Opus 16 kbps |
|---|---|---|---|---|
| Cllr | 0.244 | 0.123 | 0.625 | 0.126 |
| minCllr | 0.076 | 0.088 | 0.337 | 0.091 |
| ECE (LLR calibration at the eval spoof share) | 0.031 | 0.010 | 0.060 | 0.013 |

Full calibration table for all models: [`results/tables.md`](results/tables.md#calibration).

**Zero padding changed the features (fixed in v0.4).** Up to v0.3, clips were zero-padded to the longest clip in each
batch of 48. WavLM Base+ normalises its first convolution over time (group norm), so the padding changed the features
of shorter clips. Checking the browser demo (one unpadded clip at a time) against the v0.3 features on 920 eval clips,
the mean difference in log-likelihood ratio was 0.01 for clips cut at 4 s (never padded) but 0.41 for 3-4 s clips,
1.07 for 2-3 s clips and 2.98 for clips under 2 s, and the verdict agreed on 100%, 99.1%, 96.8% and 89.0% of them.
From v0.4 each batch holds clips of equal length. The headline numbers moved by up to a few points (layer 6 + MLP,
clean: 1.8% before, 2.1% after); the conclusions above hold in both versions.

![EER by condition](results/fig_eer_by_condition.png)
![EER per attack](results/fig_eer_per_attack.png)

### Out-of-domain test: In-the-Wild (Kaggle run, 11 Nov 2026, 12.9 min)
The same classifiers, trained and calibrated on ASVspoof 2019 LA only, scored on all 31,779 clips of the
In-the-Wild dataset (Müller et al., Interspeech 2022; 19,963 bona fide, 11,816 spoof, 54 speakers; first 4 s of each
clip, 61% of clips are shorter). Nothing is tuned on it. Code: `src/voiceguard/eval_itw.py`; notebook:
`notebooks/voiceguard_in_the_wild.ipynb`; full tables: [`results/in_the_wild/itw_tables.md`](results/in_the_wild/itw_tables.md).

| Model (mean of 3 seeds) | ASVspoof clean EER % | In-the-Wild EER % | AUC | Cllr | minCllr (2,000-clip splits) |
|---|---:|---:|---:|---:|---:|
| WavLM layer 3 + MLP | 2.1 | 20.7 (sd 3.5) | 0.860 | 0.96 | 0.65 |
| WavLM layer 6 + MLP | 1.7 | 18.0 (sd 1.5) | 0.888 | 1.38 | 0.59 |
| WavLM layer 6 + logistic regression | 2.6 | 18.1 | 0.895 | 1.33 | 0.59 |
| WavLM layer 9 + MLP | 3.5 | 25.4 (sd 0.4) | 0.807 | 2.22 | 0.77 |
| WavLM layer 12 + MLP | 5.6 | 29.1 (sd 1.0) | 0.742 | 3.30 | 0.83 |
| MFCC + MLP | 16.3 | 56.0 (sd 0.7) | 0.441 | 2.31 | 1.00 |

- Layer 6 stays the best layer, as under the simulated channels; layer 12 and MFCC features do not transfer
  (MFCC ranks real speech above fakes, AUC below 0.5).
- Calibration does not transfer: Cllr is above 1 for 7 of the 8 WavLM models, while minCllr shows the scores still
  separate the classes.
- The main error is real speech called fake. With the threshold fixed at the ASVspoof dev EER point, layer 6 + MLP
  (seed 42) calls 30.7% of real clips fake and 7.0% of fake clips real; layer 12 calls over 90% of real clips fake.
- Demo rule (seed 42, the published model): of real clips 15.7% are shown as "Likely AI-generated", 34.6% as
  uncertain and 49.7% as "Likely real"; of fake clips 83.2% are caught and 2.9% are shown as real. This matches the
  informal WhatsApp false alarm reported above.

### Limitations of this baseline
- The paper is English-only: training, development and both test sets (ASVspoof 2019 LA, In-the-Wild) are English speech; the cross-lingual stage named in the working title has not been run yet.
- One English corpus. The licence and content audit for the cross-lingual stage is in [`docs/data_audit.md`](docs/data_audit.md): MLAAD is non-commercial (CC BY-NC 4.0) and has matching real speech (M-AILABS) in only 8 of its 51 languages.
- The phone line and the Opus condition are simulated, not recorded over a real network or app.
- Three classifier seeds, but one clip sample and one feature extraction; the sd does not cover sampling variation.
- Calibration is fitted on clean dev audio only; it does not transfer to the noisy phone line (see Cllr above).
- Accuracy-type errors depend on the 80% spoof share of the eval sample; EER is the main measure.

## Hardware
Local machine: MacBook with Apple M4 and 16 GB unified memory. Feature extraction runs on a Kaggle GPU; local work is limited to tests and analysis.

## Citation

```bibtex
@misc{hussain2026voiceguard,
  author    = {Hussain, Muzammal},
  title     = {{When the Channel Changes: Layer Choice, Calibration Transfer and a Padding Pitfall in Frozen-WavLM Speech Deepfake Detection}},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24141726},
  url       = {https://doi.org/10.5281/zenodo.24141726}
}
```

Software (code, notebooks, results): [doi:10.5281/zenodo.24139946](https://doi.org/10.5281/zenodo.24139946).

Paper (preprint, Zenodo): M. Hussain, *When the Channel Changes: Layer Choice, Calibration Transfer and a Padding Pitfall in Frozen-WavLM Speech Deepfake Detection*, 2026. [doi:10.5281/zenodo.24141726](https://doi.org/10.5281/zenodo.24141726). Source in [`paper/`](paper/).

Software archive (v0.5.0) on Zenodo: [doi:10.5281/zenodo.24139946](https://doi.org/10.5281/zenodo.24139946). Citation metadata: [`CITATION.cff`](CITATION.cff).

## Licence
Code: MIT (see [`LICENSE`](LICENSE)). The ASVspoof 2019 and In-the-Wild audio are not included and remain under their own licences.

## Authors

**Muzammal Hussain**

Software engineer, data scientist and AI researcher based in Glasgow, United Kingdom (ORCID: [0009-0001-2570-5686](https://orcid.org/0009-0001-2570-5686)).
