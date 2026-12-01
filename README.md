# Group04_SpeechEnhancement

Code for "A Causal Band-Gain GRU Network for Real-Time Speech Enhancement on Low-Power Devices"
(Group 4, Section E40, De La Salle University). Running the steps below reproduces every number,
table, and figure in the paper.

## 1. Requirements

| Item | Version used |
|---|---|
| MATLAB | R2026b |
| Toolboxes | Deep Learning, Audio, Signal Processing, DSP System |
| Python (for PESQ) | 3.11 in a conda env with `pesq` and `numpy` from conda-forge |
| Python (for Figs. 1-2) | any Python 3 with `matplotlib` |
| Hardware | Intel Core i7-10700F, CPU only (no GPU needed) |

PESQ environment (run once in Anaconda Prompt):

```
conda create -n pesq_env -c conda-forge python=3.11 pesq numpy
```

Then in MATLAB (once per session, before evaluate):

```matlab
pyenv('Version', 'C:\Users\<you>\miniconda3\envs\pesq_env\python.exe', 'ExecutionMode', 'OutOfProcess');
```

## 2. Data (not included; download yourself)

| Corpus | What to download | Put it here | License |
|---|---|---|---|
| VoiceBank (Valentini-Botinhao et al., 2016), doi:10.21437/SSW.2016-24 | `clean_trainset_28spk_wav.zip`, `clean_testset_wav.zip` from the University of Edinburgh DataShare | `data/voicebank/` (keep as .zip) | CC BY 4.0 |
| DEMAND (Thiemann et al., 2013), doi:10.1121/1.4806631 | 16 kHz zips: DKITCHEN, DLIVING, OOFFICE, PCAFETER, SPSQUARE, TBUS, NPARK, STRAFFIC, PSTATION, TMETRO (from Zenodo) | `data/demand/` (keep as `ENV_16k.zip`) | CC BY-SA 3.0 |

## 3. Reproduce everything

```matlab
cd C:\Group04_SE
setup_paths();
prep_data('all');        % resample speech to 16 kHz, extract noise ch01, build 1,000 test mixtures
train_models('both');    % trains GRU model (~49 min) and FC-only ablation (~13 min) on CPU, seed 2026
evaluate();              % scores Noisy, B1, B2, Proposed, Ablation; writes results/*.csv and audio samples
make_fig3();             % Fig. 3 spectrograms
```

Then, from a terminal in this folder:

```
python figures_py/make_fig1.py     # Fig. 1 block diagram
python figures_py/make_fig2.py     # Fig. 2 metrics vs. SNR (reads results/summary.csv)
```

All settings (STFT, bands, SNRs, baseline parameters, seed) are in `se_default_params.m`.

To check the reported numbers without retraining (needs the data from section 2 and the PESQ environment):

```matlab
verify_results       % recomputes summary.csv, checks the mixture SNRs, re-scores 5 random files, counts parameters
verify_results(20)   % re-scores 20 random files instead
```

## 4. Outputs and where each appears in the paper

| File | Paper |
|---|---|
| `results/summary.csv` | Table III, Table V, Fig. 2 |
| `results/complexity.csv` | Table IV, Table V (params, MACs/s, latency, RTF) |
| `results/metrics_all.csv` | per-file scores (1,000 mixtures x 5 methods); 95 % CIs and win rates in Sec. VI-A |
| `results/models/gru.mat`, `ff.mat` | trained networks (53,728 and 12,512 parameters) |
| `results/audio_samples/` | listening samples: p232_002 (NPARK) and p232_003 (STRAFFIC), every SNR and method |
| `results/figures/` | Figs. 1-3 (PNG at 600 dpi, PDF) |

## 5. Expected results (average over -5 to 15 dB)

| Method | PESQ | STOI (%) | SI-SDR (dB) |
|---|---|---|---|
| Noisy | 1.37 | 84.6 | 5.00 |
| B1 spectral subtraction | 1.68 | 84.6 | 10.71 |
| B2 Wiener (DD) | 1.84 | 83.0 | 11.71 |
| Ablation (FC only) | 1.68 | 85.5 | 11.93 |
| Proposed (GRU) | 1.75 | 87.2 | 12.44 |

Training on another CPU or MATLAB version can shift these slightly (non-deterministic floating point).
RTF depends on the machine.

## 6. Code layout

```
prep_data.m              data preparation (stages: noise, test, train, all)
train_models.m           training (gru, ff, both); caches features in data/train_features.mat
evaluate.m               baselines + models, PESQ/STOI/SI-SDR scoring, complexity, audio samples
make_fig3.m              spectrogram figure
verify_results.m         independent checks of the reported results
se_default_params.m      all parameters
src/model/               ERB band bank, band features
src/enhancement/         se_proposed, se_spectral_subtraction (B1), se_wiener (B2)
src/utils/               STFT/iSTFT, mixing, noise PSD
src/metrics/             SNR and segmental SNR helpers
main.m, se_mmse_stsa.m   early classical-only demo (not used in the paper)
figures_py/              Figs. 1-2
tests/                   basic unit tests: runtests('tests')
```

## 7. License notes for shared audio

The noisy and enhanced samples in `results/audio_samples/` contain DEMAND noise, so they are shared
under CC BY-SA 3.0 (ShareAlike). The clean speech is from VoiceBank (CC BY 4.0). Cite both corpora
when reusing them.

## 8. AI use

Code in this repository was written with help from Claude (Anthropic) and run on the authors'
computer. See the paper's AI Use Disclosure appendix.
