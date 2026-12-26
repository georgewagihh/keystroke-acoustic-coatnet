# MKA CoAtNet Reproduction

Defensive cybersecurity reproduction of **"Improved CoAtNet for robust acoustic side-channel
attack classification on keyboards"** (K. M. Hama Rawf, *Int. J. Inf. Secur.* 25:29, 2026,
DOI [10.1007/s10207-025-01194-x](https://doi.org/10.1007/s10207-025-01194-x)) on the
Multi-Keyboard Acoustic (MKA) Datasets V4
(DOI [10.17632/bpt2hvf8n3.4](https://doi.org/10.17632/bpt2hvf8n3.4), CC BY 4.0).

> **Defensive research only.** This repository is an acoustic-vulnerability benchmark that works
> on isolated, anonymized keystroke clips. It contains no microphone recording, keylogging,
> VoIP wiretapping, or text/password-reconstruction tooling, and contributions adding any are
> not accepted. Defensive measures discussed in the paper (Section 4.3.1) include noise masking,
> uniform-sound keyboards, virtual typing, microphone-access restriction and multi-factor
> authentication.

## Project status

| Phase | Content | Status |
|---|---|---|
| 1 | Scaffold, configs, utilities, dataset layout validator | Done |
| 2 | MKA V4 parser, Table 5 Mel-spectrogram pipeline, on-disk cache | Done |
| 3 | Table 3 / Fig. 2 CoAtNet (277,735 parameters at 71 classes) | Done |
| 4 | Training, evaluation metrics, plots, Table 7 comparison | Done |
| 5 | Kaggle / Colab training notebook | Done |
| 6 | Streamlit demo, tests, full CI | Planned |
| 7 | Final README, release walkthrough | Planned |

No trained results are reported yet. Paper numbers are stored in `configs/paper_benchmarks.json`
and will be compared with reproduction results once training is implemented.

## Quickstart (current functionality)

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# Put the extracted MKA V4 dataset in data/mka_v4/ (see data/README.md), or:
export MKA_DATA_DIR="/path/to/MKA_V4"               # Windows: set MKA_DATA_DIR=C:\path\to\MKA_V4

python scripts/download_mka_v4.py --save-report mka_report.txt
python scripts/audit_dataset.py --data-dir data/mka_v4 --check-audio --preview 3 --cache-dir cache
```

`audit_dataset.py` compares the V4 class/sample counts with the paper's V3 Table 2, checks audio
headers, shows the stratified 80:20 split and previews Table 5 Mel features.

`verify_model.py` builds the Table 3 CoAtNet and checks layer shapes, exact parameter counts
(277,735 for 71 classes), padding masks and gradients.

Train and evaluate (outputs go to `runs/<platform>/`):

```bash
python scripts/train.py --data-dir data/mka_v4 --platform HP --cache-dir cache --smoke-test
python scripts/train.py --data-dir data/mka_v4 --platform HP --cache-dir cache
python scripts/train.py --platform HP --resume auto            # continue an interrupted run
python scripts/evaluate.py --checkpoint runs/hp/best.pt --data-dir data/mka_v4
```

Each run reports the **held-out 20%** score (honest generalization estimate) and the
**full-platform** score (includes training clips; comparable to how paper Table 7 appears to be
computed) next to the paper's values.

The validator counts `.wav`, `.matrix` and `.txt` files, detects the six platforms plus
`All Platforms`, and checks audio headers. It does not download anything.

## Data

The dataset is **not** included in this repository (large, CC BY 4.0). Download it from
<https://data.mendeley.com/datasets/bpt2hvf8n3/4> and attribute Rawf & Abdulrahman.

## Paper reference values (Table 7, MKA V3)

| Platform | Accuracy | Precision | Recall | F1 | Specificity |
|---|---|---|---|---|---|
| HP | 99.76 | 99.79 | 99.76 | 99.76 | 99.99 |
| Lenovo | 99.50 | 99.57 | 99.50 | 99.50 | 99.99 |
| Mac | 99.72 | 99.76 | 99.72 | 99.72 | 99.99 |
| MSI | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Messenger | 99.76 | 99.79 | 99.76 | 99.76 | 99.99 |
| Zoom | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |

## Known paper discrepancies (handled in this reproduction)

1. Table 4 passes `val_dataset` to the training loader; we use `train_dataset` (shuffled) and
   `val_dataset` (not shuffled).
2. Table 3 lists Softmax with cross-entropy; the model returns raw logits and softmax is applied
   only for inference and ROC/AUC.
3. Section 4 prose describes a deeper CoAtNet, but Table 3, Fig. 2 and the 277,735-parameter
   count describe the lightweight model, which we follow.
4. The paper's `.h5` mention is ignored; this is a pure PyTorch project.
5. Reported accuracies imply an evaluation set far larger than a 20% hold-out; we will report
   held-out numbers honestly rather than forcing a match.

## License and citation

Code: MIT (see `LICENSE`). Dataset: CC BY 4.0. See `CITATION.cff`.
