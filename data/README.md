# Dataset folder

Place the extracted **MKA Datasets V4** here, for example:

```text
data/
├── README.md          <- this file (tracked by git)
└── mka_v4/            <- your extracted dataset (ignored by git)
    ├── HP/ ...
    ├── Lenovo/ ...
    └── ...
```

Any nesting works as long as the platform folders (HP, Lenovo, MSI, Mac, Zoom, Messenger,
All Platforms) are somewhere below the folder you point to. You can also keep the dataset
anywhere on disk and set the `MKA_DATA_DIR` environment variable instead.

Everything in this folder except this file is excluded by `.gitignore`, so raw audio is never
uploaded to GitHub.

Dataset: Multi-Keyboard Acoustic (MKA) Datasets V4, DOI 10.17632/bpt2hvf8n3.4, license CC BY 4.0.
Source: https://data.mendeley.com/datasets/bpt2hvf8n3/4
