# Contributing

Thanks for helping improve this defensive reproduction of the MKA CoAtNet keystroke-sound
classifier.

## Scope and ethics

This repository is a **defensive cybersecurity benchmark**. Contributions must not add
covert microphone recording, background keyloggers, VoIP wiretapping hooks, or automated
password/text-reconstruction pipelines. Pull requests containing such tooling will be closed.

## Development setup

```bash
git clone <your-fork-url>
cd mka-coatnet-reproduction
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Before opening a pull request

```bash
ruff check .
pytest            # once tests exist (they run offline on synthetic audio)
```

- Keep code typed, documented and PEP 8 / `ruff` clean (line length 100).
- Do not commit raw audio (`.wav`), `.matrix` files, caches, or model checkpoints; the
  `.gitignore` excludes them. Attach trained weights to GitHub Releases instead.
- Do not change paper-faithful settings (Table 3 architecture, Table 5 features) without
  explaining the deviation in the pull request and the README.
- Dataset credit: MKA Datasets V4 is CC BY 4.0; keep the attribution intact.

## Reporting issues

Please include your OS, Python version, PyTorch version, the command you ran, and the full
traceback.
