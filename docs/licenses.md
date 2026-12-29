# Licenses

This is an engineering summary, not legal advice.

FarRook.ai is licensed under **AGPL-3.0-or-later**.

| Component | License | How it is used |
| --- | --- | --- |
| [Maia-3](https://github.com/CSSLab/maia3) code | AGPL-3.0 | Imported into the FarRook process |
| Maia-3 weights | No separate license; the model card refers to the repository | Downloaded by the user, never redistributed here |
| [python-chess](https://github.com/niklasf/python-chess) | GPL-3.0-or-later | Imported into the FarRook process |
| [Stockfish](https://github.com/official-stockfish/Stockfish) | GPL-3.0 | Separate program driven over UCI, never redistributed here |
| [PyTorch](https://github.com/pytorch/pytorch), [NumPy](https://github.com/numpy/numpy), [pydantic](https://github.com/pydantic/pydantic), [truststore](https://github.com/sethmlarson/truststore) | Permissive (see each project) | Imported libraries |
| [python-zstandard](https://github.com/indygreg/python-zstandard) | BSD-3-Clause | Development only: reads the Lichess dump |
| [Lichess database](https://database.lichess.org/) | CC0 | Downloaded by the user for calibration and evaluation; only fitted coefficients are published |

## What this means

- Maia-3 and python-chess run inside our process, so the combined program is distributed under
  AGPL-3.0 terms.
- The AGPL also covers network use: people who interact with a modified version over a network must
  be offered its source. The web panel and the bot profile will link to this repository.
- Anyone who redistributes Stockfish must follow the GPL, including providing its source.

## Piece sets and board themes

Only sets with a clear license that allows reuse are accepted; non-commercial and unlicensed sets
are not. Each set added to the project must be listed here with its author, source and license.
