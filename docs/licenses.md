# Licenses

This is an engineering summary, not legal advice.

FarRook.ai is licensed under **AGPL-3.0-or-later**.

| Component | License | How it is used |
| --- | --- | --- |
| [Maia-3](https://github.com/CSSLab/maia3) code | AGPL-3.0 | Planned: imported into the FarRook process |
| Maia-3 weights | No separate license; the model card refers to the repository | Planned: downloaded by the user, never redistributed here |
| [python-chess](https://github.com/niklasf/python-chess) | GPL-3.0-or-later | Planned: imported into the FarRook process |
| [Stockfish](https://github.com/official-stockfish/Stockfish) | GPL-3.0 | Planned: separate program driven over UCI, never redistributed here |
| [Lichess database](https://database.lichess.org/) | CC0 | Planned: evaluation and calibration data |

## What this means

- Maia-3 and python-chess run inside our process, so the combined program is distributed under
  AGPL-3.0 terms.
- The AGPL also covers network use: people who interact with a modified version over a network must
  be offered its source. The web panel and the bot profile will link to this repository.
- Anyone who redistributes Stockfish must follow the GPL, including providing its source.

## Piece sets and board themes

Only sets with a clear license that allows reuse are accepted; non-commercial and unlicensed sets
are not. Each set added to the project must be listed here with its author, source and license.
