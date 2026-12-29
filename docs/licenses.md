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
| [OpenCV](https://github.com/opencv/opencv-python), [Playwright](https://github.com/microsoft/playwright-python) | Apache-2.0 (OpenCV wheels also contain LGPL-2.1 FFmpeg) | Imported libraries |
| [FastAPI](https://github.com/fastapi/fastapi), [uvicorn](https://github.com/encode/uvicorn), [HTTPX](https://github.com/encode/httpx) | MIT, BSD-3-Clause, BSD-3-Clause | Imported libraries |
| Chromium | BSD-3-Clause and others | Separate program, downloaded by Playwright |
| [PyObjC](https://github.com/ronaldoussoren/pyobjc) | MIT | macOS only: finds the browser window with Lichess |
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

No piece set is stored in this repository. The local board and the panel draw the pieces that come with
python-chess (Colin M.L. Burnett). `scripts/download_themes.py` downloads the pictures below
from a pinned revision of [lila](https://github.com/lichess-org/lila), the source of Lichess, to train
board recognition on your computer. Licenses are those stated in lila's `COPYING.md`.

| Piece set | Author | License |
| --- | --- | --- |
| cburnett | Colin M.L. Burnett | GPL-2.0-or-later |
| merida | Armando Hernandez Marroquin | GPL-2.0-or-later |
| fantasy, spatial, celtic | Maurizio Monge | MIT |
| rhosgfx | RhosGFX | CC0-1.0 |
| pirouetti | pirouetti | AGPL-3.0-or-later |
| mpchess | Maxime Chupin | GPL-3.0-or-later |
| pixel | therealqtpi | AGPL-3.0-or-later |
| kiwen-suwi | neverRare | CC-BY-4.0 |
| firi | James Faure | CC-BY-4.0 |
| papercut | Nikolay Anzarov | CC-BY-4.0 |
| totoy | Kosal Sen | CC-BY-4.0 |
| chessnut | Alexis Luengas | Apache-2.0 |
| Board pictures | the lila authors and pirouetti | AGPL-3.0-or-later |

The trained recogniser is not published either; everyone trains it with `scripts/train_vision.py`.
