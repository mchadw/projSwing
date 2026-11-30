# projSwing

Tennis Match Charting Project analysis and data-quality tooling.

## Pipeline

1. [`player_qc.ipynb`](player_qc.ipynb): set `PLAYER`, the earliest plausible
   match date, and the Google Drive paths. It validates the raw CSVs through
   `data_qc.py`, records every exclusion, and saves clean per-player artifacts
   under `qc/<player_slug>/` (for example `qc/carlos_alcaraz/`).
2. [`alcarazAnalysis.ipynb`](alcarazAnalysis.ipynb): set `PLAYER` (it must match
   the QC run). It loads that player's clean snapshot with `load_artifacts`,
   extracts opponent-shot -> player-response transitions, fits the modal and
   baseline models on a chronological match-level split, and computes the
   Habit Margin / Pattern-Break Payoff coaching metrics.

## Code

[`data_qc.py`](data_qc.py) is the single source for loading, filtering, QC, the
shot parser (`rally`, `response_pairs`) and artifact I/O. The notebooks import it
rather than carrying their own copies.
