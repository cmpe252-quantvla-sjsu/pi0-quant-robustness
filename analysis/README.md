# analysis/

Outputs and notebooks for the report. Everything here is regenerated from `results/` by
a script, so no number is copied by hand.

| File | Made by | What |
|---|---|---|
| `qrp.md`, `qrp.json` | `scripts/qrp_bootstrap.py` | Success rates, gaps, QRP, H1 decision, Holm tests |
| `mixed_model.md`, `mixed_model.json` | `scripts/mixed_model_data.py` → `mixed_model_long.csv`, then `analysis/mixed_model.R` (lme4) | Logistic mixed-effects sensitivity model (proposal Eq. 7), with a conditional-logistic check |
| figures (planned) | Both | Success-rate and QRP plots for the report |
| `../results/E5/` | `scripts/e5_videos.py` (`merge`, `kappa`, `report`) | E5 final codes, key and report, Cohen's κ (codebook: `docs/FAILURE_CODEBOOK.md`) |

Run analysis only on frozen core files: E2–E4 after the experiment freeze (Nov 20).
