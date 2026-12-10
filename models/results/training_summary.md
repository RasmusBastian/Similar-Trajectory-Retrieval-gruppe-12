# Træningsforløb, modeller trænet på 100 % af træningsdata

Læst fra træningslogs i databasen (`tsmini.training_log`, `trajcl.training_log`, `convtraj.training_log`).
Intet er trænet igen, og databasen er ikke ændret. Lavet af `scripts/training_summary.py`.

| Model | Ground truth | Epoker kørt | Bedste epoke | Bedste eval-HR@5 | Stop / loss (første → sidste epoke) | Log |
|---|---|---|---|---|---|---|
| TSMini | Fréchet | 27 (af max 30) | 21 | 0.8022 | early stopping (5 epoker uden forbedring) | `tsmini.training_log/20261116_220921.log` |
| TSMini | Hausdorff | mangler (ingen log i databasen) | – | – | – | – |
| TSMini | DTW | mangler (ingen log i databasen) | – | – | – | – |
| TrajCL | Fréchet | 30 (af max 30) | 29 | 0.5860 | – | `trajcl.training_log/20261114_200433.log` |
| TrajCL | Hausdorff | 30 (af max 30) | 29 | 0.5646 | – | `trajcl.training_log/20261130_170804.log` |
| TrajCL | DTW | 30 (af max 30) | 29 | 0.3254 | – | `trajcl.training_log/20261130_175916.log` |
| ConvTraj | Fréchet | 200 (af 200) | – | – | total loss 0.1742 → 0.0036 | `convtraj.training_log/fraction_beijing_20200_100pct.log` |
| ConvTraj | Hausdorff | 200 (af 200) | – | – | total loss 0.2252 → 0.0040 | `convtraj.training_log/measure_beijing_20200_hausdorff.log` |
| ConvTraj | DTW | 200 (af 200) | – | – | total loss 0.0560 → 0.0011 | `convtraj.training_log/measure_beijing_20200_dtw.log` |

## Sådan er tallene læst

- **Nummerering:** Epoker nummereres fra 0, som i logsene. TrajCL's 30 epoker er altså 0–29, og bedste epoke 29
  er den sidste. TSMini nummereres på samme måde. "Epoker kørt" er et antal.
- **TSMini:** "Epoker kørt" er antallet af `eval.`-linjer. Bedste epoke og bedste eval-HR@5 står i linjen
  `training end … best_epoch, best_hr_eval`.
  - `best_hr_eval` er HR@5 på evaluerings-splittet (1.000 trajectories). Det er `eval_metrics[4]` i
    `TSMini/task/trajsimi.py`, hvor rækkefølgen er HR@10, HR@50, R10@50, HR@5, HR@20, R5@20.
  - Early stopping: træningen stopper efter 5 epoker i træk uden forbedring (`trajsimi_training_bad_patience`),
    ellers efter max 30.
- **TrajCL (fine-tuning):** samme logformat. `best_hr_eval` er HR@5 på evaluerings-splittet (`eval_metrics[1]`
  i `TrajCL/task/trajsimi.py`). TrajCL har ingen kolonne for stopårsag, som ønsket. Alle tre kørte dog alle 30
  epoker, med bedste epoke som den sidste.
- **ConvTraj:** antallet af `Print Epoch`-linjer og `Total Loss` i den første og sidste. Total loss = rank-loss
  + MSE-loss:
- ConvTraj Fréchet: første epoke rank/MSE-loss 0.0000/0.1742, sidste 0.0033/0.0003.
- ConvTraj Hausdorff: første epoke rank/MSE-loss 0.0000/0.2252, sidste 0.0037/0.0003.
- ConvTraj DTW: første epoke rank/MSE-loss 0.0000/0.0560, sidste 0.0009/0.0002.

## Hvilken log hører til hvilken model

- **TSMini Fréchet:** `20261116_220921.log`. Det er kørslen, der gemte `beijing_20200_trajsimi_TSMini_frechet_best.pt`,
  den model, der bruges til søgning og embeddings. Der findes også en senere 100 %-kørsel fra
  fraktionseksperimentet (`fraction_beijing_20200_100pct.log`, model `…_frechet_best_frac100.pt`). Den er ikke
  med i tabellen.
- **TSMini Hausdorff og DTW:** Der er ingen log i `tsmini.training_log`. Modellerne findes i `tsmini.file` og
  som filer i `Downloads/tsmini_hausdorff_dtw_Jesper6553`, men uden log. Checkpointet indeholder kun
  encoder-vægtene (`{"encoder": …}`) og intet epokenummer. Antal epoker, bedste epoke og stopårsag kan derfor
  ikke aflæses. Loggen skal findes hos den, der trænede dem.
- **TrajCL Fréchet:** `20261114_200433.log`. `pipeline_beijing_20200_20261114_123552_finetune.log` er samme
  kørsel (samme `training end`-linje).
- **ConvTraj Fréchet:** `fraction_beijing_20200_100pct.log`. Modellen i `exp/beijing_20200` er byte for byte
  identisk med fraktionseksperimentets 100 %-model (samme md5), så det er dens log.
- **ConvTraj Hausdorff og DTW:** `measure_beijing_20200_*.log` fra `run_measures.py`.
