"""
Training summary of the 100 %-data models (Frechet, Hausdorff, DTW), read from the training logs in the
database (tsmini.training_log, trajcl.training_log, convtraj.training_log). Read only.

    python training_summary.py      -> ../training_summary.md

Epochs are numbered as in the logs, from 0 (TrajCL: 0-29). "Epochs run" is a count.
"""
import os
import re

import common

# Which log belongs to which 100 % model. None = no log found.
LOGS = {
    ('TSMini', 'frechet'): ('tsmini', '20261116_220921.log'),      # trained the checkpoint ..._frechet_best.pt
    ('TSMini', 'hausdorff'): None,
    ('TSMini', 'dtw'): None,
    ('TrajCL', 'frechet'): ('trajcl', '20261114_200433.log'),      # same run as pipeline_..._finetune.log
    ('TrajCL', 'hausdorff'): ('trajcl', '20261130_170804.log'),
    ('TrajCL', 'dtw'): ('trajcl', '20261130_175916.log'),
    ('ConvTraj', 'frechet'): ('convtraj', 'fraction_beijing_20200_100pct.log'),  # model identical to exp/beijing_20200
    ('ConvTraj', 'hausdorff'): ('convtraj', 'measure_beijing_20200_hausdorff.log'),
    ('ConvTraj', 'dtw'): ('convtraj', 'measure_beijing_20200_dtw.log'),
}
MEASURE_NAME = {'frechet': 'Fréchet', 'hausdorff': 'Hausdorff', 'dtw': 'DTW'}


def read_log(schema, name):
    with common.connect() as conn, conn.cursor() as cur:
        cur.execute(f'SELECT content FROM {schema}.training_log WHERE file_name = %s', (name,))
        row = cur.fetchone()
    return None if row is None else row[0]


def check_measure(text, measure):
    m = re.search(r'trajsimi_measure_fn_name = (\w+)', text) or re.search(r'--dist_type[ =](\w+)', text)
    return m is None or m.group(1) == measure


def tsmini_trajcl(text):
    eps = [int(x) for x in re.findall(r'eval\.\s+i_ep=(\d+)', text)]
    end = re.search(r'training end\. @=([\d.]+), best_epoch=(\d+), best_hr_eval=([\d.]+)', text)
    max_ep = int(re.search(r'trajsimi_epoch = (\d+)', text).group(1))
    patience = re.search(r'trajsimi_training_bad_patience = (\d+)', text)
    run = len(set(eps))
    best = int(end.group(2))
    if run < max_ep:
        stop = f'early stopping ({run - 1 - best} epoker uden forbedring)'
    else:
        stop = f'max {max_ep} epoker'
    return {'run': run, 'best': best, 'hr5': float(end.group(3)), 'stop': stop, 'max': max_ep,
            'secs': float(end.group(1)), 'patience': patience.group(1) if patience else '?'}


def convtraj(text):
    ep = re.findall(r'Print Epoch: \[\s*(\d+)/(\d+)\], Rank Loss: ([\d.]+), Mse Loss: ([\d.]+), Total Loss: ([\d.]+)', text)
    first, last = ep[0], ep[-1]
    return {'run': len(ep), 'max': int(first[1]), 'first': float(first[4]), 'last': float(last[4]),
            'first_parts': (float(first[2]), float(first[3])), 'last_parts': (float(last[2]), float(last[3]))}


def main():
    rows, notes = [], []
    for (model, measure), src in LOGS.items():
        label = [model, MEASURE_NAME[measure]]
        text = read_log(*src) if src else None
        if text is None:
            what = 'ingen log i databasen' if src is None else f'log {src[1]} ikke fundet'
            rows.append(label + [f'mangler ({what})', '–', '–', '–', '–'])
            continue
        if not check_measure(text, measure):
            rows.append(label + [f'log {src[1]} har et andet mål', '–', '–', '–', '–'])
            continue
        if model in ('TSMini', 'TrajCL'):
            s = tsmini_trajcl(text)
            stop = s['stop'] if model == 'TSMini' else '–'
            rows.append(label + [f'{s["run"]} (af max {s["max"]})', str(s['best']), f'{s["hr5"]:.4f}', stop,
                                 f'`{src[0]}.training_log/{src[1]}`'])
        else:
            s = convtraj(text)
            rows.append(label + [f'{s["run"]} (af {s["max"]})', '–', '–',
                                 f'total loss {s["first"]:.4f} → {s["last"]:.4f}',
                                 f'`{src[0]}.training_log/{src[1]}`'])
            notes.append(f'{model} {MEASURE_NAME[measure]}: første epoke rank/MSE-loss {s["first_parts"][0]:.4f}/'
                         f'{s["first_parts"][1]:.4f}, sidste {s["last_parts"][0]:.4f}/{s["last_parts"][1]:.4f}.')

    header = ['Model', 'Ground truth', 'Epoker kørt', 'Bedste epoke', 'Bedste eval-HR@5',
              'Stop / loss (første → sidste epoke)', 'Log']
    table = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    table += ['| ' + ' | '.join(r) + ' |' for r in rows]
    text = TEMPLATE.format(table='\n'.join(table), loss_notes='\n'.join(f'- {n}' for n in notes))
    out = os.path.join(common.RESULTS, 'training_summary.md')
    with open(out, 'w', encoding='utf-8') as f:
        f.write(text)
    print("wrote", out)


TEMPLATE = """# Træningsforløb, modeller trænet på 100 % af træningsdata

Læst fra træningslogs i databasen (`tsmini.training_log`, `trajcl.training_log`, `convtraj.training_log`).
Intet er trænet igen, og databasen er ikke ændret. Lavet af `scripts/training_summary.py`.

{table}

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
{loss_notes}

## Hvilken log hører til hvilken model

- **TSMini Fréchet:** `20261116_220921.log`. Det er kørslen, der gemte `beijing_20200_trajsimi_TSMini_frechet_best.pt`,
  den model, der bruges til søgning og embeddings. Der findes også en senere 100 %-kørsel fra
  fraktionseksperimentet (`fraction_beijing_20200_100pct.log`, model `…_frechet_best_frac100.pt`). Den er ikke
  med i tabellen.
- **TSMini Hausdorff og DTW:** Der er ingen log i `tsmini.training_log`. Modellerne findes i `tsmini.file` og
  som filer i `Downloads/tsmini_hausdorff_dtw_Jesper6553`, men uden log. Checkpointet indeholder kun
  encoder-vægtene (`{{"encoder": …}}`) og intet epokenummer. Antal epoker, bedste epoke og stopårsag kan derfor
  ikke aflæses. Loggen skal findes hos den, der trænede dem.
- **TrajCL Fréchet:** `20261114_200433.log`. `pipeline_beijing_20200_20261114_123552_finetune.log` er samme
  kørsel (samme `training end`-linje).
- **ConvTraj Fréchet:** `fraction_beijing_20200_100pct.log`. Modellen i `exp/beijing_20200` er byte for byte
  identisk med fraktionseksperimentets 100 %-model (samme md5), så det er dens log.
- **ConvTraj Hausdorff og DTW:** `measure_beijing_20200_*.log` fra `run_measures.py`.
"""

if __name__ == '__main__':
    main()
