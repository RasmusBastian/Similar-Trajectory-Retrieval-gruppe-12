"""
Combine parts/*.csv into robustness.csv, efficiency.csv and the tables of RESULTS.md (models as columns:
TrajCL, TSMini, ConvTraj). The prose of RESULTS.md (method and deviations) is in RESULTS_TEMPLATE below.

    python make_report.py
"""
import csv
import glob
import os
import subprocess

import common

R = common.RESULTS
COLS = common.MODEL_NAMES


def read(path):
    with open(path, encoding='utf-8') as f:
        return list(csv.DictReader(f))


def hardware():
    def ps(cmd):
        try:
            return subprocess.run(['powershell', '-NoProfile', '-Command', cmd], capture_output=True, text=True,
                                  timeout=60).stdout.strip()
        except Exception:
            return ''
    cpu = ps('$c=Get-CimInstance Win32_Processor; "$($c.Name.Trim()) ($($c.NumberOfCores) cores / $($c.NumberOfLogicalProcessors) threads)"')
    ram = ps('"{0:N1} GB" -f ((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB)')
    try:
        gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'],
                             capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception:
        gpu = 'none'
    osv = ps('(Get-CimInstance Win32_OperatingSystem).Caption')
    return cpu, ram, gpu, osv


def combine(pattern, out):
    rows = []
    for p in sorted(glob.glob(os.path.join(common.PARTS, pattern))):
        rows += read(p)
    with open(os.path.join(R, out), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def f2(v, nd=2):
    return '' if v in ('', None) else f'{float(v):.{nd}f}'


def table(header, body):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(r) + ' |' for r in body]
    return '\n'.join(out)


def robustness_table(rows, conditions, with_ref=False):
    by = {(r['model'], r['condition']): r for r in rows}

    def cell(m, cond, key, nd):
        return f2(by[(m, cond)][key], nd) if (m, cond) in by else 'n/a'
    body = []
    for cond, label in conditions:
        body.append([label, 'Mean Rank'] + [cell(m, cond, 'mean_rank', 2) for m in COLS])
        body.append(['', 'Median rank'] + [cell(m, cond, 'median_rank', 1) for m in COLS])
        body.append(['', 'HR@10'] + [cell(m, cond, 'hr10', 3) for m in COLS])
    if with_ref:
        body.append(['Reference: hel query, gemte embeddings', 'HR@10'] +
                    [cell(m, 'ref_full_query', 'hr10', 3) for m in COLS])
    return table(['Betingelse', 'Mål'] + list(COLS), body)


def efficiency_table(rows):
    def get(model, device, metric, size=None, field='mean_ms'):
        for r in rows:
            if r['model'] == model and r['device'].startswith(device) and r['metric'] == metric and \
                    (size is None or r['db_size'] == str(size)):
                return r[field]
        return None

    body = []
    for dev, devname in (('cpu', 'CPU'), ('cuda', 'GPU')):
        if not any(r['device'].startswith(dev) for r in rows if r['model'] in COLS):
            continue
        for size, synth in common_sizes():
            lab = f'Responstid {devname}, ' + f'{size:,}'.replace(',', '.') + f' traj.{" *" if synth else ""}'
            cells = []
            for m in COLS:
                mean, sd, p95 = (get(m, dev, 'response_time', size, k) for k in ('mean_ms', 'std_ms', 'p95_ms'))
                cells.append('n/a' if mean is None else f'{float(mean):.2f} ± {float(sd):.2f} (P95 {float(p95):.2f})')
            body.append([lab] + cells)
        for size in (49934,):
            cells = []
            for m in COLS:
                e, s = get(m, dev, 'embed_time', size), get(m, dev, 'search_time', size)
                cells.append('n/a' if e is None else f'{float(e):.2f} / {float(s):.2f}')
            body.append([f'  heraf embed / søg {devname}, 49.934 traj.'] + cells)
        cells = []
        for m in COLS:
            v = get(m, dev, 'embed_all_s', field='value')
            cells.append('n/a' if v is None else f'{float(v):.1f} s')
        body.append([f'Embed alle 49.934 traj. {devname}'] + cells)
    body.append(['Antal parametre'] + [f'{int(get(m, "cpu", "parameters", field="value")):,}'.replace(',', '.')
                                        if get(m, 'cpu', 'parameters', field='value') else 'n/a' for m in COLS])
    body.append(['Embedding-størrelse'] + [f'{get(m, "cpu", "embedding_dim", field="value")} float32 '
                                            f'({int(get(m, "cpu", "embedding_dim", field="value")) * 4} B)'
                                            if get(m, 'cpu', 'embedding_dim', field='value') else 'n/a' for m in COLS])
    return table(['Mål'] + list(COLS), body)


def common_sizes():
    from efficiency import SIZES
    return SIZES


def main():
    rob = combine('robustness_[!r]*.csv', 'robustness.csv')
    eff = combine('efficiency_*.csv', 'efficiency.csv')
    cpu, ram, gpu, osv = hardware()
    base = [r for r in eff if r['model'] == 'Exact Frechet']
    base_txt = (f'{float(base[0]["mean_ms"]):,.0f} ms i gennemsnit, P95 {float(base[0]["p95_ms"]):,.0f} ms '
                f'({base[0]["note"]})' if base else 'ikke kørt')
    check = read(os.path.join(common.PARTS, 'embedding_check.csv')) if os.path.exists(
        os.path.join(common.PARTS, 'embedding_check.csv')) else []
    check_txt = '\n'.join(f'| {r["model"]} | {float(r["mean_abs_diff"]):.2e} | {float(r["max_abs_diff"]):.2e} | '
                          f'{float(r["same_nn_first500"]):.3f} |' for r in check)
    clip = {r['model']: r for r in rob if r['condition'] == 'e_shift500'}
    clip_txt = ', '.join(f'{m}: {clip[m]["clipped_points"]}' for m in COLS if m in clip)
    notes = {r['model']: r['note'] for r in eff if r['metric'] == 'parameters'}

    text = RESULTS_TEMPLATE.format(
        rob_table=robustness_table(rob, common.CONDITIONS, with_ref=True),
        rob_extra_table=robustness_table(rob, common.EXTRA_CONDITIONS), eff_table=efficiency_table(eff), base_txt=base_txt,
        cpu=cpu, ram=ram, gpu=gpu or 'ingen', osv=osv, check_txt=check_txt, clip_txt=clip_txt,
        param_notes='\n'.join(f'- {m}: {notes.get(m, "")}' for m in COLS))
    with open(os.path.join(R, 'RESULTS.md'), 'w', encoding='utf-8') as f:
        f.write(text)
    print('wrote robustness.csv, efficiency.csv, RESULTS.md in', R)


RESULTS_TEMPLATE = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'RESULTS_TEMPLATE.md'),
                        encoding='utf-8').read()

if __name__ == '__main__':
    main()
