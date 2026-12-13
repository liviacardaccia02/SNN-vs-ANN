#!/usr/bin/env python3
"""
Follow-up experiment analysis (feedback items A: convergence, B: fine-tuning LR).

Seed 0 only, T in {1, 3, 6, 12}, max 60 epochs, patience 7, three arms (one run_main.py
output folder each). Compared against seed 0 of the main experiment (max 30 epochs).

Outputs:
  report/figures/followup_fig1_accuracy_and_best_epoch.{pdf,png}
  report/figures/followup_fig2_validation_curves.{pdf,png}
  results/followup_analysis/{analysis.json, tables.md}

Usage:
    python scripts/analyze_followup.py --followup-dir results/followup --main-dir results/main
Missing (arm, T) results are reported and left out, so it also runs on a partial run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_main as am  # noqa: E402  (shared style, palette and save())
import matplotlib.pyplot as plt  # noqa: E402

SEED, GRID, OLD_CAP = 0, [1, 3, 6, 12], 30
# folder -> (method key in result.json, label, colour, matching main-experiment arm or None)
ARMS = {
    'sg_lr1e-3_e60': ('sg', 'direct SG, lr 1e-3', am.C_SG, 'sg'),
    'hyb_lr1e-4_e60': ('hybrid', 'hybrid FT, lr 1e-4', am.C_HYB, 'hybrid'),
    'hyb_lr1e-3_e60': ('hybrid', 'hybrid FT, lr 1e-3', am.AQUA, None),
}
OUT = am.ROOT / 'results' / 'followup_analysis'


def tr(r, method):
    return r[method]['training' if method == 'sg' else 'ft_training']


def load(fdir: Path, mdir: Path):
    F, missing = {}, []
    for arm in ARMS:
        for T in GRID:
            f = fdir / arm / f'seed{SEED:02d}' / f'T{T:02d}' / 'result.json'
            if f.exists():
                F[arm, T] = json.loads(f.read_text())
            else:
                missing.append(f'{arm} T={T}')
    M = {T: json.loads((mdir / f'seed{SEED:02d}' / f'T{T:02d}' / 'result.json').read_text()) for T in GRID}
    return F, M, missing


def rows(F, M):
    out = []
    for (arm, T), r in sorted(F.items(), key=lambda k: (k[0][1], list(ARMS).index(k[0][0]))):
        method, _, _, main_arm = ARMS[arm]
        t = tr(r, method)
        main_acc = M[T][main_arm]['test_acc'] if main_arm else None
        out.append({
            'arm': arm, 'T': T, 'lr': r['settings']['sg_lr' if method == 'sg' else 'ft_lr'],
            'test_acc': r[method]['test_acc'], 'qualifies': r[method]['qualifies'],
            'main30_test_acc': main_acc,
            'delta_vs_main30_pp': None if main_acc is None else 100 * (r[method]['test_acc'] - main_acc),
            'best_epoch': t['best_epoch'], 'epochs_run': t['total_epochs'],
            'early_stopped': t['early_stopped'], 'best_after_old_cap': t['best_epoch'] > OLD_CAP,
            'best_val_acc': t['best_val_acc'],
            'main30_best_epoch': tr(M[T], main_arm)['best_epoch'] if main_arm else None,
            'wall_min': round(r['wall_s'] / 60, 1),
            'synops': r[method].get('op_counts', {}).get('synops_ac'),
        })
    return out


def fig_accuracy(F, M):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for arm, (method, lab, c, main_arm) in ARMS.items():
        Ts = [T for T in GRID if (arm, T) in F]
        ax.plot(Ts, [F[arm, T][method]['test_acc'] * 100 for T in Ts], color=c, marker='o', ms=3.5,
                label=f'{lab} (max 60 ep)')
        bx.plot(Ts, [tr(F[arm, T], method)['best_epoch'] for T in Ts], color=c, marker='o', ms=3.5)
        if main_arm:
            ax.plot(GRID, [M[T][main_arm]['test_acc'] * 100 for T in GRID], color=c, ls='--', lw=1,
                    marker='o', ms=3.5, mfc='white', label=f'{lab} (main run, max 30 ep)')
    thr = M[GRID[0]]['threshold_s'] * 100
    ax.axhline(thr, color=am.C_ANN, ls=':', lw=1)
    ax.text(GRID[-1], thr + 0.08, 'threshold = ANN − 2 pp', fontsize=7, color=am.C_ANN, va='bottom', ha='right')
    bx.axhline(OLD_CAP, color=am.C_ANN, ls='--', lw=1)
    bx.text(GRID[0], OLD_CAP + 0.8, 'old cap (30)', fontsize=7, color=am.C_ANN, ha='left')
    for a in (ax, bx):
        a.set_xscale('log', base=2)
        a.set_xticks(GRID)
        a.set_xticklabels([str(t) for t in GRID])
        a.set_xlabel('time-steps T (train = test)')
    ax.set_ylabel('test accuracy (%)')
    ax.set_title('(a) test accuracy, seed 0')
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=7, ncol=3,
               loc='upper center', bbox_to_anchor=(0.5, 0.02))
    bx.set_ylabel('best validation epoch')
    bx.set_ylim(0, 62)
    bx.set_title('(b) epoch of best validation accuracy')
    fig.tight_layout()
    am.save(fig, 'followup_fig1_accuracy_and_best_epoch')


def fig_curves(F, M):
    fig, axs = plt.subplots(1, len(GRID), figsize=(7.0, 2.4), sharey=True)
    for ax, T in zip(axs, GRID):
        for arm, (method, lab, c, main_arm) in ARMS.items():
            if (arm, T) in F:
                v = [x * 100 for x in tr(F[arm, T], method)['val_acc_per_epoch']]
                ax.plot(range(1, len(v) + 1), v, color=c, lw=1, label=lab)
            if main_arm:
                v = [x * 100 for x in tr(M[T], main_arm)['val_acc_per_epoch']]
                ax.plot(range(1, len(v) + 1), v, color=c, lw=0.8, ls='--', alpha=0.6)
        ax.axvline(OLD_CAP, color=am.C_ANN, lw=0.8, ls=':')
        ax.set_title(f'T = {T}')
        ax.set_xlabel('epoch')
        ax.set_ylim(93, 99.5)
        ax.set_xlim(0, 61)
    axs[0].set_ylabel('validation accuracy (%)')
    axs[0].legend(frameon=False, fontsize=6.5, loc='lower right')
    fig.suptitle('Validation curves, seed 0: follow-up (solid, max 60 ep) vs main run (dashed, max 30 ep); '
                 'dotted line = old cap', fontsize=8)
    fig.tight_layout()
    am.save(fig, 'followup_fig2_validation_curves')


def table_md(R, missing):
    f = lambda x, d=4: '—' if x is None else (f'{x:.{d}f}' if isinstance(x, float) else str(x))
    L = ['# Follow-up experiment (seed 0, max 60 epochs, patience 7)', '',
         'Δ = follow-up test acc − main-run (max 30 ep) test acc for the same arm and T, in pp.', '',
         '| T | arm | lr | test acc | main-run acc | Δ (pp) | best ep | epochs run | best > 30 | wall (min) |',
         '|---|---|---|---|---|---|---|---|---|---|']
    for r in R:
        L.append(f"| {r['T']} | {r['arm']} | {r['lr']:g} | {f(r['test_acc'])} | {f(r['main30_test_acc'])} | "
                 f"{f(r['delta_vs_main30_pp'], 2)} | {r['best_epoch']} | {r['epochs_run']} | "
                 f"{'yes' if r['best_after_old_cap'] else 'no'} | {r['wall_min']} |")
    if missing:
        L += ['', f'Missing (not yet run): {", ".join(missing)}']
    return '\n'.join(L) + '\n'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--followup-dir', default=str(am.ROOT / 'results' / 'followup'))
    p.add_argument('--main-dir', default=str(am.ROOT / 'results' / 'main'))
    a = p.parse_args()
    F, M, missing = load(Path(a.followup_dir), Path(a.main_dir))
    R = rows(F, M)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'analysis.json').write_text(json.dumps({'rows': R, 'missing': missing}, indent=2))
    (OUT / 'tables.md').write_text(table_md(R, missing))
    fig_accuracy(F, M)
    fig_curves(F, M)
    print(table_md(R, missing))


if __name__ == '__main__':
    main()
