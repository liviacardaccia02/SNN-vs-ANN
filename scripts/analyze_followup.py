#!/usr/bin/env python3
"""
Follow-up experiment analysis (feedback items A: convergence, B: fine-tuning LR).

Seeds 0-2 (whatever has finished), T in {1, 3, 6, 12}, max 60 epochs, patience 7, three arms
(one run_main.py output folder each). Compared against the same seeds of the main experiment
(max 30 epochs). Per (arm, T): mean ± SD over the available seeds, with n shown.

Outputs:
  report/figures/followup_fig1_accuracy_and_best_epoch.{pdf,png}
  report/figures/followup_fig2_validation_curves.{pdf,png}
  results/followup_analysis/{analysis.json, tables.md}

Usage:
    python scripts/analyze_followup.py --followup-dir results/followup --main-dir results/main
Missing (arm, T, seed) results are reported and left out, so it also runs on a partial run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_main as am  # noqa: E402  (shared style, palette, save() and msd())
import matplotlib.pyplot as plt  # noqa: E402

SEEDS, GRID, OLD_CAP = [0, 1, 2], [1, 3, 6, 12], 30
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
            for s in SEEDS:
                f = fdir / arm / f'seed{s:02d}' / f'T{T:02d}' / 'result.json'
                if f.exists():
                    F[arm, T, s] = json.loads(f.read_text())
                else:
                    missing.append(f'{arm} T={T} seed {s}')
    M = {(T, s): json.loads((mdir / f'seed{s:02d}' / f'T{T:02d}' / 'result.json').read_text())
         for T in GRID for s in SEEDS}
    return F, M, missing


def seeds_of(F, arm, T):
    return [s for s in SEEDS if (arm, T, s) in F]


def rows(F, M):
    """One row per finished run."""
    out = []
    for (arm, T, s), r in sorted(F.items(), key=lambda k: (k[0][1], list(ARMS).index(k[0][0]), k[0][2])):
        method, _, _, main_arm = ARMS[arm]
        t = tr(r, method)
        main_acc = M[T, s][main_arm]['test_acc'] if main_arm else None
        out.append({
            'arm': arm, 'T': T, 'seed': s, 'lr': r['settings']['sg_lr' if method == 'sg' else 'ft_lr'],
            'test_acc': r[method]['test_acc'], 'qualifies': r[method]['qualifies'],
            'main30_test_acc': main_acc,
            'delta_vs_main30_pp': None if main_acc is None else 100 * (r[method]['test_acc'] - main_acc),
            'best_epoch': t['best_epoch'], 'epochs_run': t['total_epochs'],
            'early_stopped': t['early_stopped'], 'best_after_old_cap': t['best_epoch'] > OLD_CAP,
            'best_val_acc': t['best_val_acc'],
            'main30_best_epoch': tr(M[T, s], main_arm)['best_epoch'] if main_arm else None,
            'wall_min': round(r['wall_s'] / 60, 1),
            'synops': r[method].get('op_counts', {}).get('synops_ac'),
        })
    return out


def summary(R):
    """Mean ± SD per (arm, T) over the finished seeds; Δ is paired (same seeds of the main run)."""
    out = []
    for T in GRID:
        for arm in ARMS:
            rs = [r for r in R if r['arm'] == arm and r['T'] == T]
            if not rs:
                continue
            acc, d = am.msd([r['test_acc'] for r in rs]), [r['delta_vs_main30_pp'] for r in rs]
            out.append({
                'arm': arm, 'T': T, 'n': len(rs), 'seeds': [r['seed'] for r in rs],
                'test_acc_mean': acc[0], 'test_acc_sd': acc[1],
                'main30_test_acc_mean': None if d[0] is None else am.msd([r['main30_test_acc'] for r in rs])[0],
                'delta_pp_mean': None if d[0] is None else am.msd(d)[0],
                'delta_pp_sd': None if d[0] is None else am.msd(d)[1],
                'best_epoch_mean': am.msd([r['best_epoch'] for r in rs])[0],
                'best_epochs': [r['best_epoch'] for r in rs],
                'n_best_after_old_cap': sum(r['best_after_old_cap'] for r in rs),
                'all_qualify': all(r['qualifies'] for r in rs),
                'wall_min_mean': am.msd([r['wall_min'] for r in rs])[0],
            })
    return out


def fig_accuracy(F, M):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for k, (arm, (method, lab, c, main_arm)) in enumerate(ARMS.items()):
        Ts = [T for T in GRID if seeds_of(F, arm, T)]
        jit = (k - 1) * 0.04  # small horizontal offset so the error bars do not overlap
        x = [T * 2 ** jit for T in Ts]
        acc = [am.msd([F[arm, T, s][method]['test_acc'] * 100 for s in seeds_of(F, arm, T)]) for T in Ts]
        ep = [am.msd([tr(F[arm, T, s], method)['best_epoch'] for s in seeds_of(F, arm, T)]) for T in Ts]
        ax.errorbar(x, [m for m, _ in acc], yerr=[e for _, e in acc], color=c, marker='o', ms=3.5,
                    capsize=2, lw=1.2, label=f'{lab} (max 60 ep)')
        bx.errorbar(x, [m for m, _ in ep], yerr=[e for _, e in ep], color=c, marker='o', ms=3.5, capsize=2, lw=1.2)
        for T, xx in zip(Ts, x):  # individual seeds
            bx.scatter([xx] * len(seeds_of(F, arm, T)),
                       [tr(F[arm, T, s], method)['best_epoch'] for s in seeds_of(F, arm, T)],
                       s=6, color=c, alpha=0.45, lw=0)
        if main_arm:  # main run, averaged over the same seeds as the follow-up point
            mm = [am.msd([M[T, s][main_arm]['test_acc'] * 100 for s in seeds_of(F, arm, T)])[0] for T in Ts]
            ax.plot(x, mm, color=c, ls='--', lw=1, marker='o', ms=3.5, mfc='white',
                    label=f'{lab} (main run, max 30 ep)')
    thr = M[GRID[0], 0]['threshold_s'] * 100
    ax.axhline(thr, color=am.C_ANN, ls=':', lw=1)
    ax.text(GRID[-1], thr + 0.08, 'threshold = ANN − 2 pp (seed 0)', fontsize=7, color=am.C_ANN,
            va='bottom', ha='right')
    bx.axhline(OLD_CAP, color=am.C_ANN, ls='--', lw=1)
    bx.text(GRID[0], OLD_CAP + 0.8, 'old cap (30)', fontsize=7, color=am.C_ANN, ha='left')
    for a in (ax, bx):
        a.set_xscale('log', base=2)
        a.set_xticks(GRID)
        a.set_xticklabels([str(t) for t in GRID])
        a.set_xlabel('time-steps T (train = test)')
    ax.set_ylabel('test accuracy (%)')
    ax.set_title('(a) test accuracy, mean ± SD over seeds')
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=7, ncol=3,
               loc='upper center', bbox_to_anchor=(0.5, 0.02))
    bx.set_ylabel('best validation epoch')
    bx.set_ylim(0, 62)
    bx.set_title('(b) epoch of best val. acc (dots = seeds)')
    fig.tight_layout()
    am.save(fig, 'followup_fig1_accuracy_and_best_epoch')


def fig_curves(F, M):
    fig, axs = plt.subplots(1, len(GRID), figsize=(7.0, 2.4), sharey=True)
    for ax, T in zip(axs, GRID):
        for arm, (method, lab, c, main_arm) in ARMS.items():
            for i, s in enumerate(seeds_of(F, arm, T)):
                v = [x * 100 for x in tr(F[arm, T, s], method)['val_acc_per_epoch']]
                ax.plot(range(1, len(v) + 1), v, color=c, lw=0.9, alpha=0.85, label=lab if i == 0 else None)
                if main_arm:
                    v = [x * 100 for x in tr(M[T, s], main_arm)['val_acc_per_epoch']]
                    ax.plot(range(1, len(v) + 1), v, color=c, lw=0.7, ls='--', alpha=0.45)
        ax.axvline(OLD_CAP, color=am.C_ANN, lw=0.8, ls=':')
        ax.set_title(f'T = {T}')
        ax.set_xlabel('epoch')
        ax.set_ylim(93, 99.5)
        ax.set_xlim(0, 61)
    axs[0].set_ylabel('validation accuracy (%)')
    axs[0].legend(frameon=False, fontsize=6.5, loc='lower right')
    fig.suptitle('Validation curves, one line per seed: follow-up (solid, max 60 ep) vs main run '
                 '(dashed, max 30 ep); dotted line = old cap', fontsize=8)
    fig.tight_layout()
    am.save(fig, 'followup_fig2_validation_curves')


def table_md(S, R, missing):
    f = lambda x, d=4: '—' if x is None else (f'{x:.{d}f}' if isinstance(x, float) else str(x))
    pm = lambda m, s, d=4: '—' if m is None else f'{m:.{d}f} ± {s:.{d}f}'
    L = ['# Follow-up experiment (max 60 epochs, patience 7)', '',
         'Mean ± SD over the finished seeds (n). Δ = follow-up − main run (max 30 ep), same arm, T and seeds, in pp.',
         '',
         '| T | arm | n | test acc | main-run acc | Δ (pp) | best epochs | best > 30 | all qualify | wall (min) |',
         '|---|---|---|---|---|---|---|---|---|---|']
    for r in S:
        L.append(f"| {r['T']} | {r['arm']} | {r['n']} | {pm(r['test_acc_mean'], r['test_acc_sd'])} | "
                 f"{f(r['main30_test_acc_mean'])} | {pm(r['delta_pp_mean'], r['delta_pp_sd'] or 0.0, 2)} | "
                 f"{', '.join(map(str, r['best_epochs']))} | {r['n_best_after_old_cap']}/{r['n']} | "
                 f"{'yes' if r['all_qualify'] else 'no'} | {r['wall_min_mean']:.1f} |")
    L += ['', '## Per run', '',
          '| T | arm | seed | test acc | main-run acc | Δ (pp) | best ep | epochs run | wall (min) |',
          '|---|---|---|---|---|---|---|---|---|']
    for r in R:
        L.append(f"| {r['T']} | {r['arm']} | {r['seed']} | {f(r['test_acc'])} | {f(r['main30_test_acc'])} | "
                 f"{f(r['delta_vs_main30_pp'], 2)} | {r['best_epoch']} | {r['epochs_run']} | {r['wall_min']} |")
    if missing:
        L += ['', f'Missing (not run): {", ".join(missing)}']
    return '\n'.join(L) + '\n'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--followup-dir', default=str(am.ROOT / 'results' / 'followup'))
    p.add_argument('--main-dir', default=str(am.ROOT / 'results' / 'main'))
    a = p.parse_args()
    F, M, missing = load(Path(a.followup_dir), Path(a.main_dir))
    R = rows(F, M)
    S = summary(R)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'analysis.json').write_text(json.dumps({'summary': S, 'rows': R, 'missing': missing}, indent=2))
    (OUT / 'tables.md').write_text(table_md(S, R, missing))
    fig_accuracy(F, M)
    fig_curves(F, M)
    print(table_md(S, R, missing))


if __name__ == '__main__':
    main()
