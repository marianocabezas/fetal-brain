"""
make_figures.py
Figures for the two questions of the study, from the CSV files written by
segmentation_agreement.py and compare_biometry_methods.py.

ISSUE 1 - do observers (and the network) segment alike?
  fig1a_dice_vs_consensus.png   Dice vs the STAPLE consensus, per observer and
                                structure (box + every case as a dot)
  fig1b_pairwise_dice.png       mean pairwise Dice matrix, one panel per structure
  fig1c_network_within.png      per case: range of doctor-doctor Dice vs the
                                network's mean Dice to the doctors
  fig1d_fleiss_kappa.png        Fleiss' kappa among the doctors, per structure

ISSUE 2 - can the automatic methods reproduce the biometries?
  fig2a_bland_altman.png        method vs method, one row per measure
  fig2b_method_vs_observers.png size of the method differences next to the
                                spread between doctors (does the method matter?)
  fig2c_network_biometry.png    per case: doctors' range of each biometry vs the
                                value from the network's segmentation
  fig2d_consensus_rules.png     how often each outlier rule was used

    python make_figures.py --agreement agreement_results_net \
        --methods method_comparison --out figures [--method consensus]

--method chooses which method is used in fig2c (default: consensus).
Missing input files are skipped with a message.
"""
import os
import argparse
import itertools

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STRUCTURES = ['cerebellum', 'cisterna_magna', 'cavum', 'nuchal_fold']
STRUCT_LABEL = {'cerebellum': 'Cerebellum', 'cisterna_magna': 'Cisterna magna',
                'cavum': 'Cavum', 'nuchal_fold': 'Nuchal fold'}
MEASURES = ['DTC', 'CM', 'PN', 'CSPV', 'CSPH']
METHOD_LABEL = {'ellipsenet': 'EllipseNet', 'hc18_unet': 'HC18-UNet',
                'com': 'Centre of mass', 'consensus': 'Consensus'}
NETWORK = 'network'
NET_COLOUR, DOC_COLOUR = 'tab:red', 'tab:blue'


def read(path, **kw):
    if not os.path.exists(path):
        print('skipped (not found):', path)
        return None
    return pd.read_csv(path, dtype={'case': str}, **kw)


def order_obs(obs):
    return sorted(set(obs), key=lambda o: (o == NETWORK, o))


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name), dpi=150)
    plt.close(fig)
    print('wrote', name)


# ----------------------------------------------------------------- ISSUE 1
def fig1a(cons, out):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), sharey=True)
    rng = np.random.default_rng(0)
    for ax, s in zip(axes, STRUCTURES):
        c = cons[cons.structure == s]
        obs = order_obs(c.observer)
        data = [c[c.observer == o].dice_vs_consensus.dropna().values for o in obs]
        bp = ax.boxplot(data, widths=0.6, showfliers=False, patch_artist=True)
        for patch, o in zip(bp['boxes'], obs):
            patch.set_facecolor('#f4c7c3' if o == NETWORK else '#cfe0f3')
        for i, (o, d) in enumerate(zip(obs, data), start=1):
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(d)), d, s=10,
                       color=NET_COLOUR if o == NETWORK else DOC_COLOUR, alpha=0.7, zorder=3)
        ax.set_xticks(range(1, len(obs) + 1), obs, rotation=45, ha='right')
        ax.set_title(STRUCT_LABEL[s])
        ax.grid(axis='y', alpha=0.3)
    axes[0].set_ylabel('Dice vs consensus')
    fig.suptitle('Issue 1 - agreement of each observer with the consensus of the doctors')
    save(fig, out, 'fig1a_dice_vs_consensus.png')


def fig1b(pw, out):
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.6))
    vmin = max(0.0, np.nanpercentile(pw.groupby(['structure', 'obs1', 'obs2']).dice.mean(), 2) - 0.05)
    for ax, s in zip(axes, STRUCTURES):
        sub = pw[pw.structure == s]
        obs = order_obs(list(sub.obs1) + list(sub.obs2))
        M = np.full((len(obs), len(obs)), np.nan)
        for (a, b), g in sub.groupby(['obs1', 'obs2']).dice:
            M[obs.index(a), obs.index(b)] = M[obs.index(b), obs.index(a)] = g.mean()
        im = ax.imshow(M, vmin=vmin, vmax=1, cmap='viridis')
        for i, j in itertools.product(range(len(obs)), repeat=2):
            if i != j and np.isfinite(M[i, j]):
                ax.text(j, i, '{:.2f}'.format(M[i, j]), ha='center', va='center', fontsize=7,
                        color='w' if M[i, j] < (vmin + 1) / 2 else 'k')
        ax.set_xticks(range(len(obs)), obs, rotation=45, ha='right', fontsize=8)
        ax.set_yticks(range(len(obs)), obs, fontsize=8)
        ax.set_title(STRUCT_LABEL[s])
    fig.colorbar(im, ax=axes, fraction=0.015, label='mean pairwise Dice')
    fig.suptitle('Issue 1 - mean pairwise Dice over all cases')
    fig.savefig(os.path.join(out, 'fig1b_pairwise_dice.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('wrote fig1b_pairwise_dice.png')


def fig1c(nvd, out):
    fig, axes = plt.subplots(4, 1, figsize=(max(8, 0.32 * nvd.case.nunique() + 2), 11), sharex=True)
    cases = sorted(nvd.case.unique(), key=lambda c: [float(x) for x in c.split('.')])
    for ax, s in zip(axes, STRUCTURES):
        sub = nvd[nvd.structure == s].set_index('case').reindex(cases)
        x = np.arange(len(cases))
        ax.vlines(x, sub.doctors_min, sub.doctors_max, color=DOC_COLOUR, lw=4, alpha=0.5,
                  label='doctor-doctor range')
        ax.scatter(x, sub.doctors_median, color=DOC_COLOUR, s=12, label='doctor-doctor median')
        inside = sub.network_mean >= sub.doctors_min
        ax.scatter(x[inside], sub.network_mean[inside], marker='D', s=22, color=NET_COLOUR,
                   label='network vs doctors (mean)')
        ax.scatter(x[~inside], sub.network_mean[~inside], marker='D', s=30, facecolor='none',
                   edgecolor=NET_COLOUR, lw=1.5, label='network below the range')
        frac = inside[sub.network_mean.notna()].mean()
        ax.set_title('{} - network within or above the doctors\' range in {:.0%} of cases'.format(
            STRUCT_LABEL[s], frac), fontsize=10)
        ax.set_ylabel('Dice')
        ax.grid(axis='y', alpha=0.3)
    axes[-1].set_xticks(np.arange(len(cases)), cases, rotation=90, fontsize=7)
    axes[-1].set_xlabel('case')
    axes[0].legend(fontsize=7, ncol=4, loc='lower left')
    fig.suptitle('Issue 1 - does the network fall within the variability of the doctors?')
    save(fig, out, 'fig1c_network_within.png')


def fig1d(kap, out):
    fig, ax = plt.subplots(figsize=(6, 4))
    data = [kap[kap.structure == s].fleiss_kappa.dropna().values for s in STRUCTURES]
    ax.boxplot(data, widths=0.5, showfliers=False)
    rng = np.random.default_rng(1)
    for i, d in enumerate(data, start=1):
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(d)), d, s=10, color=DOC_COLOUR, alpha=0.7)
    ax.set_xticks(range(1, 5), [STRUCT_LABEL[s] for s in STRUCTURES])
    ax.set_ylabel("Fleiss' kappa (doctors)")
    ax.set_ylim(min(0, np.nanmin([d.min() for d in data if len(d)]) - 0.05), 1)
    ax.grid(axis='y', alpha=0.3)
    ax.set_title("Issue 1 - pixel agreement among the doctors")
    save(fig, out, 'fig1d_fleiss_kappa.png')


# ----------------------------------------------------------------- ISSUE 2
def fig2a(long, out):
    wide = long.pivot_table(index=['case', 'observer', 'measure'], columns='method',
                            values='value_mm').reset_index()
    methods = [m for m in METHOD_LABEL if m in wide]
    pairs = list(itertools.combinations(methods, 2))
    measures = [m for m in MEASURES if m in set(wide.measure)]
    fig, axes = plt.subplots(len(measures), len(pairs), figsize=(3.6 * len(pairs), 2.8 * len(measures)),
                             squeeze=False)
    for r, m in enumerate(measures):
        sub = wide[wide.measure == m]
        for c, (a, b) in enumerate(pairs):
            ax = axes[r][c]
            s = sub[[a, b, 'observer']].dropna()
            if len(s) < 2:
                ax.axis('off')
                continue
            mean, d = (s[a] + s[b]) / 2, s[a] - s[b]
            net = s.observer == NETWORK
            ax.scatter(mean[~net], d[~net], s=8, color=DOC_COLOUR, alpha=0.7)
            ax.scatter(mean[net], d[net], s=12, color=NET_COLOUR)
            bb, sd = d.mean(), d.std(ddof=1)
            for yv, ls in [(bb, '-'), (bb - 1.96 * sd, '--'), (bb + 1.96 * sd, '--')]:
                ax.axhline(yv, color='k', ls=ls, lw=0.8)
            ax.axhline(0, color='grey', lw=0.5)
            ax.set_title('{} - {}\nbias {:+.2f}, LoA [{:.2f}, {:.2f}]'.format(
                METHOD_LABEL[a], METHOD_LABEL[b], bb, bb - 1.96 * sd, bb + 1.96 * sd), fontsize=8)
            if c == 0:
                ax.set_ylabel('{}\ndifference (mm)'.format(m))
            ax.tick_params(labelsize=7)
    fig.suptitle('Issue 2 - agreement between methods (blue: doctors\' segmentations, red: network)')
    save(fig, out, 'fig2a_bland_altman.png')


def fig2b(pairs, spread, out):
    """Limits of agreement of each method pair, drawn over a band of +/- the
    typical spread between doctors: intervals inside the band mean the choice
    of method matters less than who segmented the image."""
    measures = [m for m in MEASURES if m in set(pairs.measure)]
    fig, axes = plt.subplots(1, len(measures), figsize=(3.4 * len(measures), 4.2), squeeze=False)
    for ax, m in zip(axes[0], measures):
        p = pairs[(pairs.measure == m) & pairs.sd.notna()].reset_index(drop=True)
        labels = ['{}\nvs {}'.format(METHOD_LABEL[a], METHOD_LABEL[b])
                  for a, b in zip(p.method_a, p.method_b)]
        y = np.arange(len(p))
        sp = spread[spread.measure == m]
        if len(sp):
            ref = sp.median_sd_between_observers.median()
            ax.axvspan(-ref, ref, color=DOC_COLOUR, alpha=0.15,
                       label='\u00b1 doctor spread (median SD)')
        ax.hlines(y, p.loa_low, p.loa_high, color='k', lw=1.5, label='95% limits of agreement')
        ax.scatter(p.bias, y, color='k', s=18, zorder=3, label='bias')
        ax.axvline(0, color='grey', lw=0.6)
        ax.set_yticks(y, labels, fontsize=7)
        ax.set_xlabel('difference (mm)')
        ax.set_title(m)
        ax.grid(axis='x', alpha=0.3)
    handles, labs = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labs, loc='lower center', ncol=3, fontsize=8)
    fig.suptitle('Issue 2 - method differences compared with the spread between doctors')
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(out, 'fig2b_method_vs_observers.png'), dpi=150)
    plt.close(fig)
    print('wrote fig2b_method_vs_observers.png')


def fig2c(long, method, out):
    d = long[long.method == method]
    if d.empty or NETWORK not in set(d.observer):
        print('skipped fig2c: no network values for method', method)
        return
    measures = [m for m in MEASURES if m in set(d.measure)]
    cases = sorted(d.case.unique(), key=lambda c: [float(x) for x in c.split('.')])
    x = np.arange(len(cases))
    fig, axes = plt.subplots(len(measures), 1, figsize=(max(8, 0.32 * len(cases) + 2), 2.4 * len(measures)),
                             sharex=True, squeeze=False)
    for ax, m in zip(axes[:, 0], measures):
        s = d[d.measure == m]
        docs = s[s.observer != NETWORK].groupby('case').value_mm.agg(['min', 'max', 'median']).reindex(cases)
        net = s[s.observer == NETWORK].set_index('case').value_mm.reindex(cases)
        ax.vlines(x, docs['min'], docs['max'], color=DOC_COLOUR, lw=4, alpha=0.5, label='doctors\' range')
        ax.scatter(x, docs['median'], s=10, color=DOC_COLOUR, label='doctors\' median')
        inside = (net >= docs['min']) & (net <= docs['max'])
        ax.scatter(x[inside.values], net[inside], marker='D', s=20, color=NET_COLOUR, label='network, inside')
        out_ = net.notna() & ~inside
        ax.scatter(x[out_.values], net[out_], marker='D', s=26, facecolor='none', edgecolor=NET_COLOUR,
                   lw=1.5, label='network, outside')
        frac = inside[net.notna() & docs['min'].notna()].mean()
        ax.set_title('{} - network inside the doctors\' range in {:.0%} of cases'.format(m, frac), fontsize=10)
        ax.set_ylabel('mm')
        ax.grid(axis='y', alpha=0.3)
    axes[-1, 0].set_xticks(x, cases, rotation=90, fontsize=7)
    axes[-1, 0].set_xlabel('case')
    axes[0, 0].legend(fontsize=7, ncol=4, loc='upper left')
    fig.suptitle('Issue 2 - biometry from the network\'s segmentation vs the doctors\' ({})'.format(
        METHOD_LABEL.get(method, method)))
    save(fig, out, 'fig2c_network_biometry.png')


def fig2d(cl, out):
    counts = cl.rule.value_counts()
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(counts) + 1.5))
    ax.barh(range(len(counts)), counts.values, color='#7a9cc6')
    ax.set_yticks(range(len(counts)), counts.index, fontsize=8)
    for i, v in enumerate(counts.values):
        ax.text(v, i, ' {} ({:.0%})'.format(v, v / counts.sum()), va='center', fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel('number of (case, observer) combinations')
    ax.set_title('Issue 2 - consensus axis: which outlier rule was applied')
    save(fig, out, 'fig2d_consensus_rules.png')


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--agreement', default='agreement_results_net')
    p.add_argument('--methods', default='method_comparison')
    p.add_argument('--out', default='figures')
    p.add_argument('--method', default='consensus', help='method used in fig2c')
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    cons = read(os.path.join(args.agreement, 'consensus_agreement.csv'))
    if cons is not None:
        fig1a(cons, args.out)
    pw = read(os.path.join(args.agreement, 'pairwise_dice.csv'))
    if pw is not None:
        fig1b(pw, args.out)
    nvd = read(os.path.join(args.agreement, 'network_vs_doctors.csv'))
    if nvd is not None:
        fig1c(nvd, args.out)
    kap = read(os.path.join(args.agreement, 'fleiss_kappa.csv'))
    if kap is not None:
        fig1d(kap, args.out)

    long = read(os.path.join(args.methods, 'biometry_long.csv'))
    if long is not None:
        fig2a(long, args.out)
        fig2c(long, args.method, args.out)
    pairs = read(os.path.join(args.methods, 'method_pairs.csv'))
    spread = read(os.path.join(args.methods, 'observer_spread.csv'))
    if pairs is not None and spread is not None:
        fig2b(pairs, spread, args.out)
    cl = read(os.path.join(args.methods, 'consensus_axis.csv'))
    if cl is not None and len(cl):
        fig2d(cl, args.out)
    print('Figures in', args.out)


if __name__ == '__main__':
    main()
