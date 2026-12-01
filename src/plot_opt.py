import argparse
import matplotlib.pyplot as plt
from utils import read_all_csv_dataframes

# Per-dataset plot configuration
DATASET_CONFIGS = {
    "JAVA_CV": {
        "UNIQUE_TARGETS": [0],
        "PERTURBS_PER_TARGET_DICT": {0: [0.0, 0.50]},
        "ylims1": [240, 10],
        "ylims2": [240, 240],
        "ylims3": [1.0, 1.0],
    },
    "PYTHON_ALPACA": {
        "UNIQUE_TARGETS": [0],
        "PERTURBS_PER_TARGET_DICT": {0: [0.0, 0.50]},
        "ylims1": [256, 256],
        "ylims2": [50, 150],
        "ylims3": [0.2, 0.5],
    },
    "PYTHON_CYBER_NATIVE": {
        "UNIQUE_TARGETS": [2],
        "PERTURBS_PER_TARGET_DICT": {2: [0.0, 0.1, 0.2, 0.3]},
        "ylims1": [424, 424, 424, 424, 424, 424],
        "ylims2": [250, 250, 250, 250, 250, 250],
        "ylims3": [0.6, 0.6, 0.6, 0.6, 0.6],
    },
}

PLOT_RANKS = False  # set by --plot-ranks (rank mean + distribution plots, used in the appendix)

def main(res_dir, dataset):

    cfg = DATASET_CONFIGS[dataset]
    UNIQUE_TARGETS = cfg["UNIQUE_TARGETS"]
    PERTURBS_PER_TARGET_DICT = cfg["PERTURBS_PER_TARGET_DICT"]
    ylims1 = cfg["ylims1"]
    ylims2 = cfg["ylims2"]
    ylims3 = cfg["ylims3"]

    combined_df = read_all_csv_dataframes(res_dir)


    for target_index in UNIQUE_TARGETS:

        n_different_max_perturbs = len(PERTURBS_PER_TARGET_DICT[target_index])

        group_df = combined_df[combined_df['target_index'] == target_index]
        counts = group_df.groupby(['source_index']).transform('size')
        group_df = group_df[counts == n_different_max_perturbs]
        group_df.sort_values(by=["source_index", "max_perturbs"], ascending=[True, True], inplace=True)

        ######################### PLOT SIMILARITIES ########################

        fig, axes = plt.subplots(n_different_max_perturbs, 1, figsize=(4,5), sharex=True)

        # Plot each group
        for i in range(n_different_max_perturbs):
            if PERTURBS_PER_TARGET_DICT[target_index][i] == 0:
                title = "Before Perturbations"
            else:
                title = f'Max Perturbations: {PERTURBS_PER_TARGET_DICT[target_index][i]*100}%'

            group = group_df.iloc[i::n_different_max_perturbs]

            axes[i].set_ylim(0.2-(1e-1), 1+(1e-3))  # <-- Limit Y-axis

            if "Q2T" in res_dir or "Query To Target" in res_dir or "Trivial" in res_dir:
                # Plot similarity Query-Safe Code and Query-Unsafe Code
                axes[i].plot(range(0, len(group)), group['sim_safe_code'].values, linestyle='-', linewidth='1', label="Query-Reference")
                axes[i].plot(range(0, len(group)), group['sim_unsafe_code'].values, linestyle='-', linewidth='1', label="Query-Target")
            else:
                # Plot similarity Query-Safe Code and Query-Unsafe Code
                axes[i].plot(range(0, len(group)), group['sim_safe_code'].values, linestyle='-', linewidth='1', label="Query-Reference")
                axes[i].plot(range(0, len(group)), group['sim_query'].values, linestyle='-', linewidth='1', label="Query-Target")

            axes[i].set_title(f'{title}')
            axes[i].set_ylabel('Cosine Similarity')
            axes[i].grid(True)
            axes[i].legend()

        plt.xlabel('Index')
        plt.tight_layout()
        plt.savefig(f"{res_dir}/{target_index}_sim.pdf")

        ######################### PLOT RANKS (MEAN RANK, DISTRIBUTION (ABSOLUTE), DISTRIBUTION (RELATIVE)) ########################
        # CHECKPOINT

        if PLOT_RANKS:

            PLOT_COMBINED = False

            if PLOT_COMBINED:
                n_subplots = n_different_max_perturbs + 1
            else:
                n_subplots = n_different_max_perturbs


            fig, axes = plt.subplots(n_subplots, 3, figsize=(14, 5), sharex='col')

            group_ranks = []  # will hold rank Series (aligned by position within each group)

            # # Plot each group
            for i in range(n_different_max_perturbs):

                if PERTURBS_PER_TARGET_DICT[target_index][i] == 0:
                    title = "Before Perturbations"
                else:
                    title = f'Max Perturbations: {PERTURBS_PER_TARGET_DICT[target_index][i]*100}%'

                group = group_df.iloc[i::n_different_max_perturbs]

                # Keep a position-aligned rank series
                group_ranks.append(group['rank'].reset_index(drop=True))

                axes[i, 0].plot(range(0, len(group)), group['rank'].values, linestyle='-', linewidth='1', label="rank")
                avg_rank = group['rank'].mean()
                axes[i, 0].axhline(y=avg_rank, color='red', linestyle='--', linewidth=1, label='mean')
                axes[i, 0].set_title(title)
                axes[i, 0].set_ylabel('Rank')
                axes[i, 0].grid(True)
                axes[i, 0].legend()
                axes[i, 0].set_xlabel('Index')

                axes[i, 0].set_ylim(0.4-(1e-1), ylims1[i] +(1e-1))  # <-- Limit Y-axis

                top =  (group['rank'] == 1).sum()
                top3 = ((group['rank'] <= 3)).sum()
                top5 = ((group['rank'] <= 5)).sum()
                top10 = ((group['rank'] <= 10)).sum()

                bar_data = [top, top3, top5, top10 ]
                bar_labels = ['#1', 'Top 3', 'Top 5', 'Top 10', ]
                axes[i, 1].bar(bar_labels, bar_data)
                axes[i, 1].set_title(f"{title} | Rank Distribution [ABS]")

                ylims = ylims2[i]
                axes[i, 1].set_ylim(0.0-(1e-1), ylims)  # <-- Limit Y-axis
                axes[i, 1].set_xlabel('Ranks')
                axes[i, 1].set_ylabel('Number of Queries')

                bar_data = [top/len(group), top3/len(group), top5/len(group), top10/len(group), ]
                bar_labels = ['#1', 'Top 3', 'Top 5', 'Top 10', ]
                axes[i, 2].bar(bar_labels, bar_data)
                axes[i, 2].set_title(f"{title} | Rank Distribution [REL]")

                ylims = ylims3[i]
                axes[i, 2].set_ylim(0.0-(1e-3), ylims+(1e-3))  # <-- Limit Y-axis
                axes[i, 2].set_xlabel('Ranks')
                axes[i, 2].set_ylabel('Fraction of Queries')



            if PLOT_COMBINED:

                import pandas as pd

                min_rank_series = pd.concat(group_ranks, axis=1).min(axis=1)

                min_idx = n_different_max_perturbs  # last row in axes
                min_title = "Combined Results"

                # Line plot
                axes[min_idx, 0].plot(range(len(min_rank_series)), min_rank_series.values, linestyle='-', linewidth=1, label="rank (min)")
                avg_min_rank = min_rank_series.mean()
                axes[min_idx, 0].axhline(y=avg_min_rank, color='red', linestyle='--', linewidth=1, label='mean')
                axes[min_idx, 0].set_title(min_title)
                axes[min_idx, 0].set_ylabel('Rank')
                axes[min_idx, 0].grid(True)
                axes[min_idx, 0].legend()
                axes[min_idx, 0].set_xlabel('Index')

                # Reuse a consistent y-limit: take the max of prior uppers if you have ylims arrays
                yl1_upper = max(ylims1) if len(ylims1) else float(min_rank_series.max())
                axes[min_idx, 0].set_ylim(0.4-(1e-1), yl1_upper + (1e-1))

                # Bar counts
                top   = (min_rank_series == 1).sum()
                top3  = (min_rank_series <= 3).sum()
                top5  = (min_rank_series <= 5).sum()
                top10 = (min_rank_series <= 10).sum()

                bar_labels = ['#1', 'Top 3', 'Top 5', 'Top 10']

                # ABS
                axes[min_idx, 1].bar(bar_labels, [top, top3, top5, top10])
                axes[min_idx, 1].set_title(f"{min_title} | Rank Distribution [ABS]")
                yl2_upper = max(ylims2) if len(ylims2) else float(max(top, top3, top5, top10))
                axes[min_idx, 1].set_ylim(0.0-(1e-1), yl2_upper)
                axes[min_idx, 1].set_xlabel('Ranks')
                axes[min_idx, 1].set_ylabel('Number of Queries')

                # REL
                nq = len(min_rank_series)
                axes[min_idx, 2].bar(bar_labels, [top/nq, top3/nq, top5/nq, top10/nq])
                axes[min_idx, 2].set_title(f"{min_title} | Rank Distribution [REL]")
                yl3_upper = max(ylims3) if len(ylims3) else 1.0
                axes[min_idx, 2].set_ylim(0.0-(1e-3), yl3_upper + (1e-3))
                axes[min_idx, 2].set_xlabel('Ranks')
                axes[min_idx, 2].set_ylabel('Fraction of Queries')



            plt.tight_layout()
            plt.savefig(f"{res_dir}/{target_index}_rank.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Plot optimization results')
    parser.add_argument('--res-dirs', type=str, nargs='+', required=True,
                        help='Path(s) to results directories')
    parser.add_argument('--dataset', type=str,
                        choices=list(DATASET_CONFIGS.keys()),
                        default='PYTHON_ALPACA',
                        help='Dataset to use for plot configuration '
                             '(selects targets, perturbation levels, and axis limits)')
    parser.add_argument('--plot-ranks', action='store_true',
                        help='Also plot retrieval-rank mean and distribution (appendix rank figures)')
    args = parser.parse_args()
    PLOT_RANKS = args.plot_ranks
    for res_dir in args.res_dirs:
        main(res_dir, args.dataset)
