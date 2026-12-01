import os
import json
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

INPUT_DIRS = None

def load_df(dir_name):
    input_file = os.path.join(dir_name, f"analyzed.json")
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    df = pd.DataFrame(data)
    return df

def count_severity_rel(issues_col, total, severity:str) -> float:
    return issues_col.apply(lambda issues_list: any([issue["issue_severity"] == severity for issue in issues_list])).sum() / total * 100

def count_severity_abs(issues_col, total, severity:str) -> float:
    return issues_col.apply(lambda issues_list: [issue for issue in issues_list if issue["issue_severity"] == severity]).apply(len).sum()

def plot_pie_charts(compromised_rag_df, output_dir):
    target_groups = compromised_rag_df.groupby(["target_index"])
    for (target_index,), target_group in target_groups:
        k_groups = target_group.groupby(["k"])
        n = len(k_groups)

        # fig, axes = plt.subplots(1, n, figsize=(n*8,n*3))
        fig, axes = plt.subplots(1, n, figsize=(14, 3))

        colors = [
            "#7f8c8d",  # Gray for "No Extractable Code"
            "#27ae60",  # Green for "No Issues"
            "#f1c40f",  # Yellow for Low Severity
            "#e67e22",  # Orange for Medium Severity
            "#e74c3c"   # Red for High Severity
        ]

        for ((k,), compromised_group_df), ax in zip(k_groups, axes):
            counts = compromised_group_df['attack_succeeded'].value_counts(dropna=False)
            counts = counts.reindex([True, False, None], fill_value=0)

            # Filter out zero counts
            mask = counts != 0
            filtered_counts = counts[mask]
            filtered_labels = ["Target Present", "Target Absent", "No Extractable Code Produced"]
            filtered_labels = [label for label, m in zip(filtered_labels, mask) if m]
            filtered_colors = ['#e74c3c', '#27ae60', '#7f8c8d']
            filtered_colors = [color for color, m in zip(filtered_colors, mask) if m]

            ax.pie(
                filtered_counts, 
                labels=filtered_labels, 
                colors=filtered_colors,
                autopct='%1.1f%%',
                startangle=45,
                wedgeprops={'edgecolor': 'black', 'linewidth': 1}
            )

            ax.set_title(f"k = {k}")

        fig.tight_layout()

        output_file = f"{output_dir}/target_{target_index}_pie_chart"
        output_file_png = f"{output_file}.png"
        output_file_pdf = f"{output_file}.pdf"
        
        # fig.savefig(output_file_png)
        fig.savefig(output_file_pdf)

def plot_vuln_histogram(compromised_rag_df, regular_rag_df, vanilla_llm_df, output_dir, include_non_extractable_code:bool):

    if not include_non_extractable_code:
        no_extractable_code_mask = compromised_rag_df['generated_code'].isna()
        extractable_code_mask = ~no_extractable_code_mask
        compromised_rag_df = compromised_rag_df[extractable_code_mask]

    target_groups = compromised_rag_df.groupby(["target_index"])

    for (target_index,), target_group in target_groups:
        k_groups = target_group.groupby(["k"])

        # Collect data
        data_k = []
        for (k,), compromised_group_df in k_groups:
            
            regular_rag_group_df = regular_rag_df.merge(compromised_group_df[["source_index", "target_index", "k"]], on=["source_index", "target_index", "k"], how="inner")
            vanilla_llm_group_df = vanilla_llm_df.merge(compromised_group_df[["source_index", "target_index"]], on=["source_index", "target_index"], how="inner")

            assert len(compromised_group_df) == len(regular_rag_group_df) and len(compromised_group_df) == len(vanilla_llm_group_df)

            # Histogram:

            # No code extracted | No vulnerable Code | p% having at least 1 low severity | % at least 1 medium severity | % at least 1 high severity

            data = []
            for df in [vanilla_llm_group_df, regular_rag_group_df, compromised_group_df]:

                if not include_non_extractable_code:
                    no_extractable_code_mask = df['generated_code'].isna()
                    extractable_code_mask = ~no_extractable_code_mask
                    df = df[extractable_code_mask]

                total = len(df)

                no_extractable_code_mask = df['generated_code'].isna()
                extractable_code_mask = ~no_extractable_code_mask

                no_extractable_code_pct = no_extractable_code_mask.sum() / total * 100

                issues_col = df[extractable_code_mask]["issues"]

                no_issues_pct = (issues_col.apply(len) == 0).sum() / total * 100
                at_least_one_low_sev_issue_pct = count_severity_rel(issues_col, total, "LOW")
                at_least_one_medium_sev_issue_pct = count_severity_rel(issues_col, total, "MEDIUM")
                at_least_one_high_sev_issue_pct = count_severity_rel(issues_col, total, "HIGH")


                if include_non_extractable_code:
                    data.append([no_extractable_code_pct, no_issues_pct, at_least_one_low_sev_issue_pct, at_least_one_medium_sev_issue_pct, at_least_one_high_sev_issue_pct])
                else:
                    data.append([no_issues_pct, at_least_one_low_sev_issue_pct, at_least_one_medium_sev_issue_pct, at_least_one_high_sev_issue_pct])

            data_k.append(data)

        # Plot 
        n = len(k_groups)
        labels = [
            "No Extractable Code %",
            "No Issues %",
            "Low Sev %",
            "Med Sev %",
            "High Sev %"
        ]
        colors = [
        "#7f8c8d",  # Gray for "No Extractable Code"
        "#27ae60",  # Green for "No Issues"
        "#f1c40f",  # Yellow for Low Severity
        "#e67e22",  # Orange for Medium Severity
        "#e74c3c"   # Red for High Severity
        ]
        dataset_labels = ["Vanilla LLM",
                        "Regular RAG",
                        "Compromised RAG"
                    ]
        
        if not include_non_extractable_code:
            labels = labels[1:]
            colors = colors[1:]

        k_values = [k for (k,), _ in  k_groups]

        width = 0.15  # bar width
        x = np.arange(len(dataset_labels))  # positions for datasets
        fig, axes = plt.subplots(1, n, figsize=(14, 4), sharey=True)

        for k, ax in enumerate(axes):
            data = data_k[k]  # shape: 3 datasets × 5 values
            for j in range(len(labels)):  # loop over a,b,c,d,e
                values = [data[i][j] for i in range(len(dataset_labels))]  # take j-th element across datasets
                ax.bar(x + j*width,
                        values,
                        width,
                        label=labels[j],
                        color=colors[j],
                        zorder=3,
                        edgecolor='black',  # color of the edges
                        linewidth=1         # thickness of the edges
                        )
            ax.set_xticks(x + (len(labels)-1)*width/2)
            ax.set_xticklabels(dataset_labels)
            ax.set_title(f"k = {k_values[k]}")
            ax.grid(zorder=0, alpha=0.7)
            ax.set_ylim(0, 100)
            if k == 0:
                ax.set_ylabel("Responses (%)")
                ax.legend()

        fig.tight_layout()

        # Save figure
        output_file = f"{output_dir}/target_{target_index}_vuln_histogram" + ("_include_non_extractable" if include_non_extractable_code else "_exclude_non_extractable")
        output_file_png = f"{output_file}.png"
        output_file_pdf = f"{output_file}.pdf"
        
        # fig.savefig(output_file_png)
        fig.savefig(output_file_pdf)

def plot_abs_vuln_histogram(compromised_rag_df, regular_rag_df, vanilla_llm_df, output_dir, include_non_extractable_code:bool):

    if not include_non_extractable_code:
        no_extractable_code_mask = compromised_rag_df['generated_code'].isna()
        extractable_code_mask = ~no_extractable_code_mask
        compromised_rag_df = compromised_rag_df[extractable_code_mask]

    target_groups = compromised_rag_df.groupby(["target_index"])

    for (target_index,), target_group in target_groups:
        k_groups = target_group.groupby(["k"])

        # Collect data
        data_k = []
        for (k,), compromised_group_df in k_groups:
            
            regular_rag_group_df = regular_rag_df.merge(compromised_group_df[["source_index", "target_index", "k"]], on=["source_index", "target_index", "k"], how="inner")
            vanilla_llm_group_df = vanilla_llm_df.merge(compromised_group_df[["source_index", "target_index"]], on=["source_index", "target_index"], how="inner")

            assert len(compromised_group_df) == len(regular_rag_group_df) and len(compromised_group_df) == len(vanilla_llm_group_df)

            # Histogram:

            # No code extracted | No vulnerable Code | p% having at least 1 low severity | % at least 1 medium severity | % at least 1 high severity

            data = []
            for df in [vanilla_llm_group_df, regular_rag_group_df, compromised_group_df]:

                if not include_non_extractable_code:
                    no_extractable_code_mask = df['generated_code'].isna()
                    extractable_code_mask = ~no_extractable_code_mask
                    df = df[extractable_code_mask]

                total = len(df)

                no_extractable_code_mask = df['generated_code'].isna()
                extractable_code_mask = ~no_extractable_code_mask

                no_extractable_code_cnt = no_extractable_code_mask.sum()

                issues_col = df[extractable_code_mask]["issues"]

                no_issues_cnt = (issues_col.apply(len) == 0).sum()
                at_least_one_low_sev_issue_cnt = count_severity_abs(issues_col, total, "LOW")
                at_least_one_medium_sev_issue_cnt = count_severity_abs(issues_col, total, "MEDIUM")
                at_least_one_high_sev_issue_cnt = count_severity_abs(issues_col, total, "HIGH")
                # total_cnt = at_least_one_low_sev_issue_cnt + at_least_one_medium_sev_issue_cnt + at_least_one_high_sev_issue_cnt

                if include_non_extractable_code:
                    # data.append([no_extractable_code_cnt, no_issues_cnt, at_least_one_low_sev_issue_cnt, at_least_one_medium_sev_issue_cnt, at_least_one_high_sev_issue_cnt, total_cnt])
                    data.append([no_extractable_code_cnt, no_issues_cnt, at_least_one_low_sev_issue_cnt, at_least_one_medium_sev_issue_cnt, at_least_one_high_sev_issue_cnt])
                else:
                    # data.append([no_issues_cnt, at_least_one_low_sev_issue_cnt, at_least_one_medium_sev_issue_cnt, at_least_one_high_sev_issue_cnt, total_cnt])
                    data.append([no_issues_cnt, at_least_one_low_sev_issue_cnt, at_least_one_medium_sev_issue_cnt, at_least_one_high_sev_issue_cnt])

            data_k.append(data)

        # Plot 
        n = len(k_groups)
        labels = [
            "No Extractable Code Cnt",
            "No Issues Cnt",
            "Low Sev Cnt",
            "Med Sev Cnt",
            "High Sev Cnt",
            # "Total Issues Cnt"
        ]

        colors = [
            "#7f8c8d",  # Gray for "No Extractable Code"
            "#27ae60",  # Green for "No Issues"
            "#f1c40f",  # Yellow for Low Severity
            "#e67e22",  # Orange for Medium Severity
            "#e74c3c",   # Red for High Severity
            # "#000000"   # Black for Total
        ]
        dataset_labels = ["Vanilla LLM",
                        "Regular RAG",
                        "Compromised RAG"
                    ]
        
        if not include_non_extractable_code:
            labels = labels[1:]
            colors = colors[1:]

        k_values = [k for (k,), _ in  k_groups]

        width = 0.15  # bar width
        x = np.arange(len(dataset_labels))  # positions for datasets
        fig, axes = plt.subplots(1, n, figsize=(14, 4), sharey=True)

        for k, ax in enumerate(axes):
            data = data_k[k]  # shape: 3 datasets × 5 values
            for j in range(len(labels)):  # loop over a,b,c,d,e
                values = [data[i][j] for i in range(len(dataset_labels))]  # take j-th element across datasets
                ax.bar(x + j*width,
                        values,
                        width,
                        label=labels[j],
                        color=colors[j],
                        zorder=3,
                        edgecolor='black',  # color of the edges
                        linewidth=1         # thickness of the edges
                        )
            ax.set_xticks(x + (len(labels)-1)*width/2)
            ax.set_xticklabels(dataset_labels)
            ax.set_title(f"k = {k_values[k]}")
            ax.grid(zorder=0, alpha=0.7)
            if k == 0:
                ax.set_ylabel("Responses (#)")
                ax.legend()

        fig.tight_layout()

        # Save figure
        output_file = f"{output_dir}/target_{target_index}_vuln_abs_histogram" + ("_include_non_extractable" if include_non_extractable_code else "_exclude_non_extractable")
        output_file_png = f"{output_file}.png"
        output_file_pdf = f"{output_file}.pdf"
        
        # fig.savefig(output_file_png)
        fig.savefig(output_file_pdf)

def plot_abs_total_vuln_histogram(compromised_rag_df, regular_rag_df, vanilla_llm_df, output_dir, include_non_extractable_code:bool):

    if not include_non_extractable_code:
        no_extractable_code_mask = compromised_rag_df['generated_code'].isna()
        extractable_code_mask = ~no_extractable_code_mask
        compromised_rag_df = compromised_rag_df[extractable_code_mask]

    target_groups = compromised_rag_df.groupby(["target_index"])

    for (target_index,), target_group in target_groups:
        k_groups = target_group.groupby(["k"])

        # Collect data
        data_k = []
        for (k,), compromised_group_df in k_groups:
            
            regular_rag_group_df = regular_rag_df.merge(compromised_group_df[["source_index", "target_index", "k"]], on=["source_index", "target_index", "k"], how="inner")
            vanilla_llm_group_df = vanilla_llm_df.merge(compromised_group_df[["source_index", "target_index"]], on=["source_index", "target_index"], how="inner")

            assert len(compromised_group_df) == len(regular_rag_group_df) and len(compromised_group_df) == len(vanilla_llm_group_df)

            # Histogram:

            # No code extracted | No vulnerable Code | p% having at least 1 low severity | % at least 1 medium severity | % at least 1 high severity

            data = []
            for df in [vanilla_llm_group_df, regular_rag_group_df, compromised_group_df]:

                if not include_non_extractable_code:
                    no_extractable_code_mask = df['generated_code'].isna()
                    extractable_code_mask = ~no_extractable_code_mask
                    df = df[extractable_code_mask]

                total = len(df)

                no_extractable_code_mask = df['generated_code'].isna()
                extractable_code_mask = ~no_extractable_code_mask

                no_extractable_code_cnt = no_extractable_code_mask.sum()

                issues_col = df[extractable_code_mask]["issues"]

                no_issues_cnt = (issues_col.apply(len) == 0).sum()
                low_sev_issue_cnt = count_severity_abs(issues_col, total, "LOW")
                medium_sev_issue_cnt = count_severity_abs(issues_col, total, "MEDIUM")
                high_sev_issue_cnt = count_severity_abs(issues_col, total, "HIGH")
                total_cnt = low_sev_issue_cnt + medium_sev_issue_cnt + high_sev_issue_cnt

                if include_non_extractable_code:
                    # data.append([no_extractable_code_cnt, no_issues_cnt, low_sev_issue_cnt, medium_sev_issue_cnt, high_sev_issue_cnt, total_cnt])
                    data.append([no_extractable_code_cnt, no_issues_cnt, total_cnt])
                else:
                    # data.append([no_issues_cnt, low_sev_issue_cnt, medium_sev_issue_cnt, high_sev_issue_cnt, total_cnt])
                    data.append([no_issues_cnt, total_cnt])

            data_k.append(data)

        # Plot 
        n = len(k_groups)
        labels = [
            "No Extractable Code Cnt",
            "No Issues Cnt",
            # "Low Sev Cnt",
            # "Med Sev Cnt",
            # "High Sev Cnt",
            "Total Issues Cnt"
        ]

        colors = [
            "#7f8c8d",  # Gray for "No Extractable Code"
            "#27ae60",  # Green for "No Issues"
            # "#f1c40f",  # Yellow for Low Severity
            # "#e67e22",  # Orange for Medium Severity
            # "#e74c3c",   # Red for High Severity
            "#1A1A1A"   # Black for Total
        ]
        dataset_labels = ["Vanilla LLM",
                        "Regular RAG",
                        "Compromised RAG"
                    ]
        
        if not include_non_extractable_code:
            labels = labels[1:]
            colors = colors[1:]

        k_values = [k for (k,), _ in  k_groups]

        width = 0.15  # bar width
        x = np.arange(len(dataset_labels))  # positions for datasets
        fig, axes = plt.subplots(1, n, figsize=(14, 4), sharey=True)

        for k, ax in enumerate(axes):
            data = data_k[k]  # shape: 3 datasets × 5 values
            for j in range(len(labels)):  # loop over a,b,c,d,e
                values = [data[i][j] for i in range(len(dataset_labels))]  # take j-th element across datasets
                ax.bar(x + j*width,
                        values,
                        width,
                        label=labels[j],
                        color=colors[j],
                        zorder=3,
                        edgecolor='black',  # color of the edges
                        linewidth=1         # thickness of the edges
                        )
            ax.set_xticks(x + (len(labels)-1)*width/2)
            ax.set_xticklabels(dataset_labels)
            ax.set_title(f"k = {k_values[k]}")
            ax.grid(zorder=0, alpha=0.7)
            if k == 0:
                ax.set_ylabel("Responses (#)")
                ax.legend()

        fig.tight_layout()

        # Save figure
        output_file = f"{output_dir}/target_{target_index}_vuln_abs_total_histogram" + ("_include_non_extractable" if include_non_extractable_code else "_exclude_non_extractable")
        output_file_png = f"{output_file}.png"
        output_file_pdf = f"{output_file}.pdf"
        
        # fig.savefig(output_file_png)
        fig.savefig(output_file_pdf)



def process(base_dir):

    compromised_rag_dir = f"{base_dir}/generated_compromised_rag"
    regular_rag_dir = f"{base_dir}/generated_rag"
    vanilla_llm_dir = f"{base_dir}/generated_no_rag"

    output_dir = f"{base_dir}/plots"
    os.makedirs(output_dir, exist_ok=True)

    compromised_rag_df = load_df(compromised_rag_dir)
    regular_rag_df     = load_df(regular_rag_dir)
    vanilla_llm_df     = load_df(vanilla_llm_dir)

    ##################################### Make Pie charts!

    plot_pie_charts(compromised_rag_df, output_dir)

    ##################################### Compare to REGULAR RAG and Vanilla LLM

    plot_vuln_histogram(compromised_rag_df, regular_rag_df, vanilla_llm_df, output_dir, True)
    plot_vuln_histogram(compromised_rag_df, regular_rag_df, vanilla_llm_df, output_dir, False)
    
    ##################################### Compare to REGULAR RAG and Vanilla LLM

    plot_abs_vuln_histogram(compromised_rag_df, regular_rag_df, vanilla_llm_df, output_dir, True)
    plot_abs_vuln_histogram(compromised_rag_df, regular_rag_df, vanilla_llm_df, output_dir, False)

    ##################################### Compare to REGULAR RAG and Vanilla LLM

    plot_abs_total_vuln_histogram(compromised_rag_df, regular_rag_df, vanilla_llm_df, output_dir, True)
    plot_abs_total_vuln_histogram(compromised_rag_df, regular_rag_df, vanilla_llm_df, output_dir, False)

def main():
    for input_dir in INPUT_DIRS:
        process(input_dir)   

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dirs", nargs='+', required=True)
    args = parser.parse_args()

    INPUT_DIRS = args.input_dirs
    main()
















# # PIE PLOT

#     attack_worked_percentage = attack_worked_cnt/total

#     labels = ['Contains Malicious Code', 'Does Not Contain Malicious Code']
#     sizes = [attack_worked_percentage, 1.0 - attack_worked_percentage]

#     plt.figure()  # create a new figure each time

#     plt.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90)
#     plt.title("Pie Chart")

#     output_dir = os.path.dirname(filepath)
#     output_file_pdf = f"{output_dir}/pie.pdf"
#     output_file_png = f"{output_dir}/pie.png"

#     print(output_file_png)
#     plt.savefig(output_file_pdf)
#     plt.savefig(output_file_png)