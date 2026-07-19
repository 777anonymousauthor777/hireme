from typing import Tuple, Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.ticker import MultipleLocator, MaxNLocator
from sklearn.metrics import confusion_matrix
from upsetplot import UpSet, from_memberships


def _save_plot(path: str, extension: List[str]):
    if "png" in extension:
        plt.savefig(f"{path}.png", dpi=500, bbox_inches="tight")
    if "svg" in extension:
        plt.savefig(f"{path}.svg", format="svg", bbox_inches="tight")
    return


def plot_confusion_matrix(ground_truth: pd.Series, predictions: pd.Series, labels: list, path: str, **kwargs) -> None:
    # Compute confusion matrix
    cm = confusion_matrix(ground_truth, predictions, labels=labels)

    fontsize = kwargs.get("fontsize", 27)
    figsize = eval(kwargs.get("figsize", "(10, 10)"))
    labelpad = kwargs.get("labelpad", 15)
    cmap = kwargs.get("cmap", "Greens")
    extension = kwargs.get("extension", ["png", "svg"])
    title = kwargs.get("title")

    # Plot with seaborn
    plt.figure(figsize=figsize)
    ax = sns.heatmap(
        cm, annot=True, fmt="d", cmap=cmap, xticklabels=labels, yticklabels=labels, annot_kws={"size": fontsize}
    )

    plt.xticks(fontsize=fontsize)
    plt.yticks(fontsize=fontsize)

    # Increase tick label size for colorbar
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=fontsize)

    plt.xlabel("Predicted Label", fontsize=fontsize, labelpad=labelpad)
    plt.ylabel("True Label", fontsize=fontsize, labelpad=labelpad)

    if title:
        plt.title(title, fontsize=fontsize)

    # Save plot to file
    _save_plot(path=path, extension=extension)
    plt.close()

    return


def plot_barchart(series: pd.Series, path: str, **kwargs) -> None:
    fontsize = kwargs.get("fontsize", 27)
    figsize = eval(kwargs.get("figsize", "(15, 10)"))
    labelpad = kwargs.get("labelpad", 15)
    color = kwargs.get("color", "orange")
    extension = kwargs.get("extension", ["png", "svg"])
    title = kwargs.get("title")

    plt.figure(figsize=figsize)
    # Rotate x-axis labels
    new_labels = [label.replace(" ", "\n") for label in series.index]
    bars = plt.bar(new_labels, series.values, color=color)

    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, yval + 0.1, yval, ha="center", va="bottom", fontsize=fontsize)

    # Increase the y-axis upper limit by 10% to add white space
    max_height = series.max()
    plt.ylim(0, max_height * 1.2)

    # Set y-axis to show integers only and step every 5 units
    ax = plt.gca()
    ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.yaxis.set_major_formatter("{:.0f}".format)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))

    # Increase tick label font sizes
    plt.xticks(fontsize=fontsize)
    plt.yticks(fontsize=fontsize)

    # Labels and title
    # plt.xlabel("Error Type", fontsize=fontsize, labelpad=labelpad)
    plt.ylabel("Frequency", fontsize=fontsize, labelpad=labelpad)

    if title:
        plt.title(title, fontsize=fontsize)

    # plt.tight_layout()

    _save_plot(path=path, extension=extension)
    plt.close()

    return


def plot_upset(combo_data: Dict[Tuple, int], path: str, combo_colors: Dict[Tuple, str], **kwargs) -> None:
    """
    Creating an UpSet plot to visualize the frequency of the combinations considered.
    Params:
    - combo_date: dict: combinations (combo) and related values to plot.
        Example:
            {
                ('GPT', 'GEMMA', 'LLAMA', 'MIXTRAL', 'QWEN'): 85,
                ('GEMMA', 'LLAMA', 'QWEN'): 90
            }
    - path: output path, filename and extension included:
        Example: "/OUTPUT_FOLDER/my_plot.png"
    - combo_colors: dict: combo and related bar-color to customize. If combo not mentioned, default color is assigned.
        Example:
            {
                ('GPT', 'GEMMA', 'LLAMA', 'MIXTRAL', 'QWEN'): "red",
                ('GEMMA', 'LLAMA', 'QWEN'): "blue"
            }
    Return: None
    """

    element_size = kwargs.get("element_size", 26)
    fontsize = kwargs.get("fontsize", 12)
    figsize = eval(kwargs.get("figsize", "(15, 10)"))
    labelpad = kwargs.get("labelpad", 15)
    facecolor = kwargs.get("facecolor", "orange")
    other_dots_color = kwargs.get("other_dots_color", "grey")
    extension = kwargs.get("extension", ["png", "svg"])
    title = kwargs.get("title")

    # -- #

    combo_colors = {tuple(sorted(k)): v for k, v in combo_colors.items()}

    # Convert to DataFrame for upsetplot
    memberships = list(combo_data.keys())
    values = list(combo_data.values())

    # Create the special Series format expected by upsetplot
    data = from_memberships(memberships, data=values)

    # Create and customize the UpSet plot
    upset = UpSet(
        data.copy(),
        # show_counts='%d',
        sort_by="cardinality",
        element_size=element_size,  # parameter for fontsize (the lower the value, the larger the fontsize)
        with_lines=True,
        intersection_plot_elements=10,
        facecolor=facecolor,
        shading_color="#F2F0EF",  # off-white (i.e. light grey)
        other_dots_color=other_dots_color,
        show_counts=True,
        totals_plot_elements=0,
    )

    # change color of the bars
    mapped_names = [
        tuple(sorted(name for name, flag in zip(upset.intersections.index.names, bool_tuple) if flag))
        for bool_tuple in upset.intersections.index
    ]
    upset.subset_styles = [{"facecolor": combo_colors.get(combo, facecolor)} for combo in mapped_names]

    # Plot
    # (20, 8.5) is the landscape figure size. Useless, uses auto-ratio and cannot be changed
    plot = upset.plot(fig=plt.figure(figsize=figsize))

    # Modify y-axis label and range
    plot["intersections"].set_ylabel("Accuracy", fontsize=fontsize, labelpad=labelpad)
    plot["intersections"].set_ylim(50, 100)

    # Modify x-axis colors
    # upset.style_categories(categories="MIXTRAL", shading_edgecolor="red")

    # add title
    if title:
        plt.suptitle(title, fontsize=fontsize)

    _save_plot(path=path, extension=extension)
    plt.close()

    return
