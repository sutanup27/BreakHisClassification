"""Readable saved-result companion figure; preserves the frozen M5 report outputs."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from tools.run_m5 import OUT, read, require, save, e, now
    from tools.organize_experiments import write_text
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    require(6)
    rows = read('summary.json')['rows']
    fig, axes = plt.subplots(3, 2, figsize=(15, 14),
                             gridspec_kw={'width_ratios': [1, 1.25]}, layout='constrained')
    for (plot, table_ax), family in zip(axes, ('resnet18', 'vgg', 'mobilenet_v3_small')):
        selected = [r for r in rows if r['model'] == family]
        for category, marker, color in [('Other frozen models', 'o', 'steelblue'),
                                         ('Dense', 'X', 'black'), ('Proposed D', '^', 'crimson')]:
            points = [r for r in selected if
                      ('Dense' if r['method'] == 'dense' else 'Proposed D' if r['method'] == 'D'
                       else 'Other frozen models') == category]
            if points:
                plot.scatter([r['cpu_ms'] for r in points],
                             [r['image_accuracy_percent'] for r in points],
                             marker=marker, c=color, s=65, label=category, alpha=.85)
        plot.set_title(family)
        plot.set_xlabel('CPU latency: median of three session medians (ms)')
        plot.set_ylabel('Test image accuracy (%)')
        plot.grid(alpha=.2)
        plot.legend(fontsize=8, loc='best')
        table_ax.axis('off')
        table = table_ax.table(
            cellText=[[r['method'], str(r['seed']), f"{r['image_accuracy_percent']:.2f}",
                       f"{r['cpu_ms']:.2f}"] for r in selected],
            colLabels=['Frozen method', 'Seed', 'Accuracy (%)', 'CPU (ms)'],
            colWidths=[.43, .13, .23, .21], cellLoc='left', loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.55)
        for (row, col), cell in table.get_celld().items():
            cell.set_edgecolor('#dddddd')
            if row == 0:
                cell.set_facecolor('#e8edf3')
                cell.set_text_props(weight='bold')
        table_ax.set_title('Exact values; overlapping points remain visible in this table', fontsize=10)
    fig.suptitle('Frozen M5 final evaluation — all 22 models, no test-driven selection', fontsize=15)
    name = 'figures/test_accuracy_latency_readable.png'
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)
    save('verification/readable_figures.json', dict(
        status='verified', at=now(), source_summary_sha256=e.digest(OUT/'summary.json'),
        generator_sha256=e.digest(Path(__file__)), saved_data_only=True,
        outputs={name: e.digest(OUT/name)}))
    doc = ROOT/'docs/research/M5_RESULTS_REVIEW.md'
    content = doc.read_text(encoding='utf-8').replace(
        'figures/test_accuracy_latency.png)', 'figures/test_accuracy_latency_readable.png)')
    write_text(doc, content)
    print('Readable M5 figure generated from all 22 frozen results; original verified figure preserved')


if __name__ == '__main__':
    main()
