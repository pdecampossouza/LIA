"""Export the frozen evidence and paper figure from a complete LIA benchmark."""

import argparse
import csv
import json
import shutil
from pathlib import Path
from statistics import mean


GAUSSIAN = ('ePL', 'ePL_plus', 'eMG', 'eTS', 'exTS')
FIXED_FILES = {
    'external_tradeoff.csv': 'experiment.csv',
    'external_capabilities.csv': 'capabilities.csv',
    'cohorts.json': 'cohorts.json',
    'validation_summary.json': 'validation.json',
    'environment.json': 'environment.json',
}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def export(source, output, preview=None):
    runs = read_json(source / 'runs.json')
    proof = read_json(source / 'validation_summary.json')
    if len(runs) != 48 or proof['passed'] != 48 or proof['cohorts_normalized'] != 6:
        raise ValueError('The release requires the complete 48-run benchmark and all six JJ cohorts.')

    output.mkdir(parents=True, exist_ok=True)
    for original, filename in FIXED_FILES.items():
        shutil.copyfile(source / original, output / filename)

    fields = ['model', 'task', 'dataset', 'seed', 'step', 'criterion', 'title', 'status', 'value', 'message']
    with (output / 'criterion_status.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            step = run['captures'][-1]['step']
            report = read_json(source / run['run_id'] / f'step_{step:03d}.json')
            for result in report['results']:
                writer.writerow({
                    **{name: run[name] for name in ('model', 'task', 'dataset', 'seed')},
                    'step': step,
                    'criterion': result['id'],
                    'title': result['title'],
                    'status': result['status'],
                    'value': result['value'],
                    'message': result['message'],
                })
    with (output / 'experiment.csv').open(newline='', encoding='utf-8') as file:
        rows = list(csv.DictReader(file))
    plot_tradeoff(rows, output / 'tradeoff.pdf', preview)


def plot_tradeoff(rows, output, preview):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    colors = ('#0072b2', '#d55e00', '#009e73', '#9d4f96', '#83640a')
    markers = ('o', 's', 'D', 'P', '^')
    figure, axes = plt.subplots(1, 2, sharey=True, figsize=(7.1, 2.85))
    panels = (('clustered_stream', '(a) Synthetic stream'), ('shuffled_real', '(b) Diabetes'))
    for axis, (dataset, title) in zip(axes, panels):
        for model, color, marker in zip(GAUSSIAN, colors, markers):
            cohort = [row for row in rows if row['model'] == model and row['dataset'] == dataset]
            x = [float(row['prequential']) for row in cohort]
            y = [float(row['JJ_relative']) for row in cohort]
            axis.scatter(x, y, marker=marker, s=22, color=color, alpha=.25, linewidths=0)
            axis.scatter(mean(x), mean(y), marker=marker, s=49, color=color,
                         edgecolors='white', linewidths=.6, label=model)
        axis.set_title(title, fontsize=9, loc='left', fontweight='semibold')
        axis.set_xlabel('Prequential RMSE', fontsize=8)
        axis.set_ylim(-.04, 1.08)
        axis.tick_params(labelsize=8, length=3)
        axis.grid(axis='y', alpha=.28, linewidth=.55)
        axis.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Relative JJ', fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, [label.replace('_plus', '+') for label in labels],
                  loc='lower center', ncol=len(labels), frameon=False, fontsize=8)
    figure.tight_layout(rect=(0, .13, 1, 1))
    figure.savefig(output, metadata={'Title': 'Prequential error and relative JJ', 'CreationDate': None})
    if preview is not None:
        figure.savefig(preview, format='png', dpi=200)
    plt.close(figure)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--preview', type=Path)
    options = parser.parse_args()
    export(options.source, options.output, options.preview)
