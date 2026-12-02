"""Render the standalone LIA project overview from frozen benchmark evidence."""

import argparse
import base64
import csv
import html
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from string import Template


ROOT = Path(__file__).resolve().parents[1]
LABELS = {'ePL_plus': 'ePL+', 'ePL_KRLS_DISCO': 'ePL-KRLS-DISCO'}


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as file:
        return list(csv.DictReader(file))


def table(headers, rows, label):
    head = ''.join(f'<th scope="col">{html.escape(text)}</th>' for text in headers)
    body = ''.join(
        f'<tr><th scope="row">{html.escape(str(item[0]))}</th>'
        + ''.join(f'<td>{html.escape(str(value))}</td>' for value in item[1:]) + '</tr>'
        for item in rows
    )
    return (f'<div class="table-wrap" tabindex="0" role="region" aria-label="{html.escape(label)}">'
            f'<table aria-label="{html.escape(label)}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>')


def encode(path):
    return base64.b64encode(path.read_bytes()).decode('ascii')


def fmt(rows, field, digits, *, percent=False):
    values = [float(row[field]) for row in rows if row[field] != '']
    if not values:
        return '—'
    if percent:
        return f'{100 * mean(values):.{digits}f}%'
    return f'{mean(values):.{digits}f}'


def regression_table(rows, dataset, title, rmse_digits):
    selected = [r for r in rows if r['task'] == 'regression' and r['dataset'] == dataset]
    means = []
    for model in dict.fromkeys(r['model'] for r in selected):
        group = [r for r in selected if r['model'] == model]
        frontier = [r['pareto_prequential'] for r in group if r['pareto_prequential']]
        means.append((
            LABELS.get(model, model), fmt(group, 'prequential', rmse_digits),
            fmt(group, 'heldout', rmse_digits), fmt(group, 'rules', 1),
            fmt(group, 'JJ_raw', 5), fmt(group, 'JJ_relative', 3),
            f"{frontier.count('True')}/{len(frontier)}" if frontier else '—',
        ))
    return table(('Model', 'Preq. RMSE', 'Probe RMSE', 'Rules', 'Raw JJ', 'Relative JJ', 'Pareto'),
                 means, title)


def render(evidence, chart, output):
    experiment_file = evidence / 'experiment.csv'
    criteria_file = evidence / 'criterion_status.csv'
    rows = read_csv(experiment_file)
    criteria = read_csv(criteria_file)
    proof = json.loads((evidence / 'validation.json').read_text(encoding='utf-8'))
    classification = []
    for dataset, label in (('clustered_stream', 'Synthetic stream'), ('shuffled_real', 'Wisconsin')):
        group = [r for r in rows if r['task'] == 'classification' and r['dataset'] == dataset]
        classification.append((
            label, fmt(group, 'prequential', 2, percent=True), fmt(group, 'heldout', 2, percent=True),
            fmt(group, 'rules', 1), fmt(group, 'JJ_raw', 5),
        ))
    criterion_rows = []
    for criterion, label in (
        ('rules.extraction_fidelity', 'Extraction fidelity'), ('rules.coverage', 'Positive-firing coverage'),
        ('rules.completeness', 'Significant firing'), ('partition.completeness', 'Projected completeness'),
        ('leite.index', 'Balanced-volume JJ'), ('temporal.expansion', 'Rule births'),
        ('evidence.external', 'External validation'),
    ):
        counter = Counter(r['status'] for r in criteria if r['criterion'] == criterion)
        criterion_rows.append((label, *(counter[status] for status in
                              ('PASS', 'FAIL', 'MEASURED', 'UNKNOWN', 'NOT_APPLICABLE'))))
    minimum = next(r['value'] for r in criteria if
                   r['criterion'] == 'rules.completeness' and r['dataset'] == 'clustered_stream'
                   and r['seed'] == '42' and r['model'] == 'eTS')
    top_jj = next(r['JJ_relative'] for r in rows if
                  r['dataset'] == 'clustered_stream' and r['seed'] == '42' and r['model'] == 'eTS')
    template = Template((ROOT / 'docs' / 'overview.template.html').read_text(encoding='utf-8'))
    output.write_text(template.substitute(
        models=len({row['model'] for row in rows}),
        runs=proof['passed'], predictions=f"{proof['prediction_checks']:,}",
        criteria_count=len({r['criterion'] for r in criteria}),
        chart=encode(chart), evidence_csv=encode(experiment_file), criteria_csv=encode(criteria_file),
        minimum=html.escape(minimum), jj=f'{float(top_jj):g}',
        synthetic=regression_table(rows, 'clustered_stream', 'Synthetic regression results', 5),
        diabetes=regression_table(rows, 'shuffled_real', 'Diabetes regression results', 2),
        classification=table(('Source', 'Preq. accuracy', 'Probe accuracy', 'Rules', 'Raw JJ'),
                             classification, 'ENFS_Uni0 classification results'),
        criteria=table(('Criterion', 'Pass', 'Fail', 'Measured', 'Unknown', 'N/A'),
                       criterion_rows, 'Criterion outcomes at the final capture'),
    ), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('chart', type=Path)
    parser.add_argument('--evidence', type=Path, default=ROOT / 'benchmark' / 'results')
    parser.add_argument('--out', type=Path, default=ROOT / 'docs' / 'index.html')
    args = parser.parse_args()
    render(args.evidence, args.chart, args.out)
