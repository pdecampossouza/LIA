"""Export an offline comparison report from completed Kaike benchmark runs."""

import argparse
import base64
import csv
import html
import io
import json
from pathlib import Path
from statistics import mean

from .kaike_audit import GAUSSIAN_COHORT


DATASETS = {
    'clustered_stream': 'Fluxo sintético',
    'shuffled_real': 'Dados reais embaralhados',
}
ARCHITECTURES = {
    'ENFS_Uni0': 'Gaussianas por atributo, média ponderada e escores de classe',
    'ePL': 'Gaussianas diagonais, largura global e consequente afim',
    'ePL_plus': 'Gaussianas diagonais, larguras locais e consequente afim',
    'eMG': 'Gaussiana multivariada, covariância completa e consequente afim',
    'exTS': 'Gaussianas diagonais, raio por regra e consequente afim',
    'eTS': 'Gaussianas diagonais e consequente afim',
    'Simpl_eTS': 'Produto de pertinências Cauchy e consequente afim',
    'ePL_KRLS_DISCO': 'Roteamento por distância/correlação e consequente KRLS',
}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def comparison_rows(runs, cohorts):
    normalized = {
        row['model']: (row['relative'], cohort['denominator'])
        for cohort in cohorts
        for row in cohort.get('rows', ())
    }
    rows = []
    for run in runs:
        regression = run['task'] == 'regression'
        cohort_id = (
            f"{run['dataset']}-regression-seed{run['seed']}-final-gaussian"
            if regression and run['model'] in GAUSSIAN_COHORT else None
        )
        relative, denominator = normalized.get(run.get('run_id'), (None, None))
        rows.append({
            'dataset': run['dataset'],
            'task': run['task'],
            'seed': run['seed'],
            'model': run['model'],
            'status': run['status'],
            'metric': run.get('prequential_metric'),
            'prequential': run.get('prequential_value'),
            'heldout': run.get('heldout_value'),
            'rules': run.get('final_rules'),
            'JJ_raw': run.get('final_jj'),
            'JJ_status': run['final_jj_status'],
            'JJ_relative': relative,
            'JJ_denominator': denominator,
            'JJ_cohort': cohort_id,
            'pareto_prequential': None,
            'error': run.get('error'),
        })
    for cohort in cohorts:
        if cohort['denominator'] is None:
            continue
        members = [r for r in rows if r['JJ_cohort'] == cohort['cohort_id']]
        for row in members:
            if row['JJ_relative'] is None:
                continue
            row['pareto_prequential'] = not any(
                other['prequential'] <= row['prequential']
                and other['JJ_raw'] >= row['JJ_raw']
                and (other['prequential'] < row['prequential'] or other['JJ_raw'] > row['JJ_raw'])
                for other in members if other['JJ_relative'] is not None
            )
    return rows


def capability_rows(directory, runs):
    rows = []
    for run in runs:
        if run['status'] != 'PASS':
            continue
        step = run['captures'][-1]['step']
        path = directory / run['run_id'] / f'compat_step_{step:03d}.json'
        for capability in read_json(path)['capabilities']:
            rows.append({
                'dataset': run['dataset'], 'seed': run['seed'], 'model': run['model'],
                'step': step, **capability,
            })
    return rows


def fmt(value, digits=4):
    return '—' if value is None else f'{value:.{digits}f}'.replace('.', ',')


def average(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    return mean(values) if values else None


def table(headers, rows, caption=None):
    def esc(value):
        return html.escape(str(value))

    caption_tag = f'<caption>{esc(caption)}</caption>' if caption else ''
    head = ''.join(f'<th scope="col">{esc(v)}</th>' for v in headers)
    body = ''.join(
        f'<tr><th scope="row">{esc(row[0])}</th>'
        + ''.join(f'<td>{esc(v)}</td>' for v in row[1:]) + '</tr>'
        for row in rows
    )
    return (f'<div class="scroll"><table>{caption_tag}<thead><tr>{head}</tr></thead>'
            f'<tbody>{body}</tbody></table></div>')


def plot_tradeoff(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    available = [r for r in rows if r['JJ_relative'] is not None]
    if not available:
        return ''
    datasets = [dataset for dataset in DATASETS if any(r['dataset'] == dataset for r in available)]
    colors = ('#21735c', '#a65410', '#435db1', '#843793', '#bd3054')
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.4 * len(datasets), 4.0), squeeze=False)
    markers = dict(zip(GAUSSIAN_COHORT, ('o', 's', 'D', 'P', '^')))
    for ax, dataset in zip(axes[0], datasets):
        ax.set_title('Sintético' if dataset == 'clustered_stream' else 'Diabetes', loc='left', fontweight='bold')
        for name, color in zip(GAUSSIAN_COHORT, colors):
            group = [r for r in available if r['dataset'] == dataset and r['model'] == name]
            if group:
                ax.scatter([r['prequential'] for r in group], [r['JJ_relative'] for r in group],
                           alpha=.27, s=28, color=color, marker=markers[name])
                ax.scatter(average(group, 'prequential'), average(group, 'JJ_relative'),
                           color=color, marker=markers[name], s=68, edgecolors='white', linewidths=.7, label=name)
        ax.set_xlabel('RMSE prequential')
        ax.set_ylabel('JJ relativo')
        ax.set_ylim(-.03, 1.07)
        ax.grid(axis='y', alpha=.25)
        ax.spines[['top', 'right']].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncols=len(labels), frameon=False)
    fig.tight_layout(rect=(0, .08, 1, 1))
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    src = base64.b64encode(buffer.getvalue()).decode('ascii')
    return (
        f'<figure><img src="data:image/png;base64,{src}" '
        'alt="RMSE prequential e JJ relativo para os cinco regressores gaussianos nos dois conjuntos">'
        '<figcaption>Os pontos claros representam as sementes. Os marcadores maiores mostram as médias. '
        'O RMSE é expresso na unidade de cada conjunto.</figcaption></figure>'
    )


def render_report(rows, capabilities, summary):
    regression = []
    classification = []
    for dataset, label in DATASETS.items():
        dataset_rows = [r for r in rows if r['dataset'] == dataset]
        if not dataset_rows:
            continue
        reg = []
        for name in ARCHITECTURES:
            group = [r for r in dataset_rows if r['task'] == 'regression' and r['model'] == name]
            if not group:
                continue
            frontier = [r['pareto_prequential'] for r in group if r['pareto_prequential'] is not None]
            reg.append((
                name, fmt(average(group, 'prequential')), fmt(average(group, 'heldout')),
                fmt(average(group, 'rules'), 1), fmt(average(group, 'JJ_raw'), 6),
                fmt(average(group, 'JJ_relative'), 3),
                f'{sum(frontier)}/{len(frontier)}' if frontier else '—',
                f"{sum(r['status'] == 'PASS' for r in group)}/{len(group)}",
            ))
        regression.append(table(
            ('Modelo', 'RMSE prequential', 'RMSE referência', 'Regras', 'JJ bruto', 'JJ relativo',
             'Fronteira', 'Execuções válidas'),
            reg, label if dataset == 'clustered_stream' else 'Diabetes',
        ))
        group = [r for r in dataset_rows if r['task'] == 'classification' and r['model'] == 'ENFS_Uni0']
        if group:
            classification.append((
                label if dataset == 'clustered_stream' else 'Wisconsin Diagnostic Breast Cancer',
                fmt(average(group, 'prequential')), fmt(average(group, 'heldout')),
                fmt(average(group, 'rules'), 1), fmt(average(group, 'JJ_raw'), 6),
                f"{sum(r['status'] == 'PASS' for r in group)}/{len(group)}",
            ))
    classifier_table = table(('Conjunto', 'Acurácia prequential', 'Acurácia referência', 'Regras',
                              'JJ bruto', 'Execuções válidas'), classification)
    capability_table = []
    for name, architecture in ARCHITECTURES.items():
        model_caps = [r for r in capabilities if r['model'] == name]
        geometric = [r for r in model_caps if r['name'] == 'leite_geometry']
        measured = bool(geometric) and all(r['state'] == 'AVAILABLE' for r in geometric)
        gap = next((r['action'] for r in geometric if r['action']), '')
        if name == 'Simpl_eTS' and gap:
            gap = 'Definir um contorno Cauchy finito e validar uma convenção comum de volume.'
        if name == 'ePL_KRLS_DISCO' and gap:
            gap = 'Delimitar as regiões efetivas de decisão e validar os volumes. Expor a representação KRLS para auditar o consequente.'
        capability_table.append((
            name, architecture,
            'Verificada' if model_caps else 'Sem verificação',
            'Sim' if model_caps else '—',
            'Elipsoide de 2σ' if measured else '—',
            gap or ('—' if model_caps else 'Consultar os erros de execução.'),
        ))
    compatibility = table(('Modelo', 'Inferência inspecionada', 'Fidelidade em pontos de referência',
                           'Inventário local', 'Geometria para JJ', 'Evidência a acrescentar'), capability_table)
    detail_rows = [
        (r['model'], DATASETS[r['dataset']], r['task'], r['seed'], r['metric'] or '—',
         fmt(r['prequential']), fmt(r['heldout']), r['rules'] if r['rules'] is not None else '—',
         fmt(r['JJ_raw'], 6), fmt(r['JJ_denominator'], 6), fmt(r['JJ_relative'], 4),
         r['JJ_status'], r['error'] or '—')
        for r in rows
    ]
    details = table(('Modelo', 'Conjunto', 'Tarefa', 'Semente', 'Métrica', 'Prequential',
                     'Referência', 'Regras', 'JJ bruto', 'Máximo JJ', 'JJ relativo', 'Estado JJ', 'Erro'), detail_rows)
    def count(key):
        return f"{summary[key]:,}".replace(',', '.')

    return f"""<!doctype html>
<html lang="pt-BR"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>LIA · Auditoria dos modelos de Kaike Alves</title>
<style>
body{{font:16px/1.6 system-ui,sans-serif;background:#f7f8fb;color:#1a2535;margin:0}}
main{{max-width:1180px;margin:auto;padding:3rem clamp(1rem,4vw,3rem)}}
h1,h2{{line-height:1.18;color:#283458}} h1{{margin-top:0;font-size:clamp(2rem,4vw,3rem)}}
h2{{margin:2.4rem 0 .7rem}} p{{max-width:49rem}} a{{color:#304a85}}
.summary{{padding:.1rem 1rem;background:#edf0f9;border-inline-start:4px solid #5366a2}}
.scroll{{overflow:auto;margin:1.15rem 0 1.8rem}}
table{{border-collapse:collapse;width:100%;background:#fff;font-variant-numeric:tabular-nums}}
caption{{text-align:left;font-weight:650;padding-bottom:.4rem}}
th,td{{padding:.65rem .7rem;border-bottom:1px solid #dfe4ed;text-align:left;vertical-align:top}}
thead{{background:#ebeff9}} tbody th{{white-space:nowrap}} tr:nth-child(even){{background:#fafbfe}}
figure{{margin:1rem 0;background:#fff;padding:.8rem;border:1px solid #dfe4ed}}
img{{display:block;width:100%;height:auto}} figcaption{{font-size:.92em;color:#435167}}
summary{{cursor:pointer;font-weight:650}}
</style><main>
<h1>Auditoria dos modelos de Kaike Alves</h1>
<div class="summary"><p><strong>{count('passed')} de {count('runs')} execuções válidas.</strong>
{count('online_updates')} atualizações incrementais e {count('captures')} capturas.
O LIA conferiu {count('prediction_checks')} previsões, {count('fuzzy_firing_checks')} valores de ativação
e {count('routing_compatibility_checks')} valores de compatibilidade de roteamento.</p></div>
<h2>RMSE e JJ dos regressores</h2>
<p>As tabelas mostram as médias nas sementes executadas. O JJ bruto segue a equação publicada.
Em cada conjunto e semente, o JJ relativo divide o valor bruto pelo máximo dos cinco regressores gaussianos.
O valor 1 indica o maior JJ daquele grupo. A coluna Fronteira conta as sementes em que
nenhum outro modelo do grupo teve RMSE prequential menor ou igual e JJ maior ou igual, com pelo menos uma vantagem estrita.</p>
{plot_tradeoff(rows)}
{''.join(regression)}
<h2>Acurácia e JJ do ENFS_Uni0</h2>
<p>O protocolo incluiu um classificador. O JJ bruto usa um elipsoide de 2σ para a geometria antecedente
e a acurácia vem das classes previstas pelo modelo.</p>
{classifier_table}
<h2>Compatibilidade e evidência disponível</h2>
{compatibility}
<p>Os identificadores do adaptador valem em cada captura. Para auditar a evolução de uma regra,
o modelo pode fornecer IDs persistentes e eventos de criação, fusão, divisão e remoção.
A interpretação linguística de conjuntos compartilhados exige IDs e rótulos desses conjuntos.
A validação externa exige evidência de especialistas, documentos ou conhecimento prévio.</p>
<h2>Protocolo e resultados por semente</h2>
<p>Cada execução usou 120 amostras de treinamento e teste prequential, incluindo aquecimento,
e 45 pontos fixos de referência. Os conjuntos reais têm duas variáveis e ordem embaralhada.
Os regressores usaram a correção em memória da IEFS 0.3.0a2 para o upstream 0.1.5.
No ePL_plus, essa correção habilita a atualização com uma única amostra.
Os resultados descrevem este protocolo de integração e as configurações testadas.</p>
<details><summary>Ver execuções individuais</summary>{details}</details>
<p>Fontes do índice e da implementação.
<a href="https://doi.org/10.1109/FUZZ-IEEE60900.2024.10611937">Leite et al. (2024)</a> ·
<a href="https://pypi.org/project/evolvingfuzzysystems/0.1.5/">evolvingfuzzysystems 0.1.5</a></p>
</main></html>
"""


def export_results(directory):
    runs = read_json(directory / 'runs.json')
    summary = read_json(directory / 'validation_summary.json')
    rows = comparison_rows(runs, read_json(directory / 'cohorts.json'))
    capabilities = capability_rows(directory, runs)
    write_csv(directory / 'external_tradeoff.csv', rows)
    write_csv(directory / 'external_capabilities.csv', capabilities)
    report = directory / 'external_runtime.html'
    report.write_text(render_report(rows, capabilities, summary), encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    print(export_results(parser.parse_args().directory))


if __name__ == '__main__':
    main()
