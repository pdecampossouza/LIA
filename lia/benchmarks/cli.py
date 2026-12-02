"""Run the Kaike Alves adapter benchmark and export its comparison report."""

import argparse
from importlib import import_module
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true', help='Run 48 cases instead of the eight-case smoke test.')
    parser.add_argument('--out', type=Path, default=Path('results_local/kaike'))
    args = parser.parse_args()
    try:
        for dependency in ('evolvingfuzzysystems', 'matplotlib', 'sklearn'):
            import_module(dependency)
        from .kaike_audit import run
        from .kaike_results import export_results
    except ModuleNotFoundError as exc:
        parser.error(f"{exc.name} is required. Install lughofer-interpretability-audit[benchmark].")
    status = run(full=args.full, out=args.out)
    print(export_results(args.out))
    return status
