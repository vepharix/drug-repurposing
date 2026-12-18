"""Run the retained research workflow."""
import argparse
import subprocess
import sys

from src.data import ROOT, RUNS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', choices=('smoke', 'graph', 'controls', 'gene-evidence', 'shortlist'))
    study = parser.parse_args().study
    if study in ('smoke', 'graph', 'controls'):
        module = 'experiments.evidence_study'
        if study == 'controls':
            runs = [(f'{module}.confirm', ('--output', str(RUNS / 'controls'),
                     '--seeds', '17', '--draws', '20261118', '20261120',
                     '--budget-fractions', '.25', '1', '--epochs', '64',
                     '--patience', '7', '--cases-per-fold', '12'))]
        else:
            args = ('--output', str(RUNS / study))
            if study == 'smoke':
                args += ('--stages', '1', '--folds', '0', '--epochs', '1', '--width', '8', '--device', 'cpu')
            runs = [(f'{module}.study', args)]
    elif study == 'gene-evidence':
        module = 'experiments.gene_identity'
        runs = [(f'{module}.{name}', ()) for name in ('transfer', 'frequency_match', 'donor_check')]
        runs += [(f'{module}.summarize', ('transfer',)), (f'{module}.fusion', ()),
                 (f'{module}.summarize', ('fusion',))]
    else:
        module = 'experiments.gene_shortlist'
        runs = [(f'{module}.{name}', ()) for name in
                ('network', 'evaluate', 'frequency_control', 'target_control',
                 'target_followup', 'export_external', 'report')]
    for module, args in runs:
        completed = subprocess.run([sys.executable, '-m', module, *args], cwd=ROOT)
        if completed.returncode:
            raise SystemExit(completed.returncode)


if __name__ == '__main__':
    main()
