"""SI: Illusion 1 ablation. The shape-color interconnection on (`strategy: default`) vs removed
(`strategy: nointeraction`) at the 16 Exp. 1A outline levels.

    cd illusion_1 && uv run python ../supplementary/illusion_1/run_ablation.py

Writes data/ablation.csv: one row per strategy x level with the final-frame aftereffect flag
(after_effect_results.txt) and weighted color covariance in the shape (after_effect_cov.txt).
"""
from common import LEVELS, RUNS, classify, run_model, write_csv

STRATEGIES = ['default', 'nointeraction']

if __name__ == '__main__':
    rows = []
    for strategy in STRATEGIES:
        for cond, level, rot, size in LEVELS:
            c = classify(run_model(RUNS / 'ablation' / strategy / f'rot{rot:g}_size{size:g}', rot, size,
                                   strategy=strategy))
            rows.append(dict(strategy=strategy, condition=cond, level=level, rotation=rot, size=size,
                             flag=c['flag'], cov=c['cov']))
    write_csv('ablation.csv', rows)
