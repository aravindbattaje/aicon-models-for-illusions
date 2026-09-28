"""SI: settings of Fig. 3b rows 3 and 4 (main text), as run configs of the model:

    row 3 (8-pointed, multi-colored):  illusion_1/run_configs/fig3b_row3_default.ini
                                        shape_process_noise 0.5, color_process_noise_gain 0.03
    row 4 (8-pointed, single-colored): illusion_1/run_configs/fig3b_row4_default.ini
                                        shape_process_noise 0.5
Everything else is at its default. Each config is a plain model run:

    cd illusion_1 && uv run python main.py -c run_configs/fig3b_row3_default.ini

This script runs both configs (and original_default.ini for comparison) without plots and checks
the SHA-256 of after_effect_cov.txt against the values recorded when the SI was written.

    cd illusion_1 && uv run python ../supplementary/illusion_1/run_fig3b_rows.py
"""
import configparser
import hashlib
import pathlib
import subprocess
import sys

ILL1 = pathlib.Path(__file__).resolve().parents[2] / 'illusion_1'
EXPECTED_SHA256_PREFIX = {
    'fig3b_row3_default': 'a9baaf19fad23806',
    'fig3b_row4_default': '4f683c2925012238',
    'original_default': '56fd5542c0e7c6f8',
}

if __name__ == '__main__':
    ok = True
    for name, expected in EXPECTED_SHA256_PREFIX.items():
        ini = ILL1 / 'run_configs' / f'{name}.ini'
        subprocess.run([sys.executable, 'main.py', '-c', str(ini), '-n', '-x'], cwd=ILL1, check=True,
                       capture_output=True)
        cfg = configparser.ConfigParser(interpolation=configparser.ExtendedInterpolation())
        cfg.read(ini)
        run = ILL1 / cfg['ExecParameters']['run_name']
        digest = hashlib.sha256((run / 'after_effect_cov.txt').read_bytes()).hexdigest()
        same = digest.startswith(expected)
        ok &= same
        print(f'{name:20s} {digest[:16]} {"as recorded" if same else "DIFFERENT, recorded " + expected}  ({run})')
    sys.exit(0 if ok else 1)
