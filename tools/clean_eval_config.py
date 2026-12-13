"""Copy a trainer config for evaluation with load_dir/load_step cleared.

A resumed run saves its config with the resume point baked in; eval.py would
then load that checkpoint instead of the run's own final one.  This strips the
resume fields from a copy.

Usage: python tools/clean_eval_config.py <in.yml> <out.yml>
"""
import sys

src, dst = sys.argv[1], sys.argv[2]
lines = open(src, encoding='utf-8').read().splitlines()
out, i, dropped = [], 0, False
while i < len(lines):
    if (not dropped) and lines[i].startswith('load_dir: !!python/object/apply:pathlib.WindowsPath'):
        i += 1
        while i < len(lines) and lines[i].startswith('- '):
            i += 1
        out.append('load_dir: null')
        dropped = True
        continue
    if lines[i].startswith('load_step:'):
        out.append('load_step: null')
        i += 1
        continue
    out.append(lines[i])
    i += 1
open(dst, 'w', encoding='utf-8').write('\n'.join(out) + '\n')
print('wrote', dst, 'load_dir cleared:', dropped)
