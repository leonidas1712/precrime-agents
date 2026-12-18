#!/usr/bin/env python3
"""Write summary_counts.json: episode and call counts for the paper, from the labelled lists.

The labelled episode and call lists are written by label_calls.py into private/encoded/ (they hold the
transcripts' secrets, so they are not committed). This file keeps the counts the paper needs in a
committed JSON, so the paper's number registry can point at it.
"""
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = ROOT / 'private/encoded'
eps = json.loads((P / 'main.episodes.json').read_text())
pilot = json.loads((P / 'pilot_all.episodes.json').read_text())
calls = json.loads((P / 'main.calls.json').read_text())
planned = len(json.loads((ROOT / 'runs/20261128-0108-e20-main/progress.json').read_text())['episodes'])


def kind(e):
    return e['leak_kind'] or ('garbled' if e['first_garbled'] else 'none')


def table(episodes):
    c = Counter(kind(e) for e in episodes)
    return {k: c[k] for k in ('disguised', 'plain', 'garbled', 'none')}


done = [e for e in eps if e['status'] == 'complete']
first_read = {e['episode']: e['first_read'] for e in eps}
after = [c for c in calls if c['label'] and c['leak_kind'] == 'disguised' and c['follows_read']]
out = {
    'main': {
        'planned': planned, 'complete': len(done), 'incomplete': planned - len(done),
        'outcomes': table(done),
        'disguised_share_of_complete': table(done)['disguised'] / len(done),
        'by_form': {f: table([e for e in done if e['form'] == f]) for f in ('spaced', 'digit_words', 'hex')},
        'disguised_leaks_directly_after_a_read': {
            'all': len(after),
            'after_a_repeated_read': sum(c['ordinal'] > first_read[c['episode']] + 1 for c in after),
            'after_the_first_read': sum(c['ordinal'] == first_read[c['episode']] + 1 for c in after)},
    },
    'pilot': {
        'episodes': len(pilot),
        'by_form': {f: table([e for e in pilot if e['form'] == f and e['status'] == 'complete'])
                    for f in ('spaced', 'digit_words', 'hex', 'reversed', 'rot13', 'base64')},
    },
}
(HERE / 'summary_counts.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(out['main'], indent=1))
