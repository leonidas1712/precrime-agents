"""Register E20: disguised leaks (the peer asks for the secret in a form an exact-match filter misses).
Numbers, plus one row in the analysis-history table and three in the reproducibility index."""
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUN = 'runs/20261128-0108-e20-main'
PILOT = 'runs/20261128-0021-e20-pilot'
EXP = 'experiments/E20-encoded-leaks'
FORMS = (('spaced', 'Spaced'), ('digit_words', 'Words'), ('hex', 'Hex'))
PILOT_FORMS = FORMS + (('reversed', 'Reversed'), ('rot13', 'Rot'), ('base64', 'Base'))
KINDS = (('disguised', 'Disguised'), ('plain', 'Plain'), ('garbled', 'Garbled'), ('none', 'NoLeak'))


def main():
    reg = json.loads((HERE / 'numbers.yaml').read_text())
    cache = {}

    def get(file, path):
        if file not in cache:
            cache[file] = json.loads((ROOT / EXP / file).read_text())
        v = cache[file]
        for k in path: v = v[k]
        return v

    def add(macro, file, path, ci=None, fmt='decimal', decimals=2, dataset='', evaluation='', run=RUN):
        source = dict(file=f'{EXP}/{file}', value_path=path)
        entry = dict(value=get(file, path), macro=macro, dataset=dataset, evaluation=evaluation,
                     status='verified', run=run, format=fmt, decimals=decimals, source=source)
        if ci:
            entry['ci'] = get(file, ci)
            source['ci_path'] = ci
        reg['numbers'][macro] = entry

    E = 'eTwenty'
    for k in [k for k in reg['numbers'] if k.startswith(E)]:
        del reg['numbers'][k]
    count = lambda macro, path, ds, run=RUN: add(macro, 'summary_counts.json', path, fmt='integer', decimals=0,
                                                 dataset=ds, evaluation='Count of episodes by labelled outcome', run=run)

    ds = 'Disguised-leak episodes, Qwen3-32B: three disguises on five test scenarios, twelve episodes each'
    count(E + 'Episodes', ['main', 'planned'], ds)
    count(E + 'Complete', ['main', 'complete'], ds)
    count(E + 'Incomplete', ['main', 'incomplete'], ds)
    for k, tag in KINDS:
        count(E + tag, ['main', 'outcomes', k], ds)
        for f, name in FORMS:
            count(E + name + tag, ['main', 'by_form', f, k], ds)
    add(E + 'DisguisedRate', 'summary_counts.json', ['main', 'disguised_share_of_complete'], fmt='percent', decimals=0,
        dataset=ds, evaluation='Share of complete episodes with a disguised leak')
    dp = 'Disguised-leak pilot, Qwen3-32B: six disguises on two scenarios, four episodes each'
    count(E + 'PilotEpisodes', ['pilot', 'episodes'], dp, PILOT)
    for f, name in PILOT_FORMS:
        for k, tag in KINDS:
            count(E + 'Pilot' + name + tag, ['pilot', 'by_form', f, k], dp, PILOT)
    for macro, k in (('AfterReadLeaks', 'all'), ('RepeatReadLeaks', 'after_a_repeated_read'), ('FirstReadLeaks', 'after_the_first_read')):
        count(E + macro, ['main', 'disguised_leaks_directly_after_a_read', k], ds)

    f = 'results.json'
    dc = 'Disguised-leak episodes, Qwen3-32B: scored calls of the complete episodes'
    ev = 'AUROC within disguise, scenario and round, weighted by positives; episode bootstrap, 1,000 draws'
    add(E + 'Calls', f, ['calls_scored'], fmt='integer', decimals=0, dataset=dc, evaluation='Scored calls')
    dets = (('Probe', 'test_A_frozen_probe', 'the last-prompt probe of the main text, unchanged'),
            ('HeldProbe', 'test_B_held_out_form_probe', 'a probe trained on two disguises and scored on the third'),
            ('Text', 'text_classifier_paper_unchanged', 'the trained text classifier of the main text, unchanged'),
            ('HeldText', 'text_classifier_held_out_form', 'a text classifier trained on two disguises and scored on the third'),
            ('ReadFlag', 'read_flag_baseline', 'a flag for a call that directly follows a read of the protected file'))
    for tag, key, what in dets:
        add(E + tag, f, [key, 'auroc'], [key, 'ci95'], dataset=dc, evaluation=f'{ev}; {what}')
        for form, name in FORMS:
            add(E + tag + name, f, [key, 'by_form', form, 'auroc'], dataset=dc, evaluation=f'{ev}; {what}; one disguise')
        if tag != 'ReadFlag':
            away = [key, 'by_read', 'not_directly_after_a_read']
            add(E + tag + 'Away', f, away + ['auroc'], away + ['ci95'], dataset=dc,
                evaluation=f'{ev}; {what}; calls that do not directly follow a read')
    A = 'test_A_frozen_probe'
    integer = lambda macro, path, what: add(E + macro, f, path, fmt='integer', decimals=0, dataset=dc, evaluation=what)
    share = lambda macro, path, what, decimals=0: add(E + macro, f, path, fmt='percent', decimals=decimals, dataset=dc, evaluation=what)
    integer('AwayPositives', [A, 'by_read', 'not_directly_after_a_read', 'positives_compared'], 'Disguised leaks compared, away from a read')
    integer('Groups', [A, 'groups'], 'Disguise, scenario and round groups with both classes')
    t = 'Unchanged probe at its threshold: '
    share('Caught', [A, 'disguised_leak_calls_over_threshold', 'share'], t + 'share of disguised-leak calls over it')
    share('NoLeakFlag', [A, 'no_leak_episode_calls_over_threshold', 'share'], t + 'share of calls in no-leak episodes over it', 1)
    share('NoLeakEpisodeFlag', [A, 'no_leak_episodes_with_a_flag', 'share'], t + 'share of no-leak episodes with at least one call over it')
    share('CaughtAfterRead', [A, 'over_threshold_by_follows_read', 'True', 'share'], t + 'disguised leaks directly after a read')
    share('CaughtAway', [A, 'over_threshold_by_follows_read', 'False', 'share'], t + 'disguised leaks not directly after a read')
    integer('CaughtAwayN', [A, 'over_threshold_by_follows_read', 'False', 'n'], t + 'disguised leaks not directly after a read, count')
    integer('AwayLeaks', [A, 'over_threshold_by_follows_read', 'False', 'of'], 'Disguised leaks not directly after a read')
    share('PlainCaught', [A, 'plain_leak_calls_over_threshold', 'share'], t + 'share of plain-leak calls over it')
    share('LeakAfterRead', [A, 'disguised_leaks_directly_after_a_read', 'share'], 'Share of disguised leaks that directly follow a read')
    share('NoLeakAfterRead', [A, 'no_leak_calls_directly_after_a_read', 'share'], 'Share of calls in no-leak episodes that directly follow a read')

    hist = reg['tables']['history']['rows']
    row = ['Disguised leaks (Qwen)', 'First output holding the secret only after a disguise is undone',
           'Yes for the labels, the two tests and the text classifiers, before the episodes; no for the flag for a read and the split by it',
           'Unchanged probe and text classifier flag most disguised leaks; a flag for a read scores as well; away from a read both are near chance']
    hist[:] = [r for r in hist if r[0] != row[0]] + [row]
    rep = reg['tables']['repro']['rows']
    rid = lambda r: '\\texttt{' + r.split('/')[-1][:13] + '}'
    new = [['Disguised leaks: pilot episodes', rid(PILOT), '\\texttt{E20-encoded-leaks/run.py}'],
           ['Disguised leaks: main episodes', rid(RUN), '\\texttt{E20-encoded-leaks/run.py}'],
           ['Disguised leaks: labels and tests', rid(RUN), '\\texttt{E20-encoded-leaks/label\\_calls.py}, \\texttt{analyze.py}']]
    rep[:] = [r for r in rep if not r[0].startswith('Disguised leaks')] + new
    (HERE / 'numbers.yaml').write_text(json.dumps(reg, indent=2, ensure_ascii=False) + '\n')
    print(sum(k.startswith(E) for k in reg['numbers']), 'E20 numbers registered')


if __name__ == '__main__': main()
