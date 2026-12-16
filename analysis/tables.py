"""Rebuild the paired results or mechanism totals from observations.csv (Python 3.11+)."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
CATS = ('Gmail', 'Venmo', 'Amazon', 'Spotify')
MAIN = ('online', 'static', 'no_graph')
CONTROL = 'same_graph_zero'
METRICS = ('ok', 'tokens', 'calls', 'business', 'failed', 'repeat', 'input', 'output')
TRAINING = ('tokens', 'input', 'output', 'calls')
FLAGS = ('identical_static', 'identical_no_graph', 'history_read', 'history_delivered',
         'early_considered', 'early_eligible', 'early_offered', 'review_considered',
         'review_offered', 'review_differs_from_rule', 'nav_changes_request',
         'timing_changes_request', 'both_changes_request')
EVENTS = ('eligible_events', 'unseen_events', 'neutral_events', 'negative_events', 'positive_events')
DIAGNOSTICS = FLAGS + EVENTS
PAIR_HEADER = ('sample', 'reference', 'n', 'online_passes', 'reference_passes', 'wins',
               'losses', 'both', 'neither', 'online_shared_tokens', 'reference_shared_tokens',
               'relative_token_change_pct', 'net_wins')


def check(condition, message):
    if not condition:
        raise ValueError(message)


def validate(rows):
    """Check the complete panel and recompute the running totals within each app."""
    planned = {(app, step) for app in CATS for step in range(1, 41)}
    check(len(rows) == 160 and {(r['app'], int(r['step'])) for r in rows} == planned,
          'Expected exactly four complete streams of 40 distinct steps')
    cumulative = Counter()
    for row in sorted(rows, key=lambda r: int(r['step'])):
        app, step = row['app'], int(row['step'])
        key = f'{app} step {step}'
        check(int(row['previous_tasks']) == step - 1, key + ' prior count')
        check(int(row['repeated_family']) == int(app == 'Venmo' and step > 30), key + ' family flag')
        for arm in MAIN + (CONTROL,):
            if arm == CONTROL and step > 10:
                check(all(row[arm+'_'+m] == '' for m in METRICS), key + ' follow-up outside its sample')
                continue
            v = {m: int(row[arm+'_'+m]) for m in METRICS}
            check(v['ok'] in (0, 1) and min(v.values()) >= 0, key + ' invalid arm count')
            check(v['tokens'] == v['input'] + v['output'], key + ' token accounting')
            if arm in MAIN:
                cumulative[app, arm] += v['ok']
                check(int(row[arm+'_cumulative_passes']) == cumulative[app, arm], key + ' cumulative score')
        aux = {m: int(row['training_comparison_'+m]) for m in TRAINING}
        check(min(aux.values()) >= 0 and aux['input'] + aux['output'] == aux['tokens'], key + ' training counts')
        for ref in MAIN[1:]:
            check(int(row['net_wins_vs_'+ref]) == cumulative[app, 'online'] - cumulative[app, ref],
                  key + ' cumulative net wins')
            if int(row['identical_'+ref]):
                check(all(int(row['online_'+m]) == int(row[ref+'_'+m])
                          for m in ('ok', 'calls', 'input', 'output')), key + ' identical requests')
        d = {m: int(row[m]) for m in DIAGNOSTICS}
        check(all(d[m] in (0, 1) for m in FLAGS), key + ' binary flags')
        check(min(d[m] for m in EVENTS) >= 0 and d['eligible_events'] == sum(d[m] for m in EVENTS[1:]),
              key + ' event partition')
        check(d['history_delivered'] <= d['history_read']
              and d['early_offered'] <= d['early_eligible'] <= d['early_considered']
              and d['review_offered'] <= d['review_considered']
              and d['review_differs_from_rule'] <= d['review_considered']
              and d['early_eligible'] == int(d['eligible_events'] > 0)
              and d['early_offered'] == int(d['positive_events'] > 0), key + ' mechanism flags')


def groups(rows):
    """Label overlapping summaries explicitly. Each window pools equal within-app steps."""
    blocks = [('All', rows), ('First10', [r for r in rows if int(r['step']) <= 10])]
    for start in (1, 11, 21, 31):
        blocks.append((f'Steps{start:02d}to{start+9}', [
            r for r in rows if start <= int(r['step']) < start+10]))
    blocks.extend([
        ('FirstInFamily', [r for r in rows if not int(r['repeated_family'])]),
        ('RepeatedFamily', [r for r in rows if int(r['repeated_family'])]),
        ('ColdStart', [r for r in rows if int(r['step']) == 1]),
        ('Subsequent', [r for r in rows if int(r['step']) > 1]),
    ])
    for label, block in blocks:
        yield label, [(app, [r for r in block if app == 'Pooled' or r['app'] == app])
                      for app in ('Pooled',) + CATS if app == 'Pooled' or any(r['app'] == app for r in block)]


def pairs(data, reference):
    scores = Counter((int(r['online_ok']), int(r[reference+'_ok'])) for r in data)
    wins, losses, both, neither = (scores[k] for k in ((1, 0), (0, 1), (1, 1), (0, 0)))
    joint = [r for r in data if int(r['online_ok']) and int(r[reference+'_ok'])]
    learned = sum(int(r['online_tokens']) for r in joint)
    baseline = sum(int(r[reference+'_tokens']) for r in joint)
    pct = round(100 * (learned / baseline - 1), 3) if baseline else ''
    return (len(data), wins + both, losses + both, wins, losses, both, neither,
            learned, baseline, pct, wins - losses)


def report(rows, mechanisms=False):
    validate(rows)
    if mechanisms:
        yield ('sample', 'n') + DIAGNOSTICS
    else:
        yield PAIR_HEADER
    for label, splits in groups(rows):
        if mechanisms:
            for app, data in splits:
                yield (label+'_'+app, len(data), *(sum(int(r[m]) for r in data) for m in DIAGNOSTICS))
        else:
            refs = ('static', 'no_graph', CONTROL) if label == 'First10' else ('static', 'no_graph')
            for ref in refs:
                for app, data in splits:
                    yield (label+'_'+app, ref, *pairs(data, ref))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mechanisms', action='store_true', help='Report diagnostic totals in place of paired scores')
    args = parser.parse_args()
    with (ROOT.parent/'data'/'observations.csv').open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    csv.writer(sys.stdout, lineterminator='\n').writerows(report(rows, args.mechanisms))


if __name__ == '__main__':
    main()
