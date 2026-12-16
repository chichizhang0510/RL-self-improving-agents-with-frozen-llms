"""Print efficiency.csv with Python 3.11+. Logical cost counts a shared reply for each user.
The USD column uses fixed study rates. It does not estimate the actual provider invoice.
"""
import csv
from pathlib import Path
from statistics import median
import sys

def metrics(rows, arm, group, sample):
    def count(col):
        return sum(int(row[arm+'_'+col]) for row in rows)
    n = len(rows)
    passes = count('ok')
    price = (.27*count('input') + 1.10*count('output')) / 1e6
    tokens = count('tokens')
    assert tokens == count('input') + count('output')
    result = dict(sample=sample, population=group, arm=arm, tasks=n, passed=passes,
                  tokens=tokens, calls=count('calls'), input=count('input'), output=count('output'),
                  business=count('business'), failed=count('failed'), repeat=count('repeat'),
                  nominal_usd=round(price,6), tokens_per_pass=round(tokens/passes,2) if passes else '',
                  nominal_usd_per_pass=round(price/passes,6) if passes else '')
    return result

def tables(rows):
    assert all(row['app'] in ('Gmail','Amazon','Venmo','Spotify') for row in rows)
    for ref in ['no_graph','static','same_graph_zero']:
        base = [r for r in rows if r[ref+'_ok']!='']
        for app in ['Pooled','Gmail','Venmo','Amazon','Spotify']:
            current = [r for r in base if app=='Pooled' or r['app']==app]
            both = [r for r in current if r[ref+'_ok']==r['online_ok']=='1']
            for scope, part in [('all',current),('joint_pass',both)]:
                for arm in ['online',ref]:
                    d = metrics(part,arm,scope,app)
                    d['reference'] = ref
                    if arm=='online' and part:
                        diffs = [int(row['online_tokens'])-int(row[ref+'_tokens']) for row in part]
                        d.update(fewer=sum(x<0 for x in diffs), equal=sum(x==0 for x in diffs),
                                 more=sum(x>0 for x in diffs), median_paired_tokens=median(diffs))
                        for field in ['tokens','calls','business']:
                            v = [int(r['online_'+field]) for r in part]
                            w = [int(r[ref+'_'+field]) for r in part]
                            first,second = sum(v),sum(w)
                            changes = [100*((first-x)/(second-y)-1) for x,y in zip(v,w) if second>y]
                            d[field+'_change_pct'] = round(100*(first/second-1),3) if second else ''
                            d[field+'_min_drop_one_pct'] = round(min(changes),3) if changes else ''
                            d[field+'_max_drop_one_pct'] = round(max(changes),3) if changes else ''
                    yield d
        if ref=='same_graph_zero':
            continue
        all_pass = [r for r in base if all(r[x+'_ok']=='1' for x in ['online','static','no_graph'])]
        for arm in ['online',ref]:
            yield dict(metrics(all_pass,arm,'all_three_pass','Pooled'),reference=ref)
    trained = []
    for row in rows:
        d = dict(row)
        for f in ('tokens','calls','input','output'):
            d['online_'+f] = int(row['online_'+f]) + int(row['training_comparison_'+f])
        trained.append(d)
    result = metrics(trained,'online','all','Pooled')
    for name in ['business','failed','repeat']:
        result[name] = ''
    yield dict(result,arm='online_plus_four_training_branches',reference='')

def main():
    with (Path(__file__).resolve().parent.parent / 'data' / 'observations.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==160
    result = list(tables(rows))
    writer = csv.DictWriter(sys.stdout,fieldnames=result[0].keys(),lineterminator='\n')
    writer.writeheader()
    writer.writerows(result)

if __name__=='__main__':
    main()
