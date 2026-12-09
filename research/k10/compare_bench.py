import sys, statistics, json
from collections import defaultdict
d=defaultdict(list); sums=defaultdict(list)
for variant in ('baseline','candidate'):
    with open(variant+'.log') as f:
        for line in f:
            if line.startswith('BENCH '):
                _, dtype, kind, ns, checksum=line.split()
                d[variant,dtype,kind].append(float(ns))
                sums[variant,dtype,kind].append(float(checksum))
print('| Type | Input | Baseline ns/value | Candidate ns/value | Change |')
print('|---|---|---:|---:|---:|')
rows=[]
for dtype in ('float','double'):
    for kind in ('positive','negative','mixed','real'):
        a,b=d['baseline',dtype,kind],d['candidate',dtype,kind]
        assert len(a)==len(b)==5,(dtype,kind,a,b)
        x,y=statistics.median(a),statistics.median(b)
        pct=(y/x-1)*100
        print(f'| {dtype} | {kind} | {x:.3f} | {y:.3f} | {pct:+.2f}% |')
        rows.append(dict(dtype=dtype,kind=kind,baseline=a,candidate=b,change_pct=pct,baseline_checksums=sums['baseline',dtype,kind],candidate_checksums=sums['candidate',dtype,kind]))
with open('benchmark.json','w') as f: json.dump(rows,f,indent=2)
