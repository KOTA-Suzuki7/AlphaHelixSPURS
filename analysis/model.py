"""Feature calculation, parent-balanced ridge regression and fixed-budget ranking."""
from collections import defaultdict
from math import fsum
from statistics import mean

AA = 'ACDEFGHIKLMNPQRSTVWY'
SIDE = dict(zip(AA, (1,2,4,5,7,0,6,4,5,4,4,4,3,5,7,2,3,3,10,8)))
PROP = dict(zip('ALRMKQEIWSYFVHNTCDG', (0,.21,.21,.24,.26,.39,.40,.41,.49,.50,.53,.54,.61,.61,.65,.66,.68,.69,1)))
FEATURES = ('packing','ncap','charge','exit_gly','exposed_interior')
PENALTIES = (.0001,.001,.01,.1,1.)

def make_candidates(sequence, annotation, raw_scores):
    """Derive each edit's five features from residue-level structural annotations."""
    candidates=[]
    cap,packed,exits,interior = (set(annotation[key]) for key in ('cap','packed','exit_gly','interior'))
    charges={int(i):target for i,target in annotation['charge'].items()}
    for i,old in enumerate(sequence):
        for new in AA:
            if old==new:continue
            key=f'{old}{i+1}{new}'
            x=(-int(i in packed and SIDE[old]-SIDE[new]>=3),
               int(i in cap)*(int(new in 'NDSTC')-int(old in 'NDSTC')),
               int(new in charges.get(i,'')), -int(i in exits),
               max(0.,round(PROP[old]-PROP[new],2)) if i in interior and old in PROP and new in PROP else 0.)
            candidates.append((key,-raw_scores[key],x))  # Positive signed score indicates stabilization.
    if len(candidates)!=len(raw_scores):raise ValueError('Score and sequence mismatch')
    return candidates

def solve(matrix, target):
    """Solve the six normal equations by Gaussian elimination with partial pivoting."""
    a=[row[:]+[v] for row,v in zip(matrix,target)]
    n=len(a)
    for j in range(n):
        k=max(range(j,n),key=lambda k:abs(a[k][j]))
        if abs(a[k][j])<1e-14:raise ValueError('Singular ridge system')
        a[j],a[k]=a[k],a[j]
        for k in range(j+1,n):
            scale=a[k][j]/a[j][j]
            for i in range(j,n+1):a[k][i]-=scale*a[j][i]
    out=[0.]*n
    for j in reversed(range(n)):out[j]=(a[j][n]-fsum(a[j][i]*out[i] for i in range(j+1,n)))/a[j][j]
    return out

def ridge_candidates(names, pools, labels):
    g=[[0.]*6 for _ in range(6)]; b=[0.]*6
    for n in names:
        # Each protein contributes the same total weight, regardless of its mutation count.
        gram=[[0.]*6 for _ in range(6)]; right=[0.]*6
        for e,score,x in pools[n]:
            if e not in labels[n]:continue
            target=labels[n][e]-score
            nonzero=[(0,1.)]+[(j,v) for j,v in enumerate(x,1) if v]
            for j,v in nonzero:
                right[j]+=v*target
                for k,w in nonzero:gram[j][k]+=v*w
        denom=len(names)*len(labels[n])
        for j in range(6):
            b[j]+=right[j]/denom
            for k in range(6):g[j][k]+=gram[j][k]/denom
    options={}
    for alpha in PENALTIES:
        regularized=[row[:] for row in g]
        for j in range(1,6):regularized[j][j]+=alpha
        options[alpha]=solve(regularized,b)
    return options

def top20(pool, weights=None):
    # A constant intercept has no effect on within-parent ranks. Match the original ties.
    scores=((e,s if weights is None else s+sum(v*w for v,w in zip(x,weights))) for e,s,x in pool)
    return [e for e,_ in sorted(scores,key=lambda pair:(-round(pair[1],9),pair[0]))[:20]]

def measure(picks, labels):
    numeric=[labels[e] for e in picks if e in labels]
    if not numeric:raise ValueError('No measured outcomes for this shortlist')
    hits=sum(v>0 for v in numeric)
    return {'measured':len(numeric),'hits':hits,'hit_rate':hits/len(numeric),'mean_gain':mean(numeric)}

def diagnostic(names, pools, labels, annotations):
    """Same-site training contrasts, retaining sites with two observations per group."""
    result=[]
    for n in names:
        sites=set(annotations[n]['interior']); groups=defaultdict(lambda:[[],[]])
        for e,s,x in pools[n]:
            pos=int(e[1:-1])-1
            if pos in sites and e in labels[n] and e[0] in PROP and e[-1] in PROP:
                favored=PROP[e[0]]>PROP[e[-1]]
                groups[pos][int(favored)].append((labels[n][e],s))
        obs=[];pred=[]
        for other,favored in groups.values():
            if min(len(other),len(favored))<2:continue
            for k,values in enumerate((obs,pred)):
                values.append(mean(z[k] for z in favored)-mean(z[k] for z in other))
        if obs:
            result.append(dict(parent=n,sites=len(obs),observed_gain=mean(obs),predicted_gain=mean(pred),unexplained_gain=mean(obs)-mean(pred)))
    return result
