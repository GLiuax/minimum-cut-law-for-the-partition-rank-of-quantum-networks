"""Deterministic finite checks for mincut_letter.tex. Needs Python 3 and NumPy.
Exhaustion below is over small graphs only, not all possible approximants.
"""
from itertools import combinations, product
from functools import lru_cache
import numpy as np

def cuts(vertices,edges):
    v=tuple(vertices)
    d={tuple(sorted(e)):len(edges)+1 for e in combinations(v,2)}
    for i in range(1,1<<(len(v)-1)):
        s={v[j] for j in range(len(v)-1) if i>>j&1}
        count=sum(bool(e&s and e-s) for e in edges)
        for a in s:
            for b in set(v)-s:
                ab=tuple(sorted((a,b)))
                d[ab]=min(d[ab],count)
    return d

@lru_cache(None)
def merges(groups):
    # After removing the selected site, only disjoint residual edges can merge.
    candidates={groups}
    for a,b in combinations(range(len(groups)),2):
        if groups[a]&groups[b]: continue
        out=[s for j,s in enumerate(groups) if j not in (a,b)]
        out.append(groups[a]|groups[b])
        candidates.update(merges(tuple(sorted(out,key=lambda x:tuple(sorted(x))))))
    return candidates

def splitting():
    v=range(4)
    all_edges=[frozenset(s) for j in range(2,5) for s in combinations(v,j)]
    passed=0
    for bits in product([False,True],repeat=len(all_edges)):
        edges=[e for e,bit in zip(all_edges,bits) if bit]
        initial=cuts(v,edges)
        for a in v:
            other=set(v)-{a}
            fixed=[e for e in edges if a not in e]
            incident=tuple(e-{a} for e in edges if a in e)
            target={pair:c for pair,c in initial.items() if a not in pair}
            assert any(cuts(other,fixed+list(g))==target for g in merges(incident))
            passed+=1
    print('All 2048 simple hypergraphs on four sites, sites checked:',passed)

def state_checks():
    d=2
    bell=np.eye(d)/np.sqrt(d)
    cycle=np.einsum('ab,cd,ef,gh->habcdefg',bell,bell,bell,bell).reshape((4,)*4)
    for d in [2,3,4]:
        a=np.zeros((2*d,)*4,dtype=float)
        for i,j in product(range(d),repeat=2):
            a[i,i,j,j]=a[i+d,j+d,j+d,i+d]=1/(d*np.sqrt(2))
        ranks=[]
        b2=[]
        for mask in range(1,15,2):
            s=[j for j in range(4) if mask>>j&1]
            order=s+[j for j in range(4) if not (mask>>j&1)]
            spec=np.linalg.svd(a.transpose(order).reshape((2*d)**len(s),-1),compute_uv=False)**2
            b2.append(sum(spec[:2]))
            ranks.append(sum(spec>1e-10))
            if d==2:
                spec=np.linalg.svd(cycle.transpose(order).reshape(4**len(s),-1),compute_uv=False)**2
                rank=16 if s==[0,2] else 4
                assert sum(spec>1e-10)==rank and np.allclose(spec[:rank],1/rank)
        assert min(ranks)==2*d and np.isclose(max(b2),.5+.5/d**2)
        print('Flagged square, d =',d, 'minimum cut rank =',min(ranks),'B2 =',round(max(b2),9))

def measurement_checks():
    rng=np.random.default_rng(239)
    n=0
    for dims in [(1,4,8),(2,3),(4,9,5)]:
        k=len(dims)
        m=np.lcm.reduce(dims)
        bases=[np.linalg.qr(rng.normal(size=(d,d))+1j*rng.normal(size=(d,d)))[0] for d in dims]
        bras=np.array([np.concatenate([np.exp(2j*np.pi*t*x/k)*np.sqrt(d/(k*m))*bases[x][h%d]
                                        for x,d in enumerate(dims)])
                       for h,t in product(range(m),range(k))])
        assert np.allclose(bras.conj().T@bras,np.eye(sum(dims)))
        for d,part in zip(dims,np.split(bras,np.cumsum(dims)[:-1],axis=1)):
            assert np.allclose((abs(part)**2).sum(axis=1)/d,1/(k*m))
        n+=len(bras)
    print('Coherent record erasure, POVM outcomes checked:',n)
    for d in range(2,7):
        w=np.exp(2j*np.pi/d)
        # At the measured vertex use a difference followed by a Fourier readout.
        bras=np.array([[int((j-i)%d==t)*w**(-i*h)/np.sqrt(d)
                        for i,j in product(range(d),repeat=2)]
                       for t,h in product(range(d),repeat=2)])
        assert np.allclose(bras.conj().T@bras,np.eye(d*d))
        for (t,h),bra in zip(product(range(d),repeat=2),bras):
            corrected=np.roll(bra.reshape(d,d),-t,axis=1)*(w**(h*np.arange(d)))[:,None]
            assert np.allclose(corrected,np.eye(d)/np.sqrt(d))
    print('Merge and trim verified for local dimensions 2 through 6')

def graph_checks():
    p=0
    for n in [2,3,4,5]:
        vertices=tuple(range(n))
        pairs=list(combinations(vertices,2))
        for mask in range(1,2**len(pairs)):
            edges=[e for j,e in enumerate(pairs) if mask>>j&1]
            if min(cuts(vertices,[frozenset(e) for e in edges]).values())==0: continue
            for d in [2,3,4]:
                coords=np.indices((d,)*n)
                a=np.exp((2j*np.pi/d)*sum(coords[i]*coords[j] for i,j in edges))/np.sqrt(d**n)
                for v in vertices:
                    m=np.moveaxis(a,v,0).reshape(d,-1)
                    assert np.allclose(m@m.conj().T,np.eye(d)/d)
                p+=1
    print('Connected graph states with uniform site marginals:',p)

if __name__=='__main__':
    splitting()
    state_checks()
    measurement_checks()
    graph_checks()
