"""Finite tests for mincut_letter.tex. Python 3 and NumPy. Run in this directory.
The SDP routine is a small real-symmetric solver for this example only.
Bounds reported in floating point are numerical checks, not formal certificates.
"""
from itertools import product
from math import comb, log2, sqrt
from pathlib import Path
import numpy as np

def tr(a):
    return np.trace(a,axis1=-1,axis2=-2)

def root(a,inverse=False):
    v,w=np.linalg.eigh(a)
    return (w*v**(-.5 if inverse else .5))@w.T

def listsdp(B):
    """Min Tr Y s.t. Y>=B_l. The input score operators are real symmetric.
    The logarithmic barrier gives a candidate POVM, normalized explicitly.
    """
    B=np.array(B)
    n=B.shape[1]
    I=np.eye(n)
    basis=[]
    for i in range(n):
        for j in range(i+1):
            b=np.zeros_like(I)
            b[i,j]=b[j,i]=1
            basis.append(b)
    basis=np.array(basis)
    Y=I*1.05
    def f(y,mu):
        e=np.linalg.eigvalsh(y-B)
        if e.min()<=0: return np.inf
        return tr(y)-mu*np.log(e).sum()
    for mu in np.geomspace(.1,1.e-11,20):
        for _ in range(52):
            inv=np.linalg.inv(Y-B)
            G=I-mu*inv.sum(axis=0)
            grad=np.einsum('ij,kji->k',G,basis)
            h=inv[:,None]@basis[None,:]
            Hess=mu*np.einsum('skij,slji->kl',h,h)
            step=np.linalg.solve(Hess,-grad)
            descent=step@grad
            if -descent<1.e-19 or np.max(np.abs(grad))<3.e-11: break
            change=np.einsum('k,kij->ij',step,basis)
            old=f(Y,mu)
            rate=1.
            while f(Y+rate*change,mu)>old+rate*.01*descent:
                rate*=.5
                if rate<1.e-13: break
            if rate<1.e-13: break
            Y+=rate*change
    M=mu*np.linalg.inv(Y-B)
    M=.5*(M+M.transpose(0,2,1))
    Q=root(M.sum(axis=0),inverse=True)
    M=Q@M@Q
    assert np.max(abs(M.sum(axis=0)-I))<1.e-8
    assert np.linalg.eigvalsh(M).min()>-1.e-9
    low=np.einsum('sij,sji',B,M)
    shift=max(0,-np.linalg.eigvalsh(Y-B).min())+1.e-13
    high=tr(Y)+n*shift
    assert -1.e-10<high-low<3.e-6,(high,low,high-low)
    return low,high

def quantum_square(eta,r,ranks=(1,4,4,1)):
    a,b=sqrt((1+eta)/2),sqrt((1-eta)/2)
    lab=[[a,b],[a,-b]]
    q=np.array([np.kron(i,j) for i,j in product(lab,repeat=2)])
    C=q@q.T/4
    assert np.allclose(C,np.kron([[1,eta],[eta,1]],[[1,eta],[eta,1]])/4)
    scores=np.einsum('ki,kj->kij',q,q)/(4*np.array(ranks)[:,None,None])
    counts=np.array([L for L in product(*[range(min(r,D)+1) for D in ranks])
                   if sum(L)==min(r,sum(ranks))])
    return listsdp(np.einsum('lk,kij->lij',counts,scores))

def run_lists():
    rows=[]
    for eta in np.linspace(0,1,21):
        for r in (1,2,4,8):
            lo,hi=quantum_square(eta,r)
            rows.append((eta,r,lo,hi,hi-lo))
            if eta in [0.,1.]:
                target=.5+.5*min(1,r/4) if eta==0. else min(2,r)/4+max(0,r-2)/16
                assert lo-1.e-9<=target<=hi+1.e-9
    vals=np.array(rows)
    for r in (1,2,4,8):
        curve=vals[vals[:,1]==r]
        assert (np.diff(curve[:,3])<1.e-7).all()
    print('Two-copy square, real primal/dual list SDP, instances:',len(rows))
    print('Largest numerical gap:',np.max(vals[:,4]))
    for eta,r,l,h,g in rows:
        if eta==.5: print(f'eta=0.5 r={r:2d}: {l:.9f} <= F <= {h:.9f}')
    np.savetxt('two_copy.csv',vals,delimiter=',',fmt=['%.2f','%d','%.11f','%.11f','%.4e'],
               header='visibility,r,primal,dual,gap',comments='')
    return vals

def pass_tests():
    # Four Bell pairs. The eight bit positions are ordered by edge, AB BC CD DA.
    bits=np.array(list(product([0,1],repeat=8)))
    comp=np.all(bits[:,::2]==bits[:,1::2],axis=1)
    H=np.array([[1.,1.],[1.,-1.]])/sqrt(2)
    f=H
    for _ in range(7): f=np.kron(f,H)
    target=comp.astype(float)/4
    def passes(psi):return np.array([sum(abs(psi[comp])**2),sum(abs((f@psi)[comp])**2)])
    def rank(psi):return np.linalg.matrix_rank(psi.reshape((2,)*8).transpose(0,7,1,2,3,4,5,6).reshape(4,-1),tol=1.e-9)
    assert np.allclose(f@target,target)
    from itertools import combinations
    for r in [1,2,3,4]:
        for fourier in [0,1]:
            av=np.zeros((256,256))
            for subset in combinations(range(4),r):
                psi=(comp & np.isin(2*bits[:,0]+bits[:,7],subset))/sqrt(4*r)
                if fourier:psi=f@psi
                assert rank(psi)==r
                assert np.allclose(passes(psi), [r/4,1] if fourier else [1,r/4])
                av+=np.outer(psi,psi)/comb(4,r)
            assert np.allclose(av@target,(r/4)*target)
            assert np.linalg.eigvalsh(av-r/4*np.outer(target,target)).min()>-1.e-10
    print('Four-cycle measurement vertices and optimal positive covers verified.')
    for a,b in [(1,0),(0,1),(0,0)]:
        bell=np.zeros((2,2))
        for j in range(2): bell[j,(j+1-a)%2]=(-1)**(j*(1-b))/sqrt(2)
        tail=np.eye(64)[0] if not b else np.ones(64)/8
        psi=np.kron(bell.ravel(),tail)
        assert np.allclose(passes(psi),[a,b])
        assert np.linalg.matrix_rank(psi.reshape((2,)*8).transpose(0,1,2,7,3,4,5,6).reshape(16,16))==1
    print('Biseparable vertices of the data polygon verified.')

def h(q):
    return -sum(v*log2(v) for v in (q,1-q) if v>0)

def square(n,r,L=1):
    return sum(comb(n,j)*min(1,r/2**(2*L*min(j,n-j))) for j in range(n+1))/2**n

def rates():
    assert square(2,1)==5/8 and square(4,1)==35/128
    for L in (1,2,3):
        for u in np.linspace(0,L,51):
            t=max(1/(1+2**(2*L)),u/(2*L))
            exp1=1-h(t)+max(0,2*L*t-u)
            s=1 if u==0 else min(1,log2(2*L/u-1)/(2*L))
            exp2=1-log2(1+2**(-2*L*s))-u*s
            assert abs(exp1-exp2)<1.e-12
            for n in [2,4,9,16,32,128]:
                m=int(n*u)
                f=square(n,2**m,L)
                assert f<=2*2**(-n*exp2)+1.e-13
    print('Both exponent formulas and finite-size upper bounds agree.')
    print('One-bit links and visibility 1/2: threshold',1+h((1+sqrt(.75))/2))
    print('99 percent lower bound for z+x-1, illustrative data:',.85-2*sqrt(np.log(200)/20000))


def transitions():
    # Check the two analytic decompositions, including singular boundaries.
    a,b=sqrt(sqrt(5)-2),1/sqrt(2)
    for eta in np.r_[np.linspace(0,1,101),a,b,a+1.e-5,b+1.e-5]:
        w=eta**2
        U=np.array([[1.,w],[w,1.]])
        J=eta*np.ones((2,2))
        gram=np.block([[U,J],[J,U]])
        def check(blocks):
            total=np.zeros_like(gram)
            for ids,T in blocks:
                total[np.ix_(ids,ids)]+=T
            assert np.allclose(total,gram,atol=1.e-13)
            return min(np.linalg.eigvalsh(T).min() for _,T in blocks)
        z=4*w/(1+w)
        T=np.block([[U/2,J[:,0:1]],[J[:1,:],np.array([[z]])]])
        m=check([([0,1,2],T),([0,1,3],T),([2,3],U-z*np.eye(2))])
        assert (m>=-1.e-11)==(eta<=a)
        H=np.array([[w,w,eta],[w,w,eta],[eta,eta,2-2*w]])/2
        m=check([(ids,H) for ids in [[0,1,2],[0,1,3],[2,3,0],[2,3,1]]])
        assert (m>=-1.e-11)==(eta<=b)
    print('Positive blocks checked at both thresholds and on a grid:',a,b)

def exact_checks():
    # Direct enumeration of the weighted entrywise bound for short words.
    for b in [1,2,3,4,5,6]:
        eta=2**(1/b)-1
        C=np.array([[1.,eta],[eta,1.]])/2
        X=C
        for n in range(1,9):
            m=np.array([n-2*bin(j).count('1') for j in range(2**n)])
            if n==b:
                assert np.allclose(X.sum(1),2*np.diag(X))
            for L in [1,2]:
                R=2.**(L*(n-np.abs(m)))
                bound=np.sqrt(R)@X@np.sqrt(R)
                assert bound+1.e-9>=2**(n*L-L*sqrt(n))*(1+eta)**n
                assert bound<=2**(n*L+n//b+n%b)+1.e-8
            X=np.kron(X,C)
        assert h((1+sqrt(1-eta**2))/2)<=1/b+1.e-12
    eta=sqrt(2)-1
    print('Exact and fixed-fidelity rates at sqrt(2)-1, L=1:',1.5,1+h((1+sqrt(1-eta**2))/2))
    print('Weighted entrywise lower bound and block construction checked.')

def product_dual():
    # Nonorthogonal, symmetric binary signals at alpha=2. Compare the product
    # projective measurement with a known dual, and test random dual directions.
    rng=np.random.default_rng(123)
    def single(eta):
        a,b=(1+eta)/2,(1-eta)/2
        E=np.array([[sqrt(a),sqrt(b)],[sqrt(a),-sqrt(b)]])
        A=np.einsum('ij,ik->ijk',E,E)/2
        # Tangent in the nonnegative squared coordinates X,Y at (1,1) of
        # sqrt((a^2 X^2+6ab XY+b^2 Y^2)/2). This function is concave.
        z=sqrt(1-eta**2/2)
        Y=np.diag([a*a+3*a*b,b*b+3*a*b])/(2*z)
        assert abs(tr(Y)-z)<1.e-12
        return A,Y
    W=np.array([[1.,1.],[1.,-1.]])/sqrt(2)
    V=np.kron(W,W)
    for t in [0,.18,.5,.86,1]:
        for s in [0,.39,.74,1]:
            A,Y=single(t)
            B,Z=single(s)
            C=np.array([np.kron(i,j) for i,j in product(A,B)])
            val=np.linalg.norm(np.einsum('mi,kij,mj->mk',V,C,V),axis=1).sum()
            assert abs(val-tr(Y)*tr(Z))<1.e-12
            u=rng.random((500,4))
            u/=np.linalg.norm(u,axis=1)[:,None]
            assert np.linalg.eigvalsh(np.kron(Y,Z)-np.einsum('mk,kij->mij',u,C)).min()>-1.e-10
    print('Product measurement and dual agree at alpha=2. Checked 10000 dual directions.')

if __name__=='__main__':
    rates()
    pass_tests()
    transitions()
    exact_checks()
    product_dual()
    vals=run_lists()
    curve=vals[vals[:,1]==8]
    assert (curve[curve[:,0]<.48,2]>1-1.e-8).all()
    assert (curve[curve[:,0]>.49,3]<1-1.e-6).all()
