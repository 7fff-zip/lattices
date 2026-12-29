import os,sys
sys.path.insert(0,"code")
from batch import prepare_sage,INPUTS
prepare_sage()
from sage.all import ZZ, matrix, GF
from glue import Frame,shifts,shears,basis_order,Stabilizer
from leech import split,table,UNITS,pack,int_array
from direct import read_gram
from collections import Counter
import numpy as np
from itertools import permutations
def investigate(path):
    G=matrix(ZZ,read_gram(path))
    f=Frame(G,*split(G))
    c=np.vstack([np.zeros((1,7),int),f.colours])
    name=path.stem
    print(name, "existing",Counter(Counter(map(tuple,c)).values()))
    def step(names,anchor=[]):
        names=np.unique(names,axis=0,return_inverse=True)[1].ravel()
        span=[0]
        degree=1
        bases=[];factors=[]
        while len(span)<4096:
            values,cnt=np.unique(names,return_counts=True)
            in_span=np.zeros(4096,dtype=bool);in_span[span]=True
            scores=cnt[names].copy()
            scores[in_span]=10000
            b=np.argmin(scores)
            degree*=scores[b]
            bases.append(int(b));factors.append(int(scores[b]))
            span=span+[s^int(b) for s in span]
            toadd=[names,names[np.arange(4096)^b]]
            for a in anchor:toadd.extend([a[b,:],a[:,b]])
            names=np.unique(np.array(toadd).T,axis=0,return_inverse=True)[1].ravel()
        print(name,"base",bases,factors,"prod",degree)
    step(c)
    w=[]
    u=table(pack(f.P))
    for part in f.parts:
        h=np.zeros((4096,4096),dtype=np.int8)
        h[np.arange(1,4096)[:,None],part.sets]=1
        for bit in UNITS:
            h=h.reshape(4096,-1,2,bit)
            a,b=h[:,:,0].copy(),h[:,:,1].copy()
            h[:,:,0],h[:,:,1]=a+b,a-b
        w.append(np.abs(h.reshape(4096,4096)[:,u]))
    g=w[0].astype(np.int32)*625+w[1].astype(np.int32)*25+w[2]
    h=g.astype(np.int64)*15625+g.T
    z=np.sort(h,axis=1)
    print(name,"edges",Counter(np.unique(z,axis=0,return_counts=True)[1]))
    step(c,[g])
    edge=np.unique(z,axis=0,return_inverse=True)[1].ravel()
    step(np.column_stack([c,edge]),[g])
    print(name,"permutation test")
    for p in permutations(range(3)):
        d=w[p[0]].astype(np.int32)*625+w[p[1]].astype(np.int32)*25+w[p[2]]
        print(p, np.array_equal(np.bincount(g.ravel()),np.bincount(d.ravel())),np.array_equal(np.sort(np.bincount(g[1])),np.sort(np.bincount(d[1]))))
    if name=="L1":
        from axes import swaps,block,preimage,K
        H=Stabilizer(f)
        for i,j,k,U in swaps(H):
            C=f.B.change_ring(K).row_space().basis_matrix()
            A,B,D=(block(C,t) for t in (i,j,k))
            rows=(B*U.change_ring(K)+D).left_kernel().basis_matrix()
            r=(rows*B).inverse()*(rows*A)
            J=preimage(r)
            F=(J*f.F[i]*J.T /2).change_ring(ZZ)
            Y=(J.change_ring(K)*f.D[i].inverse())[:,:12]
            N=Y.left_kernel().basis_matrix()
            from sage.all import identity_matrix
            from leech import Component
            M=Y.solve_left(identity_matrix(K,12))
            N=(M*F.change_ring(K)*N.T).solve_right(f.P).T*N
            target=Component(F,M.stack(N))
            print(name,"R test d",Counter(len({int(a^b) for a in t for b in t})-1 for t in target.sets))
if __name__=='__main__':investigate(INPUTS[int(sys.argv[1])])
