from probe import *
def finer(path):
    G=matrix(ZZ,read_gram(path))
    f=Frame(G,*split(G))
    c=np.vstack([np.zeros((1,7),int),f.colours])
    name=path.stem
    S=[np.vstack([np.zeros((1,24),int),k.sets]) for k in f.parts]
    parity=np.array([(-1)**v.bit_count() for v in range(4096)])
    pi=table(pack(f.P))
    ws=np.array([parity[t & pi[:,None]].sum(axis=1) for t in S]).prod(axis=0)
    print(name,"self",Counter(ws))
    print("order variables")
    def step(vectors,mode,start):
        names=np.unique(vectors,axis=0,return_inverse=True)[1].ravel()
        span=[0]
        degree=1
        bases=[];factors=[]
        while len(span)<4096:
            values,cnt=np.unique(names,return_counts=True)
            in_span=np.zeros(4096,dtype=bool);in_span[span]=True
            scores=cnt[names].copy();scores[in_span]=10000
            b=np.argmin(scores) if bases or start==0 else start
            degree*=scores[b]
            bases.append(int(b));factors.append(int(scores[b]))
            toadd=[names,names[np.arange(4096)^b]]
            for v in ([s^int(b) for s in span] if 'a' in mode else [b]):
                row=np.array([parity[t[v,:] & pi[:,None]].sum(axis=1) for t in S])
                col=np.array([parity[t & pi[v]].sum(axis=1) for t in S])
                if 'p' in mode:toadd.extend([row.prod(axis=0),col.prod(axis=0)])
                if 'w' in mode:toadd.extend(np.abs(row));toadd.extend(np.abs(col))
            span=span+[s^int(b) for s in span]
            names=np.unique(np.array(toadd).T,axis=0,return_inverse=True)[1].ravel()
            if np.max(np.bincount(names))==1:break
        print(name,mode,bases,factors,"prod",degree)
    for mode in ('w','pw','pwa'):
        step(c,mode,0)
    if name=='Gamma72':
        for b in [np.flatnonzero(c[:,0]==v)[0] for v in [177,179]]:
            step(c,'pw',b)
    if name=='L1' or name=='L2':
        counts=Counter(map(tuple,c))
        for t,n in counts.items():
            if n>1 and (600 if name=="L1" else 480)%n==0:
                x=np.flatnonzero(np.all(c==t,axis=1))[0]
                step(c,'',x)
if __name__=="__main__":finer(INPUTS[int(sys.argv[1])])
