from probe import *
def test(path):
    G=matrix(ZZ,read_gram(path))
    f=Frame(G,*split(G))
    c=np.vstack([np.zeros((1,7),int),f.colours])
    name=path.stem
    print(name, "existing",Counter(Counter(map(tuple,c)).values()))
    print("perms", [p for p in permutations(range(3)) if Counter(map(tuple,c[:, list(p)+[i+3 for i in p]+[6]]))==Counter(map(tuple,c))])
    S=[np.vstack([np.zeros((1,24),int),k.sets]) for k in f.parts]
    parity=np.array([(-1)**v.bit_count() for v in range(4096)])
    pi=table(pack(f.P))
    def step(vectors,mode):
        names=np.unique(vectors,axis=0,return_inverse=True)[1].ravel()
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
            row=np.array([parity[t[b,:] & pi[:,None]].sum(axis=1) for t in S])
            col=np.array([parity[t & pi[b]].sum(axis=1) for t in S])
            if 'p' in mode:toadd.extend([row.prod(axis=0),col.prod(axis=0)])
            if 'w' in mode:toadd.extend(np.abs(row));toadd.extend(np.abs(col))
            if 't' in mode:
                for t in S:
                    a=np.arange(4096)
                    a2=(a^b)
                    mask=np.zeros((4096,4096),dtype=bool)
                    mask[a[:,None],t[a2]]=True
                    toadd.append(mask[a[:,None,None],t[b][None,None,:]^t[:,:,None]].sum(axis=(1,2)))
            names=np.unique(np.array(toadd).T,axis=0,return_inverse=True)[1].ravel()
        print(name,mode,bases,factors,"prod",degree)
    for mode in ('p','pw','t','pwt'):step(c,mode)
    for part in f.parts:
        R=[]
        for x,t in enumerate(part.sets,1):
            if x.bit_count()>2:continue
            shifts1=shifts(t,t)
            Y=matrix(GF(2),[[(a>>i)&1 for i in range(12)]for a in shifts1]).right_kernel_matrix()
            for h in Y.rows():
                R.append([int(x>>i&1)*v for i in range(12) for v in h])
        print(name,"rank", matrix(GF(2),R).rank())
if __name__=="__main__":test(INPUTS[int(sys.argv[1])])
