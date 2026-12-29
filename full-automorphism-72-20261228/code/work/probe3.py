from probe import *
from leech import binary
from glue import candidates
from axes import block_involutions,I,E
G=matrix(ZZ,read_gram(INPUTS[0]))
f=Frame(G,*split(G))
H=Stabilizer(f)
base=[27,641,1474,15,34,321,1,2,4,64,128,2048]
c=np.vstack([np.zeros((1,7),int),f.colours])
longest=0;bad=None
for action in candidates(f,f):
  if action[1]!=(0,1,2) or action in H.actions: continue
  a=action[0]
  ident=table(a)
  k=next(i for i,v in enumerate(base) if ident[v]!=v)
  if k>longest or bad is None:
    print("prefix",k,a)
    bad=a;longest=k
  if k==6:break
X=table(bad)
Y=table(pack((f.Pi*binary(bad).inverse()*f.P).T))
print("counterexample",bad,"X(base)",X[base],"Y",Y[list(UNITS)])
print("colour preserved",np.array_equal(c[X],c))
for i,part in enumerate(f.parts):
  print("shears",shears(part.sets,part.sets,X,Y))
  for x in range(1,10):
    print(x,X[x],shifts(Y[part.sets[x-1]],part.sets[X[x]-1]))
G=matrix(ZZ,read_gram(INPUTS[2]))
f=Frame(G,*split(G))
H=Stabilizer(f)
blocks=[f.isometry(f,(0,1,2),z) for z in block_involutions(H)]
signs=list(H.generators())[:3]
for g in H.generators():
  gi=g.inverse()
  print("perms",[[s.index(gi*v*g)for v in s]for s in (signs,blocks)])
