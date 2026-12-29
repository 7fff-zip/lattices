# Notes on the construction algorithm

The [article](results/Full-automorphism-groups.pdf) proves fullness for all four sets of generators. The [standalone program](code/aut72.py) reproduces the computation. These notes follow the row convention and function names in the modular implementation. In the development workspace `sage -python code/certify.py` checks the saved groups using an alternative stabilizer bound.

Let $G$ be one of the four supplied Gram matrices. The output acts on
**columns**, so the required equation is $A^t G A=G$.
The construction uses **rows** internally and transposes the final generators.
Throughout, norm means squared length.

The argument has two parts. First we compute the stabilizer of an unordered
orthogonal decomposition of the real span into three subspaces. Then we give an exhaustive
bound on the possible images of this decomposition and find the exact orbit.
The group order is the product of those two sizes. No group order from a
catalogue enters the search.

## 1. Coordinates and exact short-vector enumeration

In `leech.py`, `split` uses orthogonal projection starting from the last 24
coordinates. It constructs integer matrices $B,F_0,F_1,F_2$ and checks

$$
  2G=B F B^t,\qquad F=\operatorname{diag}(F_0,F_1,F_2),\qquad
  |\det B|=2^{36}.
$$

Write $\Lambda_i=(\mathbb Z^{24},F_i)$. Thus our lattice is the row span
of $B$ in the triple of component lattices, with metric $F/2$.
Each $F_i$ is checked to be positive definite, even and unimodular.
The code $C$ spanned by the rows of $B$ modulo 2 has dimension 36.
Its integral preimage has the same index as the row lattice of $B$
and contains it, so they are equal.

The function `sections` extracts two subcodes supported on pairs of
components. It aligns their common third component, then takes a complement.
In the resulting binary bases $D_i$ it checks equality of the entire code with

$$
 C=\{((x,a)D_0,(x,b)D_1,(x,a+b)D_2)\mid x,a,b\in\mathbb F_2^{12}\}.
$$

In each component let $K_i$ be the kernel of projection onto the common
quotient coordinate $x$. Its integral preimage is
$N_i$. The metric of each component in the binary bases is checked to
have the form
$$
  D_i F_i D_i^t =
  \begin{pmatrix} * & P \\ P^t&0 \end{pmatrix}\pmod 2
$$
with the same nonsingular $P$ for all three. The original component
sublattices are exactly the three $2\Lambda_i$, with induced forms
$2F_i$. Their real spans $V_i$ form the unordered orthogonal decomposition
$\mathcal D$ of the article. The lattice intersections with the $V_i$
have orthogonal sum of index $2^{36}$ in the given lattice.

### Exhaustive integer bounds

`direct.triangular` performs fraction-free symmetric elimination. With
one-based indexing, let $p_i$ be leading principal minors, $p_0=1$,
and let $R$ be the resulting upper triangle with $R_{ii}=p_i$.
By completing squares the norm of $v$ is
$$
 \sum_i \frac{(p_i v_i+\sum_{j>i} R_{ij}v_j)^2}{p_i p_{i-1}} .
$$
At step $i$ the remaining allowance times $p_i$ is an integer $b$.
Indeed the norm already spent is the minimum over the first $i$ real
coordinates, whose denominator divides $p_i$ by the Schur complement
formula. For each integer $v_i$ the next budget is
$$
 (b p_{i-1}-(p_i v_i+\mathrm{shift})^2)/p_i .
$$
Only nonnegative budgets can lead to solutions.

`leech._enumerate` batches this recurrence for norm at most 4. It first
checks that the basis change returned by LLL is integral and unimodular.
The quality of this basis has no bearing on the search bounds.
Writing the shift as $p_i k+r$ with $0\le r<p_i$, we must try
$v_i=d-k$ for all $-m-1\le d\le m$, where
$m=\lfloor\sqrt{4p_{i-1}/p_i}\rfloor$. The only symmetry removed is
negation, by requiring the last nonzero entry to be positive.

The program bounds all fixed-width integer operations before use. In the
reduced basis $H$, every retained partial vector has a real completion
of norm at most 4, so $|v_j|\le 2\sqrt{(H^{-1})_{jj}}<633$ under
the checked limits. All entries of $R$ have absolute value at most
$10^7$. Even the rejected trial squares are bounded by
$(2\sqrt{p_i p_{i-1}}+2p_i)^2\le 1.6\cdot 10^{15}$.
After conversion back to the original component basis each vector entry
has magnitude below $10^4$, and each Gram entry below $10^6$.
The norm checks therefore use at most $24^2\cdot10^{14}$ in absolute
intermediate sums, well within signed 64-bit arithmetic. Matrix operations
in Sage use exact integers, rationals or finite fields.

Every component has just zero and 98,280 pairs of norm-4 vectors in the
enumeration. These are Leech lattice data. The argument below only needs
the verified data. Define $\mathcal S_i(x)$ to be the set of second coordinates
of residues of minimal vectors above $x$. The program checks that the
98,280 antipodal pairs have distinct residues, none has $x=0$, and
$|\mathcal S_i(x)|=24$ for every nonzero $x$.

For any vector supported on a single component the residue there vanishes,
so its norm in the rank-72 lattice is at least 8. For support on two
components the common coordinate $x$ vanishes. Each nonzero component has norm at
least 8 in its own metric, since it is in $N_i$, has no norm 4 and its
norm is divisible by 4. For the last assertion, the norm divided by 2
modulo 2 on $K_i$ is a linear function since the pairing vanishes.
The program checks that this function vanishes on a basis of each
$K_i$. For support on three components
the only potential norm below 8 is 6. This would require some
$a\in\mathcal S_0(x), b\in\mathcal S_1(x), a+b\in\mathcal S_2(x)$. The program checks every
one of the $4095\cdot24^2$ possibilities. Hence the minimum is 8.

## 2. The stabilizer of the decomposition

An isometry carrying one such decomposition to another acts by a permutation $p$
and three integral isometries between the corresponding component lattices.
It maps the subcodes supported on pairs of components to the corresponding
subcodes. Hence it maps $K_i$ to the corresponding kernel. Since all three
components have the same first coordinate, the induced actions on the
quotients agree. Thus its residue maps have the form
$$
  (x,y)\longmapsto (xA,\ yY+xB_i),\quad
  A P_{\rm target}Y^t=P_{\rm source},\quad B_0+B_1+B_2=0.
$$
The pairing determines $Y$ once $A$ is specified.

For each nonzero $x$ form the sets
$E_i(x)=\{a+b\mid a,b\in\mathcal S_i(x),a\ne b\}$.
The translations cancel in these differences. Their three sizes, three
pairwise intersection sizes, and triple intersection size give seven integers
which must match at $xA$ after permuting components.

* `linear_maps` extends the images of a binary basis one vector at a time.
  Each possible image is tested on its entire new coset of the previous
  span. Only zero has seven zero counts, so a successful linear map is injective.
  The basis order changes the work, never the candidates retained.
* `shears` tries every translation taking one 24-element set onto the
  other for each basis vector. It checks sums of pairs, then all 4,095
  nonzero vectors. The three maps $B_i$ must sum to zero.
* `Component.lift` uses 24 independent shortest vectors. Their residues
  determine their images up to signs. Inner products on the connected
  nonorthogonality graph determine all relative signs. The graph's
  connectivity, integrality, full Gram identity and specified residue
  action are checked. There is at most one lift up to a global sign in
  each component. All eight independent signs preserve the code.

All six permutations are considered. For a stabilizer computation the
pairs $(A,p)$ admitting lifts form a group. Once a subgroup $H_0$
of these is known, failure of a candidate $g$ excludes the whole
coset $H_0g$ by multiplication by inverses. The closure and the cosets
are recomputed when generators are added. The kernel consists of all
successful lifts at the identity pair, times the eight signs. The code
outputs generators for this kernel and lifts of generators of the
projected group. This gives generators and the order of the stabilizer.
For two different decompositions, `transporter` searches for
one successful lift or exhausts all candidates.

## 3. Why the number of possible projection types is small

### The needed spherical moments

Here is a short derivation to avoid depending on a lattice identification.
For each of our rank-24 forms take one unit vector $u$ from each
shortest line, dividing the original length by 2 in Euclidean coordinates.
Two distinct lines have inner product in
$\{0,\pm1/4,\pm1/2\}$ by integrality and the minimum applied to sums
and differences. The polynomial
$$
  k(t)=(64t^5-20t^3+t)/45
$$
takes value 1 at 1 and vanishes on all those inner products.
The polynomials $k(\langle u,z\rangle)$ on the unit sphere, made
homogeneous of degree 5 using $\langle z,z\rangle=1$, form an
interpolation basis for homogeneous quintics. Their evaluation matrix is
the identity and their number equals $\binom{28}{5}=98280$.

For unit $u$ and arbitrary $v$, normalized spherical integration gives
$$
 \int k(\langle u,z\rangle)\langle v,z\rangle^5\,dz
 =\langle u,v\rangle^5/98280.
$$
This follows by summing pairings of the linear forms in each even
moment of degree $2r$ and dividing by $24\cdot26\cdots(24+2r-2)$.
That rule follows by writing a standard Gaussian as independent radius and
uniform direction and expanding its moment generating function.
Fifth powers span the quintics. Interpolating one of two quintics therefore
shows that their product integrates to its average over the lines. Products
span degree 10, and lower even degrees follow by multiplying by powers
of $\langle z,z\rangle$. Odd moments cancel over antipodal pairs.
This proves the spherical 11-design property used here. The same
property is stated in [Dursthoff, Example 5.17](https://www.math.rwth-aachen.de/~David.Dursthoff/DursthoffThesis.pdf#page=77).

### Spectral restriction

For the image of any initial summand, use a row parametrization
$$
   W(x)=(xT_0,xT_1,xT_2),\qquad x\in\Lambda,
$$
where $\Lambda$ is the source rank-24 component. Its induced norm is
twice the source norm, and each $T_i$ is integral. Write $T_i^*$ for
the metric adjoint. For row maps from form $h$ to form $F_i$ this
is $T_i^*=F_i T_i^t h^{-1}$, integral by unimodularity. Then
$$
   S_i=T_iT_i^*\succeq 0,\qquad S_0+S_1+S_2=4I.
$$
For $x$ of norm 4 put $q_i=\|xT_i\|^2/2$, using the component metric.
The support analysis in Section 1 shows that, up to permutation, the
possible triples are $(0,0,8),(0,4,4),(2,2,4),(2,3,3)$.

Fix one $S=S_i$, and let $u=x/2$ on the unit sphere, so
$q=2\langle uS,u\rangle$. For a unit eigenvector $v$ belonging to
$0<\lambda<4$, every shortest vector satisfies
$$
  \langle u,v\rangle^2(q-2)(q-3)(q-4)=0.
$$
Indeed, at the endpoints 0 and 8 the vector $u$ belongs to the
0- or 4-eigenspace. The expression has degree at most 8, so its spherical
integral vanishes too.

For clarity, let $p_j=\operatorname{tr}(S^j)$ and $h_r$ be the
$r$-th moment of the associated quadratic form on a standard Gaussian.
Expansion of $\det(I-2tS)^{-1/2}$ gives
$$
 h_0=1,\qquad
 h_r=\sum_{j=1}^r 2^{j-1}\frac{(r-1)!}{(r-j)!} p_j h_{r-j},\qquad
 \mathbb E(q^r)=\frac{h_r}{12\cdot13\cdots(11+r)} .
$$
Weighting the spherical measure by $24\langle u,v\rangle^2$ gives
the same formula in dimension 26 with two additional copies of
$\lambda$. In Gaussian coordinates the extra squared coordinate
multiplies the generating function by $(1-2t\lambda)^{-1}$, and
the radius moment shifts the denominator to start at 13. Thus the
weighted integral of $(q-2)(q-3)(q-4)$ is a cubic in $\lambda$,
with the original traces fixed and leading coefficient
$48/(13\cdot14\cdot15)$. There are at most three distinct interior
eigenvalues.

Each eigenvalue is an algebraic integer with all conjugates in $[0,4]$.
A root $z$ of $z+z^{-1}=\lambda-2$ is an algebraic integer with all
conjugates on the unit circle, hence a root of unity. Indeed its powers
have bounded degree and bounded integral minimal-polynomial coefficients,
so two powers must agree. For a primitive root of order $n>2$, the real
orbit has size $\varphi(n)/2$ since inversion pairs the roots.
Consequently $\varphi(n)\le 6$, and $n\le72$ by
$\varphi(n)^2\ge n/2$, seen prime power by prime power.

`spectra.py` enumerates **all 34,355** multisets of total dimension 24
subject to this restriction, including arbitrary endpoint multiplicities.
It computes the traces by expanding $(2+z+z^{-1})^k$ and summing powers
of primitive roots by Möbius inversion. The first six moments must annihilate
$q(q-2)(q-3)(q-4)(q-8)$. Lagrange interpolation at the five allowed
values must give even nonnegative integer counts on the 196,560 vectors.
The seven surviving spectra are below. Superscripts indicate multiplicity.

| Spectrum | Trace |
|---|---:|
| $0^{24}$ | 0 |
| $1^{24}$ | 24 |
| $4^8,0^{16}$ | 32 |
| $2^{16},0^8$ | 32 |
| Both roots of $t^2-3t+1$, each 12 times | 36 |
| $2^{24}$ | 48 |
| $4^{24}$ | 96 |

The three traces sum to 96. This leaves exactly the five cases below.

## 4. Enumeration of possible subspaces in `axes.py`

For each image $W$ the isometry $s_W$ negating $W$ and fixing
the orthogonal complement belongs to the group, by conjugating a
coordinate sign. More generally, if the rows of $X$ in the original
basis have Gram matrix $2h$ with $h$ integral unimodular, this map is
$$
 s_W=I-GX^t h^{-1}X .
$$
It is integral. In component coordinates its block from $j$ to $k$
is $\delta_{jk}I-T_j^* T_k/2$. The program checks each constructed
subspace against the input, including its projection traces, its involution,
and primitivity. For the latter, any index in the saturation must have
square dividing $2^{24}$, so rank 24 modulo 2 suffices.

### Traces 0, 0, 96

The image lies in one component. The three original summands give all
such subspaces.

### Traces 0, 48, 48

Write $i$ for the zero position and $j,k$ for the others. Both
nonzero maps have $T T^*=2I$. In those two components the subspace
is the graph of the real isometry $U=T_j^{-1}T_k$.
The involution negating the graph acts by
$(v,w)\mapsto(-wU^{-1},-vU)$. It carries $2\Lambda_j$ onto
$2\Lambda_k$, so $U$ is an integral isometry. The unused component
is fixed pointwise, forcing the common quotient action to be the identity.

The function `swaps` lists all such exchanges in the already computed
stabilizer, modulo signs. For each, the two graphs have lattice bases
$(0,N,\pm NU)$ in the order $i,j,k$, where $N$ is a basis matrix
of $N_j$. Indeed, in a word supported on this pair the two first
coordinates vanish and the second coordinates agree. The isometry $U$
preserves these coordinates on $K_j$.

### Traces 24, 24, 48

After parametrization by the component $j$ with trace 24 the triple has
the form $(xR,x,xU)$ in order $i,j,k$, with $U$ an integral isometry
and $RR^*=2I$. This uses unimodularity and the fact that the trace-24
projection has $TT^*=I$. The code implies that $U$ preserves the
quotient coordinate on every vector. Thus its residue map is
$(x,y)\mapsto(x,y+xB)$ since the pairing forces the identity on the
second coordinate when $x=0$. The inverse has the same binary form.
Exchanging $j,k$ by $U,U^{-1}$ preserves the code since the two terms
$xB$ cancel.
Consequently `swaps` already contains every required $U$.

The other two entries determine the first residue uniquely, because
the code has no word supported on just one component. The function
`similarities` solves for $r=R\bmod 2$. The image of $R$ contains
$2\Lambda_i$ by the adjoint identity, and has index $2^{12}$
by determinants. It is the full preimage of the 12-dimensional row
space of $r$. Let $J$ be a basis matrix of this preimage. Writing
$R=VJ$, we now want an integral isometry from $F_j$ to
$JF_iJ^t/2$. We use the quotient map induced from $\Lambda_i$ and
choose a basis of its kernel to give the original pairing $P$.
The maps induced on the quotient and the kernel are both the identity.
Section 2 enumerates the remaining possibilities for the residue map.
The program tries both independent relative signs.

### Traces 24, 36, 36

First put the isometric coordinate at position 0. Write the triple as
$(x,xT,xS)$. If $A=TT^*$, then $A^2-3A+I=0$ and
$SS^*=3I-A$. Put $D=A-I$. Then
$$
 D^*=D,\qquad D^2=D+I,\qquad D^{-1}=D-I,\qquad
 T=DU,\quad S=(D-I)V
$$
for integral isometries $U,V$ to the other two components. Indeed
$D^2=A$ and $(D-I)^2=3I-A$.

**Recovering the possible identifications.** Let $\pi_i$ denote the
quotient map in component $i$. For every $x$ the code gives
$\pi_1(xT)=\pi_0(x)=\pi_2(xS)$. In particular $T$ sends
$K_0$ into $K_1$. Its adjoint sends $(0,y)$ in component 1 to
$(0,y)$ in component 0. This follows by pairing with arbitrary $x$ and using
$\pi_0(x)P y^t$. Thus $D$ preserves $K_0$ and acts on the
quotient by a matrix $a$ satisfying $a^2+a+I=0$ over the binary field.
The quotient actions of $U,V$ are respectively $a^{-1}$ and $a$.

Consider the three-cycle with isometries $U,U^{-1}V,V^{-1}$ on the
successive summands. Each has the same quotient action $a^{-1}$, hence
the same action on the kernels. This preserves the subcode of triples with
zero quotient. Identifying the components by $U,V$, the cyclic
permutation also preserves the graph
$(x,xD,x(D-I))$ modulo 2, by $D(D-I)=I$ and
$(D-I)^2\equiv D\pmod2$. This graph maps onto the quotient,
so together with the subcode for $x=0$ it spans the code. The
three-cycle therefore belongs to the stabilizer.

The function `quadratic_axes` takes every such projected cycle and
every lift modulo signs. The first map and the inverse of the last
give $U,V$. If this list is empty, the case is impossible in **any**
position since we could relabel the argument cyclically. Otherwise one
fixed cycle carries the complete position-0 list to both other positions.

**Recovering the operator.** With the three copies identified, the
residue graph lies in the subcode where the three entries sum to zero.
For each lift considered, the program checks that this subcode has
dimension 24 and projects bijectively to the first component. Its
second coordinate determines $D\bmod2$ uniquely.

For a norm-4 vector $x$ write $b_x=(xD,x)$. The two remaining
component norms are $4+b_x$ and $8-b_x$. Both are positive even
integers at least 4. The residue of a vector of norm at most 8 contains
a norm-4 vector exactly when the vector itself has norm 4. Otherwise the
half-sum and half-difference with such a representative would be two
nonzero lattice vectors with total norm at most 6. Thus $b_x$ is 0
if the first of the two residues is shortest, 4 if the second is shortest,
and 2 otherwise.

These values fix the operator uniquely. Over the 98,280 representatives
the fourth-moment formula of Section 3 gives
$$
 F_0\sum_x b_x x^t x = 2520\big(2D+12I\big).
$$
Here $2520=98280\cdot16/(24\cdot26)$ and $\operatorname{tr}D=12$
from its two conjugate eigenvalues. The program solves this equation
and checks integrality, self-adjointness, the residue map and the
quadratic equation. Both signs in each of the two other positions are
tried independently.

### Traces 32, 32, 32

Each $S_i$ is either four times an orthogonal projector of rank 8 or
twice one of rank 16. The following argument handles all mixtures.

* If all three are four times rank-8 projectors, their images are
  mutually orthogonal since the projectors sum to identity. Hence
  $T_j^* T_k=0$ for distinct indices. The involution $s_W$ is block diagonal,
  with a negative eigenspace of dimension 8 in each block. It is an
  element of the computed stabilizer.
* If just one has rank 8, both other operators vanish on its
  image and act by 2 on the orthogonal complement. Two operators of
  rank 8 would force the third to have rank 8 as well.
  In the mixed case choose $j$ with $\operatorname{rank} S_j=16$.
  The image $s_W V_j$ has zero projection on the summand with
  $\operatorname{rank} S_i=8$ and projection map $2I-T_j^*T_j$ on $V_j$.
  This map is twice a rank-8 projector. The three traces would be
  0, 32 and 64, which Section 3 excluded.
* If all three are twice rank-16 projectors, put $P_i=I-S_i/2$.
  These are mutually orthogonal rank-8 projectors summing to identity.
  For the image $s_W V_j$, the projection maps are
  $2I-T_j^*T_j$ and $-T_j^*T_k$ for $k\ne j$.
  The first is twice a rank-8 projector. For the others,
  $T_j^* S_k T_j$ is four times a rank-8 projector, since
  $T_j/\sqrt{2}$ identifies the complement of the image of $P_j$
  isometrically with its image, and $(I-P_j)(I-P_k)$ has rank 8.
  Thus $s_W$ would send the initial decomposition to a triple of
  subspaces in the first case above.

For the first case, `block_involutions` lists the possible quotient
actions squaring to identity with trivial component permutation.
Existence of a blockwise involution with all three traces 8 is invariant
under conjugation by component-preserving lifts. A whole orbit can be
discarded when the representative has no such lift. On every surviving
orbit the program enumerates the lifts at **each** element, checks the
squares, and chooses signs so the traces are 8. The integral negative
eigenspaces span the required subspaces.

Only L2 has an orthogonal triple arising from these block diagonal
involutions. Its largest individual difference set has size 63.
For the original decomposition the maximum is 258. This size is an
isometry invariant of a decomposition, so the two cannot be in the same orbit.
The program tests every such triple and stops if one is reachable. This
rules out the last case for these inputs.

## 5. From the orbit to the full group

The list contains every possible image of each initial summand.
The code enumerates every pairwise orthogonal triple from this list.
For a triple with stacked basis matrix $W$ in the ambient coordinates
the new embedding matrix is $2BW^{-1}$, with new component forms
$W_i F W_i^t/4$. It is checked against the same original Gram matrix.

For each generator, conjugation on the involutions $s_W$ gives an exact
permutation of the subspaces. The code starts with the entire
stabilizer and adds involutions that enlarge the orbit of the decomposition.
For every triple still outside the orbit it computes an isometry to
that triple by Section 2 or proves none exists. The orbit is recomputed
after each addition. For all rejected triples the largest difference set
has size 63 in place of 258.

| Input | Projected candidates | Liftable | Kernel with signs | Stabilizer | Orthogonal triples | Orbit size | Full order |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gamma72 | 93,600 | 46,800 | 8 | 374,400 | 14 | 14 | 5,241,600 |
| L1 | 1,200 | 1,200 | 32 | 38,400 | 5 | 3 | 115,200 |
| L2 | 1,440 | 1,440 | 8 | 11,520 | 6 | 5 | 57,600 |
| L3 | 90 | 90 | 8 | 720 | 5 | 5 | 3,600 |

If an arbitrary automorphism carries the original decomposition to a particular
triple, the generated group contains some element doing the same. Their
quotient stabilizes the original decomposition, and the full stabilizer is
already generated. Thus every automorphism belongs to the output group.
Orbit–stabilizer gives the final column.

As an external cross-check only, the Gamma72 result agrees with the
order of the group in [Nebe, Theorem 6.2](https://arxiv.org/pdf/1212.0865#page=25),
namely $2\cdot |\mathrm{SL}_2(25)|\cdot|\mathrm{PSL}_2(7)|=5\,241\,600$.

## 6. Independent order check

`verify.py` reads only the inputs and the saved results. It checks every
matrix over the integers and uses GAP to compute the order of the group
generated by their reductions modulo 3. This reduction is faithful. The
integral isometry group of a positive definite form is finite since the
columns have bounded norms. A nontrivial kernel would contain an element
of prime order $p$ of the form $I+3^r M$, with $r\ge 1$ and
$M\not\equiv0\pmod 3$. For $p\ne 3$, expanding its $p$-th
power modulo $3^{r+1}$ contradicts this. For $p=3$ expand modulo
$3^{r+2}$ instead. The order check validates the **generated** group.
The exhaustive argument in Sections 1–5 supplies the upper bound.
