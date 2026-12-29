# Walking and decay

Distances convert to time as $t=d/v$. Comfortable adult speed is about 1.3-1.5 m/s ([Bohannon 1997](references.md#bohannon)); many walk slower. Acceptable distance varies with purpose and person ([Yang & Diez-Roux 2012](references.md#yang); [El-Geneidy et al. 2014](references.md#elg)).

`scoring.elasticity_based_score`, elasticity $e<0$ (% score change per % distance), reference $x_0$:

$$q(x)=(x/x_0)^e$$

$q>1$ below $x_0$ when $e<0$: cap if needed. With `[lower_bound, e]` pairs $q=\exp\int_{x_0}^xe(s)/s\,ds$, continuous at the bounds. With a function: $q=\exp\int_{x_0}^xe(s)/s\,ds$. `elasticity_from_linear_decay`: $e=-kp/(1-kp)$ for $1-kx$ at $p$.

**Example.** In Cambridge, 400 m at 1.2 m/s is 5.6 min. With $x_0=300$, $e=-1$: $q(600)=0.5$.
