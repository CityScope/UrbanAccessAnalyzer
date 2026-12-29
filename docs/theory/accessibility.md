# Accessibility

Ease of reaching opportunities ([Hansen 1959](references.md#hansen); [Geurs & van Wee 2004](references.md#geurs); [Handy & Niemeier 1997](references.md#handy); [Páez et al. 2012](references.md#paez)). Size $O_j$, distance $d_{ij}$:

| Measure | Formula |
|---|---|
| nearest | $\min_jd_{ij}$ |
| cumulative | $\sum_{d_{ij}\le D}O_j$ |
| gravity | $\sum_jO_jf(d_{ij})$, $f$ decreasing |

This package uses a **tiered nearest** score: the best (quality, distance step) reached; counts are ignored. `isochrones.default_distance_matrix`, quality rank $i=0..K-1$, step $j=0..n-1$:

$$a_{ij}=1-\frac{i+j}{K+n-1}$$

Only quality ranks matter; unreached = 0. `grading.grade` instead gives $100(n-j)/n$ per place type, averaged by importance. `scoring.score_by_values` scores ordered categories $(n+1-\text{position})/n$.

**Example.** Cambridge schools with qualities 1.0 and 0.5, steps 400, 800, 1,200 m: rows 1, .75, .5 and .75, .5, .25.
