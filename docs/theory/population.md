# Population within reach

$$C(D)=\sum_in_i\,[d_i\le D]$$

$n_i$: population of cell $i$; $d_i$: distance to the nearest place. Join `AccessibilityAnalyzer.to_h3` or `to_level` with pyCensus population.

- `population.filter_population_by_streets`: keeps people near streets, rescaled to the total.
- `population.density`: people/km²; `raster_ops.buffer_mean` averages over a disk $\rho_i=\sum_{k}n_k/|disk|$. Low at raster borders.
- Cells take the best edge (`method="max"`): optimistic.

**Example.** Cambridge cells of 500, 300, 200 people at 250, 650, 1,500 m: $C(400)=50\%$, $C(800)=80\%$.
