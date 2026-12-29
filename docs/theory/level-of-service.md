# Level of service

Ranked labels (A best). `population.level_of_service` compares **offer** with the **demand** that density calls for (`density_matrix`: density thresholds by averaging radius). Density at a radius is the minimum over it and smaller ones; better labels win.

$$\Delta=\text{index(demand)}-\text{index(offer)},\quad\text{index 0 = best}$$

$\Delta<0$: deficit. $\Delta>0$: surplus. Unknown or empty labels count as worst. Use labels of ≤2 characters. The matrix is a planning choice.

**Example.** A Cambridge cell demands A (0) and is offered C (2): $\Delta=-2$.
