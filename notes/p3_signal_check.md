# Signal check: why pilot AP is near chance (P3)

**Short answer:** the original generator gives neighborhood-based methods almost no signal. Its edges are independent given class and social weight, so clustering is only as high as edge density. Most hidden friendships have no common neighbor, which leaves them tied with most non-edges. Adding triadic closure (branch `p3-predictors`, `--closure 0.5`) raises AP for the three neighborhood methods 14–26 times above chance on the same school.

All numbers are for `data/example_school` (seed 42, hub weight 1) with a uniform 10% mask (307 of 3066 friendships hidden, mask seed 123; identical to `data/masks/example_school_random_mask`). That leaves 121,991 candidate pairs.

## 1. Clustering

| | original | closure 0.5 |
|---|---|---|
| Global clustering coefficient (transitivity) | 0.041 | 0.159 |
| Average local clustering | 0.040 | 0.238 |
| Edge density | 0.0246 | 0.0245 |

In the original model, two friends of a student are connected with roughly the model's pair probability, about 0.068 within a class and 0.008 across. Weighted by how often a student's two friends share a class, that gives about 0.04, which matches the measured value. Clustering is no higher than the model's base connection rates, so the model has no triangle-forming effect for common neighbors to detect. Real school friendship networks typically show clustering well above density.

## 2. Random-scorer baseline

- Share of candidates that are hidden edges: 307 / 121,991 = **0.00252**. A constant scorer gets exactly this AP under the tie-aware evaluation in `repeat.py`.
- AP of a uniform random scorer (200 seeds, same evaluation): mean **0.00262**, standard deviation 0.00035, range 0.00225–0.00610.

The 36 pilot APs for `example_school` range from 0.0022 to 0.0041. 32 of them are above the random-scorer mean, but only 6 exceed it by more than 3 standard deviations (0.0037), and none by more than about 4. The neighborhood methods do slightly better than chance, but only slightly.

## 3. Common-neighbor scores: hidden edges vs. non-edges

| | original | closure 0.5 |
|---|---|---|
| Mean CN, hidden edges | 0.430 | 1.671 |
| Mean CN, non-edges | 0.241 | 0.240 |
| Ratio | 1.78 | 6.96 |
| Hidden edges with CN = 0 | 65.1% | 15.3% |
| Non-edges with CN = 0 | 79.4% | 80.9% |
| Hidden share among pairs with CN ≥ 1 | 0.0042 | 0.0111 |
| CN distribution of the 307 hidden edges | 0: 200, 1: 84, 2: 21, 3: 2 | 0: 47, 1: 109, 2: 82, 3: 39, 4: 27, 5: 3 |

In the original school, hidden edges have somewhat more common neighbors on average. But two-thirds have none, and the pairs with CN ≥ 1 still number about 25,000 and are only 0.42% hidden edges. CN-based ranking therefore does little better than chance (pilot AP is 1.2× baseline).

## 4. Effect on results (fresh `repeat.py` run)

Mean AP over 3 repeats as a multiple of the random baseline (`results/repeat_closure50.csv`):

| school, uniform mask | CN | Jaccard | Adamic–Adar | Pref. attachment |
|---|---|---|---|---|
| example_school (hub 1), original | 1.2× | 1.2× | 1.3× | 1.1× |
| example_school (hub 1), closure 0.5 | 16.9× | 22.7× | 25.6× | 2.1× |
| medium_school (hub 2), original | 1.7× | 1.5× | 1.9× | 1.6× |
| medium_school (hub 2), closure 0.5 | 18.2× | 24.1× | 28.3× | 2.3× |
| high_school (hub 5), original | 10.8× | 3.8× | 12.0× | 5.1× |
| high_school (hub 5), closure 0.5 | 17.7× | 16.8× | 26.4× | 4.6× |

In the original schools, any signal came mostly from degree heterogeneity. Only the hub-weight-5 school stands clearly above chance, and there the gain shows up mainly in hub-focused masking. With closure, the three neighborhood methods clearly beat preferential attachment, and the masking rule changes the method ranking. For example, Jaccard is best under low-degree-focused masking (25.8× on hub 1, 34.3× on hub 5), while Adamic–Adar is best under uniform and hub-focused masking.

## Caveats and open decisions for the group

- `--closure 0` (the default) reproduces the existing schools byte for byte, so the current data and pilot stay valid. Nothing is merged to `main`.
- Closure adds edges only between students who already share a friend. At hub weight 5, the base model then has fewer edges to spread among non-hubs, which leaves **20 isolated students** at closure 0.5 (3 at hub 2, 0 at hub 1; none in the original schools). Isolated students score 0 under every method.
- The closure level 0.5 was chosen as a moderate value, not fitted to data. Global clustering is 0.11 at c = 0.3 and 0.23 at c = 0.7 (hub 1).
- With 6 schools, `repeat.py` assigns different seeds to repeats 2–3 than the 3-school pilot did. Repeat-1 rows for the original schools match the pilot exactly.
