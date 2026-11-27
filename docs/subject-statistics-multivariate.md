# Reading the multivariate subject statistics

`gmri stats multivariate` tests whether a variable goes along with a
**combination of components**, rather than with one component at a time as
`gmri stats` does ([subject-statistics.md](subject-statistics.md)). For each
variable it tests every combination of the model's components: 1, 2, 3, 1+2,
1+3, 2+3 and 1+2+3 for a rank-3 model. It writes these tables to
`<output-dir>/statistics/`:

- `<model>__subject_stats_multivariate_primary.csv`: the primary variables,
  each adjusted for the other primary variables.
- `<model>__subject_stats_multivariate_clinical.csv`: each clinical variable,
  adjusted for all primary variables. It is only written when clinical
  columns are given.

The variables, subjects and adjustments are the same as in `gmri stats`, and
its tables are unchanged. The command line is described in
[cli.md](cli.md#gmri-stats-multivariate).

## 1. What is tested

For a combination S of components and a variable X, one multivariate linear
model is fitted, with the coefficients of the components in S as a joint
response:

```
[c1, c2] ~ X + diagnosis + sex + age
```

The test asks: "once the covariates are accounted for, does X go along with
the coefficients of these components, taken together?". It is a MANCOVA
with Pillai's trace as the statistic, and its p-value comes from
Freedman–Lane permutations, as in `gmri stats`. A subject's coefficients are
permuted together, so the correlation between components is kept.

Two properties follow:

- **No signal is lost between components.** An effect can be weak in each
  component and strong in their combination. In the example below, X raises
  component 1 and lowers component 2 on top of a large fluctuation the two
  share. Neither component is significant alone, but their difference tracks
  X closely, and the combination 1+2 is significant.
- **The arbitrary scale of components does not matter.** Rescaling, flipping
  the sign of or reordering components leaves the test unchanged.

A combination tests the null hypothesis that *none* of its components goes
along with X. A combination with one component is the same test as the row
of that component in `gmri stats`, with the same p-value before correction.

## 2. Reading a combination

A significant combination means that **at least one** of its components goes
along with X. It does not mean that all of them do. Three columns say more:

- **`min_true`**: a lower bound on how many components of the combination
  truly go along with X, valid for all combinations of the variable at once.
  `min_true = 2` for 1+2 means both components do.
- **Smallest significant combinations.** If 1+2 is significant but neither 1
  nor 2 is, the signal is in components 1 and 2, but the data cannot say
  which of them (`min_true = 1`). That is the typical result for an effect
  spread over correlated components. The terminal output lists these
  smallest significant combinations.
- **The direction.** For a numerical variable or a two-level factor,
  `std_weight_<k>` shows how the components combine. The combination is
  scaled so that it rises with X, or from the reference level to the other
  level. `structure_r_<k>` shows how much each component follows that
  combination on its own.

Weights and structure correlations can disagree, and both are informative.
A component can carry a large weight but a structure correlation near 0. It
then matters only together with the others, for example by cancelling a
fluctuation they share. With few subjects per component the weights are
unstable, so read them as a description, not as a finding.

### Example

A clinical variable `x` that raises component 1 and lowers component 2, in
40 subjects of a rank-3 model (selected columns):

| components | pillai | p_perm | p_closed | significant | min_true | std_weight_1 | std_weight_2 | structure_r_1 | structure_r_2 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.087 | 0.074 | 0.211 | False | 0 | 1.00 | | 1.00 | |
| 2 | 0.000 | 0.999 | 0.999 | False | 0 | | −1.00 | | −1.00 |
| 3 | 0.001 | 0.843 | 0.982 | False | 0 | | | | |
| 1+2 | 0.648 | 0.0001 | 0.0001 | True | 1 | 2.73 | −2.54 | 0.37 | −0.00 |
| 1+3 | 0.087 | 0.211 | 0.211 | False | 0 | 0.99 | | 1.00 | |
| 2+3 | 0.001 | 0.982 | 0.982 | False | 0 | | −0.07 | | −0.01 |
| 1+2+3 | 0.651 | 0.0001 | 0.0001 | True | 1 | 2.73 | −2.54 | 0.37 | −0.00 |

1+2 is the smallest significant combination. Its weights show that x goes
along with component 1 minus component 2. Component 2 alone does not follow
x (structure r ≈ 0); it matters only together with component 1. Adding
component 3 adds nothing (Pillai 0.651 against 0.648).

## 3. Error control

Each variable is one **family** of tests, one per combination. Two levels of
correction are applied:

1. **Which variables.** Each variable's test of all components
   (`size` = the number of components) is corrected over the variables of
   the table with the Benjamini–Yekutieli procedure (`family_p_fdr`). A
   variable with `family_p_fdr` ≤ `--alpha` is *selected*. Benjamini–Yekutieli
   holds under any dependence between the variables' tests, which share the
   same coefficients. The price is a stricter threshold than
   Benjamini–Hochberg, by a factor of 1.8 for 3 variables and 2.3 for 5.
2. **Which combinations, within a selected variable.** Closed testing
   adjusts each combination's p to the largest p of the combinations that
   contain it (`p_closed`). This controls the familywise error over all
   combinations of the variable. The level is `alpha_within` = α·R/(m·H_m),
   for R selected variables out of m, with H_m = 1 + 1/2 + … + 1/m
   (Benjamini & Bogomolov 2014). It is the same for every variable of a
   table.

A combination is `significant` when its variable is selected and
`p_closed` ≤ `alpha_within`. A selected variable's test of all components is
always significant.

## 4. Column reference

### `term`

The tested variable, as named on the command line.

### `level`

For a two-level factor, the contrast, e.g. `PD vs Control`: the direction
columns describe the change from the reference level to this one. Empty for
numerical variables and for factors with three or more levels.

### `components`

The combination of components, e.g. `1+3`, numbered as in
`<model>__subject_coefficients.csv`.

### `size`

The number of components in the combination.

### `n`

The number of subjects in the model: those with every value it needs.

### `covariates`

The variables the test is adjusted for.

### `pillai`

Pillai's trace: the share of the combination's covariate-adjusted variation
that X explains, between 0 and 1. For a numerical variable or a two-level
factor it equals `canonical_r2`. For a factor with three or more levels it
can exceed 1 when several dimensions contribute (at most the smaller of the
number of components and of contrasts).

### `f_value`

Pillai's trace as an F statistic. It is exact for a numerical variable or a
two-level factor, and Pillai's approximation otherwise.

### `df1`

The numerator degrees of freedom of `f_value`.

### `df2`

The denominator degrees of freedom of `f_value`.

### `p_parametric`

The p-value of `f_value`, assuming normally distributed residuals. Shown for
comparison with `p_perm`.

### `p_perm`

The p-value of the combination from Freedman–Lane permutations (10,000 by
default), before any correction. A one-component combination has the same
`p_perm` as its row in `gmri stats`.

### `family_p_fdr`

The variable's test of all components, corrected over the variables of the
table (Benjamini–Yekutieli). The same on every row of the variable. The
variable is selected when it is at most `--alpha`.

### `alpha_within`

The level of the closed testing within the selected variables:
α·R/(m·H_m). 0 when no variable is selected.

### `p_closed`

`p_perm` adjusted by closed testing: the largest `p_perm` of the combinations
that contain this one. Compare it with `alpha_within`.

### `significant`

`True` when the variable is selected and `p_closed` ≤ `alpha_within`. **This
is the column to decide on.**

### `min_true`

A lower bound on how many components of the combination truly go along with
the variable (Goeman & Solari 2011), valid for all combinations of the
variable at once. 0 for a variable that is not selected.

### `canonical_r2`

For a numerical variable or a two-level factor: the squared correlation
between X and the best combination of the components, both adjusted for the
covariates. Grows with the number of components even without an effect.

### `canonical_r2_adj`

`canonical_r2` adjusted for the number of components (Ezekiel): 1 − (1 −
R²)·ν/(ν − size), with ν = n − the number of covariate columns − 1. Use it
to compare combinations of different sizes. It can be negative when there
is no association. Choosing the best combination by it is exploratory.

### `std_weight_k`

The weight of component k in the combination, per covariate-adjusted
standard deviation of the component, scaled so the combination has unit
variance and rises with X. It shows each component's part *given the other
components of the combination*. Empty for components outside the
combination and for factors with three or more levels.

### `structure_r_k`

The correlation between component k and the combination, both adjusted for
the covariates. It shows how much the component follows the combination *on
its own*; it equals the component's `partial_r` in `gmri stats` divided by
√`canonical_r2`. Empty where `std_weight_k` is.

### `note`

Why a variable was not tested (too few subjects for the number of
components, or components that are collinear after adjustment, as a zeroed
component is), which covariates were left out, and that a factor with three
or more levels has no direction. A variable that cannot be tested is left
out whole, all of its combinations.

## 5. Pitfalls

- **At least one, not all.** A significant combination says that at least
  one of its components goes along with the variable. Use `min_true` and the
  smallest significant combinations before saying that several components
  are involved.
- **Few subjects per component.** A variable whose model has fewer residual
  degrees of freedom (subjects − model parameters) than the number of
  components + 2 is skipped. Even when the test is valid, the weights of
  large combinations are unstable with 5–10 subjects per component.
- **Not a gate for `gmri stats`.** The per-component tables have their own
  correction and do not depend on this one. A significant combination does
  not make a non-significant per-component row significant, or the reverse.
- **Separate runs are corrected separately**, as in `gmri stats`. Choosing
  `--components` after looking at the results inflates false positives.
- **Association, not causation**, as in `gmri stats`.

## Methods (for a paper)

For each variable, the subject coefficients (scaled to unit norm per
component) of every non-empty combination of components were analysed
jointly with multivariate linear models (MANCOVA), with the same covariates
as the per-component analysis. The test statistic was Pillai's trace, and
p-values were obtained with the Freedman–Lane procedure, permuting the
subjects' rows of reduced-model residuals (10,000 permutations; Freedman &
Lane 1983; Winkler et al. 2014, 2016). Variables were selected with the
Benjamini–Yekutieli procedure applied to each variable's test of all
components (Benjamini & Yekutieli 2001). Within the selected variables,
combinations were tested by closed testing (Marcus et al. 1976) at the
selection-adjusted level αR/(mH_m) (Benjamini & Bogomolov 2014), and the
number of components truly associated within each combination was bounded
from below with simultaneous true-discovery bounds (Goeman & Solari 2011).
For numerical and two-level variables, the combination was described by
standardised canonical weights and structure correlations (Rencher 1992).

- Benjamini, Y. & Bogomolov, M. (2014). Selective inference on multiple
  families of hypotheses. *J. R. Stat. Soc. B* 76, 297–318.
- Benjamini, Y. & Yekutieli, D. (2001). The control of the false discovery
  rate in multiple testing under dependency. *Ann. Stat.* 29, 1165–1188.
- Freedman, D. & Lane, D. (1983). A nonstochastic interpretation of reported
  significance levels. *J. Bus. Econ. Stat.* 1, 292–298.
- Goeman, J. J. & Solari, A. (2011). Multiple testing for exploratory
  research. *Stat. Sci.* 26, 584–597.
- Marcus, R., Peritz, E. & Gabriel, K. R. (1976). On closed testing
  procedures with special reference to ordered analysis of variance.
  *Biometrika* 63, 655–660.
- Rencher, A. C. (1992). Interpretation of canonical discriminant functions,
  canonical variates, and principal components. *Am. Stat.* 46, 217–225.
- Winkler, A. M. et al. (2014). Permutation inference for the general linear
  model. *NeuroImage* 92, 381–397.
- Winkler, A. M. et al. (2016). Non-parametric combination and related
  permutation tests for neuroimaging. *Hum. Brain Mapp.* 37, 1486–1511.
