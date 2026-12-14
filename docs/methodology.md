# How we compare the models

We fit each object separately. Our test points measure how well a fitted network represents the same object at new positions. A low error on ten airplanes says little about generalization to unfamiliar object categories.

## A local approximation plus a learned correction

At surface point $p_j$ with outward unit normal $n_j$, the tangent plane gives a first estimate $n_j^\top(x-p_j)$ of signed distance. This estimate deteriorates at bends and across thin walls. We learn a residual using a shared trunk $h$ and a head $(u_j,c_j)$ for each expert.

$$
f(x)=\sum_{j=1}^K a_j(x)\left[n_j^\top(x-p_j)+u_j^\top h(x)+c_j\right].
$$

We draw 200,000 surface candidates with probability proportional to triangle area and sample uniformly inside each chosen triangle. Farthest point sampling (FPS) starts with a seeded random candidate. Each step selects the candidate whose nearest chosen anchor is farthest away in Euclidean distance. For example, if three candidates have nearest-anchor distances 0.02, 0.12 and 0.05, we take the second and update all three distances. We mask selected indices, keep the corresponding face normals and reuse prefixes of one ordered list for smaller K.

For each K and seed, B through E start with identical trunk, query and key tensors. The correction heads start at zero, $\tau=1$, and E starts with $\alpha=3$ and $b_j=0$. We read the denominator in equation 3 as a sum over the K available keys. B uses softmax logits $q(x)^\top k_j/\tau$. C and D subtract $\lVert x-p_j\rVert^2/(2\sigma_j^2)$ before normalization. We learn the widths and temperature in log space. B, C and E share the same ordered FPS anchors. D samples independently and uniformly with respect to surface area.

| Method | K = 128 | 256 | 512 | 1,024 |
|---|---:|---:|---:|---:|
| B · Plain softmax | 269,921 | 290,529 | 331,745 | 414,177 |
| C and D · Spatial softmax | 270,049 | 290,785 | 332,257 | 415,201 |
| E · Spatial linear | 270,050 | 290,786 | 332,258 | 415,202 |

The ordinary SDF (A) has 413,803 trainable parameters at width 237 with eight hidden layers and a midpoint input skip. We use K = 1,024 for the main comparison because parameter counts agree within 5%. Mixtures also store anchor positions and normals as fixed buffers. Smaller K changes capacity and the number of experts together. We fit A once per object and seed.

All models use the coordinates and six Fourier frequencies (39 inputs), with Softplus hidden activations. Mixtures share a four-layer trunk of width 256 and rank 128. A two-layer width-64 query network outputs 32 values. We initialize keys with standard deviation 0.1. For each object and K, the starting width for every C and D expert is the median of the mean distances from each seed-0 FPS anchor to its four nearest other anchors. This calibration uses FPS even for D. The calibration and sampling durations can overlap and should not be added.

## Cached spatial attention

E has a shared inverse width $\alpha$ and key biases $b_j$. Its own exact reference uses logits

$$q(x)^\top k_j/\tau-\alpha^2\lVert x-p_j\rVert^2/2+b_j.$$

Define $z=[q/\sqrt{\tau},\alpha x]$ and $w_j=[k_j/\sqrt{\tau},\alpha p_j]$. A dot product of positive features estimates the kernel $\exp(z^\top w_j)$. We hold one random projection fixed throughout each fit. For a direction $r_i$ the feature is proportional to $\exp(r_i^\top z-\lVert z\rVert^2/2)$. The projection matrix uses orthogonal blocks with sign-corrected QR columns and row lengths drawn as norms of independent 35-dimensional standard Gaussian vectors. For the keys include the factor $\exp(b_j-\alpha^2\lVert p_j\rVert^2/2)$ in $\psi_j$. Query-only factors cancel after normalization.

$$
v_j=[u_j,n_j,c_j-n_j^\top p_j],\quad
s=\sum_j \psi_j,\quad T=\sum_j\psi_j v_j^\top.
$$

After training we cache the normalized rows of $T$ and $\log s$. The query pools $\phi(z)^\top T / (\phi(z)^\top s)$ and takes a dot product with $[h(x),x,1]$. For fixed feature width $m=256$ and value width $d=132$, setup takes $O(Kmd)$ work. A warm query uses $O(md)$ plus the networks. Training still depends on K. The feature count exceeds K at 128, so the cached method may be slower there.

E learns a gate over 256 mixtures of expert values. A finite feature map can be noisy for large input norms, and training can adapt the weights to that particular map. We compare E and C as complete models because the spatial widths and biases also differ. Switching E to its own exact gate at the same weights measures sensitivity to that switch. It does not estimate how a separately trained exact model would perform. We record the two band errors, the mean absolute difference of predictions on the entire near pool, and the mean L1 distance between attention distributions on 4,096 held-out queries. The normalized estimate can be biased even if the unnormalized kernel estimator is unbiased.

## Surface and samples

The [airplane list](../moe_sdf/airplanes.csv) fixes the correspondence between our ten ShapeNet labels and model IDs. We use category 02691156, visiting the even label indices before the odd ones. The [Thingi10K list](../moe_sdf/thingi.csv) fixes ten primary designs and eight ordered reserves. We selected closed files of up to 20,000 vertices from distinct parent designs, excluding development families. The list is a fixed benchmark. We replace a rejected Thingi input before fitting and record the reason. We never substitute an object for a poor score. Airplanes have no substitutes.

We center the bounding box and scale the maximum vertex radius to 0.9. Negative distance means inside. We check orientation, connected components, topology, self-intersections on candidate originals and signs at small offsets. For defective meshes we take a one-cell unsigned-distance shell on a 256³ grid over $[-1,1]^3$, fill enclosed space and extract the exterior. This procedure can fill cavities, thicken thin parts and bridge gaps. An opening can also leave the interior connected to the exterior and turn a solid into a thin shell. We inspect cross-sections before fitting. A grid cell spans 2/255 ≈ 0.00784 units. All methods use exactly the same reference, including for training labels. Reported accuracy therefore describes the prepared geometry. We use point-to-triangle distances and oriented pseudonormals for signs.

We record both directions of surface displacement. To avoid rejecting a correct exterior because it omits enclosed partitions, we evaluate the forward distance on sampled source points visible along at least one of 14 fixed rays. We also retain the unfiltered forward measurement. The reverse direction uses all sampled points. The mean and 95th percentile limits are two and four cells respectively. We reject a sampled reverse maximum, outward source distance or bounding-box discrepancy greater than four cells. These checks help catch lost protrusions and spurious islands. This sampled check cannot guarantee retention of every detail. We selected geometry thresholds using input diagnostics before measuring model performance.

| Sample pool per object | Count |
|---|---:|
| Surface candidates | 200,000 |
| Training points near the surface, half at each noise scale 0.015 and 0.05 | 400,000 |
| Uniform training points | 100,000 |
| Independent near and uniform test pools | 100,000 each |
| Independent surface evaluation pool | 30,000 |

Selection, training and evaluation use separate random streams. The same pools apply across seeds. Each training seed changes initialization, minibatch order, anchor selection and linear projections. For fixed object and seed we use the same sequence of minibatches and nested anchor prefixes across K. For C and D, if $r_j$ is the mean attention assigned to expert j across the first 4,096 near queries, we report $\exp(-\sum_j r_j\log r_j)$ before and after training. Dividing by K gives a utilization fraction.

## Training and measurement

We use 6,000 Adam updates with batch size 16,384 and cosine decay from 0.001 to 0.00001. We clip the target to ±0.1. The loss is zero when the prediction extends past the cutoff on the same side as a saturated target. Everywhere else it is the absolute difference between the raw prediction and the clipped target. Predictions on the wrong side retain a gradient. We log every 1,500 steps and score the last iterate.

Our primary metric is mean absolute error on the near pool restricted to true distances within ±0.1. Secondary measures include error over the whole near pool, occupancy IoU on uniform points and the cosine between the field gradient and reference normal. We extract the predicted zero set at 256³. Surface distance is half the sum of two directed mean distances from area-uniform surface samples to the closest triangle of the opposite mesh. Distances are unsquared and in normalized units. A missing zero set leaves field error intact. We mark the missing surface explicitly.

We measure setup and warm batch latency separately on an idle device with synchronized timers. Each timing sweep fixes the query batch and uses synthetic anchors. We shuffle all configuration and operation pairs within each of five warmup rounds and 20 timed rounds to reduce order effects. It tests execution cost independently of the accuracy runs. Device comparisons use separate results.

## Interpretation

Within each dataset we compare B/A, C/B, C/D, E/C and C/A on band error at 1,024 experts. The C/A comparison directly tests the spatial mixture against the ordinary network. We specify these comparisons before viewing benchmark outcomes. A negative paired difference favors the first method. We average matched seeds within each design and then report the median across designs. The main surface comparison uses only designs with a valid surface for every method and matched seed. Pairwise field comparisons use all matched fits for those two methods. Paired surface differences further require both surfaces for every matched seed. These surface differences and the C/D sampling comparison at each K are descriptive. The main summary uses all three seeds when complete, otherwise seed 0 on complete designs. Separate complete-triplet summaries preserve the additional evidence. Under hybrid coverage the scaling curve uses seed 0 throughout. Repeated seeds do not increase the number of independent objects.

The default analysis is descriptive. With defensible independence and symmetry, the optional exact signed-rank procedure uses paired log-ratios of positive errors and Holm adjustment across all five band-error comparisons per dataset. It requires a complete cohort and at least eight nonzero differences for each comparison. Use `--infer` only after reviewing these assumptions. For a prespecified cohort of eight or nine designs, `--infer-reduced` is also required. An unfilled requested slot blocks inference. The small fixed samples and possible related designs limit population claims.

## Sources and attribution

Our team builds on the project’s shared code for sampling, local tangent corrections, attention and per-object fitting. The implementation uses the course project description, Problem 2, equations 1–3, and the class material on Performer features and spatial attention.

- Park et al., [DeepSDF](https://arxiv.org/abs/1901.05103), 2019.
- Choromanski et al., [Rethinking Attention with Performers](https://arxiv.org/abs/2009.14794), 2021.
- Chang et al., [ShapeNet](https://arxiv.org/abs/1512.03012), 2015.
- Zhou and Jacobson, [Thingi10K](https://arxiv.org/abs/1605.04797), 2016. Respect the license listed for each object.
- [libigl](https://libigl.github.io/) and [Trimesh](https://trimesh.org/) for geometry processing.
