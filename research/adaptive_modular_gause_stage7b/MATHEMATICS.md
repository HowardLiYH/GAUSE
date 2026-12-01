# Complete routed prediction gradients and their limits

This is a derivation for the proposed implementation, not a trained router or numerical certification. The key distinction is between changing mixture weights **within a selected pair** and changing the pair itself. Backpropagation handles the first. Hard top-2 switching requires separate finite-step checks.

## Objects and forward function

For one observed input column $x\in\mathbb R^{12}$, module $i\in\{0,1,2,3\}$ has $W_i\in\mathbb R^{7\times12}$, $b_i,v_i\in\mathbb R^7$ and

$$a_i=\tanh(W_ix+b_i),\qquad f_i=v_i^Ta_i.$$

Each module has $7(12+1+1)=98$ parameters, hence 392 expert parameters. The router has $W_g\in\mathbb R^{4\times12}$ and $b_g\in\mathbb R^4$, hence 52 parameters. Let $z=W_gx+b_g$, $T=\operatorname{Top2}(z)$ with deterministic ties, and

$$p_i=\frac{\exp z_i}{\sum_{k\in T}\exp z_k}\ (i\in T),\qquad p_i=0\ (i\notin T),\qquad F=2\sum_{i\in T}p_if_i.$$

When both selected logits are equal, $p_i=p_j=1/2$, so $F=f_i+f_j$. The factor 2 recovers the additive scale at equal weights. It does not keep variance or gradient norms invariant once the gate becomes unequal. Record those quantities; do not compensate with a tuned learning rate or learned scale.

## Selected-set derivatives

For squared loss $\ell=(F-y)^2$, set $e=F-y$ and $\bar f=\sum_{i\in T}p_if_i=F/2$. Hold the selected membership fixed for this derivative. Experts do not share parameters with the router, so

$$\frac{\partial\ell}{\partial f_i}=2e\frac{\partial F}{\partial f_i}=4ep_i,\quad i\in T.$$

The tanh derivative is elementwise $1-a_i^2$. Define $d_i=4ep_i\,v_i\odot(1-a_i^2)\in\mathbb R^7$. Then

$$\nabla_{v_i}\ell=4ep_i a_i,\qquad\nabla_{W_i}\ell=d_ix^T,\qquad\nabla_{b_i}\ell=d_i.$$

All three derivatives are zero for an unselected module for this example. Each selected expert differentiates the **same complete residual**, not its own residual against the full target.

For selected $j$, the selected-softmax derivative is

$$\frac{\partial p_i}{\partial z_j}=p_i(\mathbf1[i=j]-p_j).$$

Substitute it without treating the other selected expert as constant weight:

$$\frac{\partial F}{\partial z_j}
=2\sum_{i\in T}f_ip_i(\mathbf1[i=j]-p_j)
=2p_jf_j-2p_j\sum_{i\in T}p_if_i
=p_j(2f_j-F).$$

Thus $\delta_j=\partial\ell/\partial z_j=2e p_j(2f_j-F)$ and

$$\nabla_{W_g[j,:]}\ell=\delta_jx^T,\qquad\nabla_{b_g[j]}\ell=\delta_j.$$

For unselected $j$, $\delta_j=0$ on the current branch. Also $\sum_{j\in T}\delta_j=0$, a useful analytic/implementation invariant. If selected expert outputs coincide, the gate receives zero task-loss gradient for that example even if the prediction error is nonzero. Unselected experts receive no direct task-loss signal to become better, so starvation remains possible without noisy gating or balancing.

For a minibatch of $N=16$, average these per-example contributions with factor $1/N$, keeping each example's own selected pair. An expert's gradient sums only its assigned examples but is divided by **N**, not by the number assigned to that expert. Dividing by local dispatch count would change the learning rule. Up to four expert blocks can receive gradients in one batch even though each prediction activates two. Compute grouped sums or stream rows; do not retain an $N\times444$ gradient cache.

## A-GEM geometry on the complete routed function

Let $q=(\theta_0,\ldots,\theta_3,W_g,b_g)\in\mathbb R^{444}$; U is all router coordinates plus the union of current-example expert blocks. Set all other coordinates to zero in both current gradient $g$ and historical gradient $m$. Historical rows use their **current** routed predictions and complete-loss derivatives, not a separate residual for an overlapping expert. The mean is weighted by sampled examples, not by the number of capabilities.

For $m\ne0$, the closest direction satisfying sampled first-order compatibility solves $\min_d\frac12\|d-g\|^2$ subject to $m^Td\ge0$. If $m^Tg<0$, the boundary solution is

$$d=g-\frac{g^Tm}{m^Tm}m.$$

Otherwise $d=g$; if $m=0$ there is no projection. Use the preserved safely normalized numerical implementation without adding an epsilon denominator. Global norm clipping at ten multiplies d by a nonnegative scalar, preserving its half-space sign. Commit $q^+=q-.03d$ once. Because m can have nonzero router rows that were unselected on the current batch, projection may change those rows; this is allowed router protection, not an inactive-expert update.

Within fixed historical memberships, $L_{\rm mem}(q-\eta d)=L_{\rm mem}(q)-\eta m^Td+O(\eta^2)$. The sign only concerns sampled average first-order loss. It does not protect each capability, the independent distribution, large finite steps or discrete membership switches.

## Discontinuities and a counterexample

Let $\gamma=z_{(2)}-z_{(3)}>0$ be the top-2 membership margin. If every score changes by at most $\epsilon$ and $\gamma>2\epsilon$, membership cannot change: even the worst decrease of the second score and increase of the third leave their order intact. Here $\Delta z_i=\Delta W_g[i,:]x+\Delta b_g[i]$ is measured on actual replay/probe inputs. This condition is sufficient, not necessary; unbounded Gaussian inputs prevent a finite dataset from certifying global routing stability.

At a boundary, top-2 can switch between experts with unequal outputs. For a concrete example, let expert outputs be $(0,0,1,2)$ and target zero. Scores $(\epsilon,0,-\epsilon,-2\epsilon)$ select experts 0 and 1, giving prediction/loss zero and zero task-loss gradient. Raise only score 2 by $2\epsilon$: the new scores select 0 and 2, with equal selected scores, giving prediction one and loss one. The score perturbation tends to zero with $\epsilon$, while the loss jump remains one. Expert weights never changed. A zero historical gradient cannot constrain this jump.

At exact ties choose the deterministic branch and differentiate only its selected softmax; do not report a derivative of top-k membership or expect finite differences across that boundary to agree. Verify smooth derivatives away from ties, and deliberately test branch changes separately. Router margin/flip measurements and actual finite-step loss are necessary even when sampled A-GEM compatibility holds.

## Opportunity is not linear-router realizability

For a specified pair {i,j}, linear top-2 membership requires both selected scores to exceed both unselected scores. Each inequality is linear in x; their intersection is a convex polyhedral region (apart from deterministic tie boundaries). Within a capability the context coordinates are fixed, but this restriction remains on the seven continuous inputs. The evaluator's minimum squared-error route can occupy disconnected nonlinear regions. A large conditional-mean oracle gain therefore does not demonstrate that this linear router can learn the required partition. Joint expert training may change those regions as well. This gap is the question the single proposed experiment would test, not an assumption used to predict its result.
