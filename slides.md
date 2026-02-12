---
theme: seriph
background: ./assets/wal.png
# some information about your slides (markdown enabled)
title: Welcome to Slidev
info: |
  ## Slidev Starter Template
  Presentation slides for developers.

  Learn more at [Sli.dev](https://sli.dev)
# apply UnoCSS classes to the current slide
class: text-center
# https://sli.dev/features/drawing
drawings:
  persist: false
# slide transition: https://sli.dev/guide/animations.html#slide-transitions
transition: slide-left
# enable MDC Syntax: https://sli.dev/features/mdc
mdc: true
# duration of the presentation
duration: 35min
---

<div class="slidee">

# Muon Optimizer

MomentUm Orthogonalized by Newton-schulz or Muon is a strong candidate to be the optimizer of future large models, let's see why by comparing it to older techniques like Adam, AdamW, RMSProp, ...

</div>

<div @click="$slidev.nav.next" class="mt-12 py-1" hover:bg="white op-10">
  Press Space for next page <carbon:arrow-right />
</div>

<div class="abs-br m-6 text-xl">
  <a href="https://github.com/aarmn/muon-optimizer-presentation" target="_blank" class="slidev-icon-btn">
    <carbon:logo-github />
  </a>
</div>



<style>
.slidee {
  width: calc(100% + 2 * var(--slidev-slide-padding, 3rem) + 24px);
  margin-left: calc(-1 * var(--slidev-slide-padding, 3rem) - 10px);
  margin-right: calc(-1 * var(--slidev-slide-padding, 3rem) - 4px);
  backdrop-filter: blur(3px);
  background-color: rgba(0, 0, 0, 0.5);
  padding: 1rem 1.5rem;
  border-radius: 0.5rem;
  display: block;
  box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
}
</style>

<!--
The last comment block of each slide will be treated as slide notes. It will be visible and editable in Presenter Mode along with the slide. [Read more in the docs](https://sli.dev/guide/syntax.html#notes)
-->

---
layout: center
---

# What is an Optimizer?

The general, optimal mathematical optimizer seeks the $x^* \in \mathcal{X}$ that minimizes a given objective function $f$ such that:

$$
f(x^*) \leq f(x) \quad \forall x \in \mathcal{X}
$$

<v-clicks>

In Machine Learning however, an optimizer is often:

</v-clicks>
<v-clicks>

- Iterative
- Approximate
- Local
- Stochastic

</v-clicks>

---
layout: center
---

# What is an ML Optimizer?

A function that takes a loss function $\ell$ —which often accepts $f_\theta(x_i), y_i$ as input— and a set of parameters $\theta$ as input and returns a set of parameters $\theta^*$ that slightly decrease the loss function on given data $\mathcal{D}$ which given the loss is "**sound**", by proxy decreases the function $f$ error on predicting the target $y$ based on input $x$.

$$
\mathcal{L}(\theta) := \frac{1}{N} \sum_{i=1}^N \ell(f_\theta(x_i), y_i).
$$

$$
\theta^* = \arg\min_{\theta \in \Theta} \mathcal{L}(\theta).
$$

$$
\text{If } \ell \text{ is "sound"} \implies E(f_{\theta^*}, \mathcal{D}) \leq E(f_{\theta}, \mathcal{D}) \quad \forall_{\text{a.e.}} \theta \in \Theta
$$

$$
\theta_{t+1} = O(\ell, \mathcal{D}, \theta_t) \xrightarrow{t \to \infty} \theta^*
$$

---
layout: center
---

# Gradient Descent

---
layout: center
---

# Gradient Descent Overview

- **Gradient Descent**: An iterative method to minimize loss by updating weights, downhill the plane of loss landscape; in other words, the negative **gradient** of the loss landscape, scaled by a factor (learning rate, denoted as $\eta$ or $\alpha$), will be added to parameters with respect to parameter's position in computation tree, which indicates its influence on model's final result.

$$
\theta_{t+1} = \theta_t - \eta \nabla J(\theta_t)
$$

---
layout: center
---

# Varients of Gradient Descent

- **Batch Gradient Descent**: Uses the full dataset, stable, deterministic, but slow updates.
- **Stochastic Gradient Descent (SGD)**: Uses a subset of data points, fast, and very noisy updates, often used when we update 1 by 1, but technically SGD can refer to any subset of data points selected stochastically. 
- **Mini-Batch Gradient Descent**: A varient of SGD, often used in practice which has small ($1 < |\mathcal{B}| < |\mathcal{D}|$ often $8 \leq |\mathcal{B}| \leq 256$) batches, balancing speed and stability.


---

# Problems with Gradient Descent

- **High Variability (SGD)**: Quick in steep directions but slow in shallow ones, causing **jitter and slow progress**.
- **Local Minima and Saddle Points**: Risk of **sub-optimal solutions** or long convergence times in flat regions.
- **Noisy Updates**: Using individual points or mini-batches introduces noise, affecting stable convergence.

<div class="grid grid-cols-2 gap-4 pt-8">
  <div>
    <img src="/assets/sgd_stanford.png" class="rounded h-40 w-full mx-auto" alt="SGD Variability">
    <div class="text-sm text-center mt-2 opacity-75">SGD Variability (CS231n, Stanford)</div>
  </div>
  <div>
    <img src="/assets/saddle_wiki.png" class="rounded h-50 mx-auto" alt="Saddle Point">
    <div class="text-sm text-center mt-2 opacity-75">Saddle Point. Source:Wikipedia</div>
  </div>
</div>

---
layout: center
---

# Building on top of Gradient Descent
# **1. Momentum**

---

# Problem Definition

<div class="grid grid-cols-2 gap-4">

<div>

- **Objective**: **Enhance** the vanilla Gradient Descent algorithm to improve convergence and stability.

- **Challenges**:
  *   Selecting **an appropriate learning rate** is crucial to avoid slow convergence and getting stuck in local minima.

- **Proposed Solution**:
  *   Instead of testing multiple learning rates, incorporate **Momentum** to adaptively adjust the learning rate based on oscillations:
      *   Increase steps in stable directions.
      *   Decrease steps in oscillating directions.

</div>

<div>

<img src="/assets/momentum_paperswithcode.jpg" class="h-30 rounded " alt="Momentum">

<div class="text-sm text-left mt-2 opacity-75">Momentum smooths oscillations <br>and accelerates progress. Source:<br> Papers with Code</div>

</div>

</div>

---

# Introduction to Momentum in Optimization

- **Origin of Momentum**:
  *   Inspired by Newtonian physics, momentum in optimization uses **the concept of velocity in motion**, accumulating gradient history to smooth the learning trajectory, akin to an object moving based on past inertia.
  *   Initially introduced to tackle challenges in gradient descent, where **inconsistent gradients or noisy updates** lead to erratic and slow convergence.

- **Purpose of Momentum**:
  *   **Dampens Oscillations**: Utilizes prior gradients to minimize oscillations along steep or erratic regions, resulting in a smoother and more stable path.
  *   **Speeds Up Convergence**: Particularly effective in narrow valleys or flat regions, where standard gradient descent may struggle or oscillate, causing slow progress.

---

# First Moment (Momentum)

- **Definition**: The first moment, $m_t$, represents a moving average of past gradients. It builds "velocity" that propels learning in a consistent direction.

- **Update Rule**:

$$
m_{t+1} = \beta_1 m_t + (1 - \beta_1) \nabla_w J(w_t)
$$

$$
w_{t+1} = w_t - \eta m_{t+1}
$$

where:
  *   $\beta_1$: Decay rate, usually 0.9 or 0.99.
  *   $\eta$: Learning rate.

- **Why Use First Momentum?**
  *   Inspired by the idea of rolling momentum, it smooths and accelerates learning by sustaining direction from prior gradients.
  *   Ideal for traversing narrow valleys.

---

# Example of First Moment

<div class="grid grid-cols-2 gap-4">

<div>

  <img src="/assets/Without_momentum.png" class="rounded  border-2 border-red-400" alt="Without Momentum">
  <div class="text-sm text-left">Stochastic gradient descent without momentum stops at a local minimum. Source: Akash Ajagekar (SYSEN 6800 Fall 2021)</div>

</div>

<div>

  <img src="/assets/With_momentum.png" class="rounded border-2 border-green-400" alt="With Momentum">
  <div class="text-sm text-left">Stochastic gradient descent with momentum stops at the global minimum. Source: Akash Ajagekar (SYSEN 6800 Fall 2021)</div>


</div>

</div>

---

# Second Moment (Variance)

- **Definition**: The second moment, $v_t$, represents the moving average of squared gradients. It measures the gradient magnitude over time.

- **Update Rule**:

$$
v_{t+1} = \beta_2 v_t + (1 - \beta_2) (\nabla_w J(w_t))^2
$$

$$
w_{t+1} = w_t - \frac{\eta}{\sqrt{v_{t+1} + \epsilon}} m_{t+1}
$$

where:
*   $\beta_2$: Decay rate for variance (usually 0.99 or 0.999).
*   $\epsilon$: Small constant to prevent division by zero.

- **Why Use Second Momentum?**
  *   Adjusts step size based on gradient magnitude, preventing large steps when gradients are large and accelerating learning when they are small.

---

# Moment Bias Correction

- **Problem**: When we start training, both $m_{t}$ and $v_{t}$ are initialized to zero, causing their estimates to be **biased toward zero in the early steps**, especially when gradients are small.

- **Solution**: We use bias-corrected versions of $m_{t}$ and $v_{t}$ to address this:

$$
\hat{m}_{t} = \frac{m_{t}}{1 - \beta_1^{t}}, \quad 
\hat{v}_{t} = \frac{v_{t}}{1 -\beta_2^{t}}
$$

- These corrections compensate for the bias by scaling $m_{t}$ and $v_{t}$ upward, especially in the early steps when $t$ is small, ensuring more accurate estimates of the moments.


---
layout: center
---

# Building on top of Gradient Descent
# **2. Nesterov Accelerated Gradient (NAG)**

---

# Nesterov Accelerated Gradient (NAG)

- **The Concept: "Look Ahead"**
  *   Nesterov Momentum is a modification of standard Momentum.
  *   Instead of calculating the gradient at the **current** position, it calculates the gradient at the position where the momentum will take us (the "lookahead" point).

- **Why is it better?**
  - **Correction mechanism:** If momentum is pushing you toward a steep incline (wrong direction), the gradient at the lookahead point will detect this sooner and push back harder.
  - **Reduced oscillation:** This anticipatory correction reduces oscillations (jitter) and allows for faster convergence compared to standard momentum
  - **Orbit-avoidance:** non-NAG would be closer to physical motion, causing orbits around circular valleys from wrong angles

---

# Mathematical Comparison

‌

**1. Standard Momentum**
Calculates gradient at current weights $w_t$:
$$ v_{t+1} = \beta v_t + \nabla J(w_t) $$
$$ w_{t+1} = w_t - \eta v_{t+1} $$

<v-divider class="my-4"></v-divider>

**2. Nesterov Momentum (NAG)**
Calculates gradient at future weights $w_t - \beta v_t$:
$$ v_{t+1} = \beta v_t + \nabla J(w_t \textcolor{yellow}{- \beta v_t}) $$
$$ w_{t+1} = w_t - \eta v_{t+1} $$

*The red term represents the "lookahead" correction applied before the update.*

---
layout: center
---

# Building on top of Gradient Descent
# **3. ADAptive Moment estimation (Adam)**

---

# Introduction to Adam Optimizer

- **Origin and Purpose**:
  *   Proposed in 2014 by Diederik Kingma and Jimmy Ba, Adam (Adaptive Moment Estimation) addresses key limitations in earlier optimization methods by combining aspects of **momentum** and **adaptive learning rates**.
  *   Adam is designed to handle sparse gradients and noisy updates by adjusting the learning rate for each parameter based on historical gradients.

- **Core Idea**:
  *   Adam optimizes by maintaining two moving averages — the **first moment (mean of gradients)** and the **second moment (variance of gradients)** — allowing it to **adapt learning rates for each parameter individually**.

---

# Adam’s Adaptive Learning Rate Mechanism

- **Why Adaptive Rates?**
  *   Unlike traditional SGD, Adam adapts the learning rate for **each parameter** based on recent gradient magnitudes.
  *   **Large gradients** lead to **reduced** update sizes, while **smaller gradients** allow **larger** updates, balancing convergence speed and stability.

- **Moment Tracking**
  *   The **first moment** ($m_t$) tracks the mean of gradients to provide momentum.
  *   The **second moment** ($v_t$) tracks squared gradients, enabling Adam to normalize updates and prevent sudden changes in direction.

---

# Mathematical Formulation of Adam

- **Adam Update Rules**:

  *   First moment estimate:
      $$
      m_{t+1} = \beta_1 m_t + (1 - \beta_1) \nabla_w J  (w_t)
      $$
  *   Second moment estimate:
      $$
      v_{t+1} = \beta_2 v_t + (1 - \beta_2) (\nabla_w J (w_t))^2
      $$
  *   Bias-corrected moments:
      $$
      \hat{m}_{t+1} = \frac{m_{t+1}}{1 - \beta_1^{t+1}},  \quad 
      \hat{v}_{t+1} = \frac{v_{t+1}}{1 - \beta_2^{t+1}}
      $$
  *   Update step for parameter \( w_t \):
      $$
      w_{t+1} = w_t - \eta \frac{\hat{m}_{t+1}}{\sqrt{\hat  {v}_{t+1}} + \epsilon}
      $$

---

# Adam Pseudo-code

<div class="flex justify-center">
  <img src="/assets/adam_pseudocode.jpg" class="h-80 rounded" alt="Adam Pseudo-code">
</div>
<div class="text-center mt-4 text-sm opacity-75">
  Adam Pseudo-code. Source: kingma2014adam
</div>

---

# Adam Visualization

<div class="flex justify-center">
  <img src="/assets/adam_towardsdatascience.jpg" class="h-85 rounded shadow" alt="Adam Visualization">
</div>
<div class="text-center mt-4 text-sm opacity-75">
  Step-by-step illustration of Adam descent. Source: Towards Data Science
</div>

---

# Comparison of Momentum Methods

<div class="flex justify-center">
  <img src="/assets/comparison.jpg" class="h-85 rounded shadow" alt="Comparison">
</div>
<div class="text-center mt-4 text-sm opacity-75">
  Comparison of 5 gradient descent methods: gradient descent (cyan), momentum (magenta),<br> AdaGrad (white), RMSProp (green), Adam (blue).
  Source: Towards Data Science
</div>

---
layout: center
---

# Building on top of Gradient Descent
# **4. Adam with Decoupled Weight Decay (AdamW)**

---
layout: two-cols
---

# AdamW

‌

**The Problem with Standard Adam**
*   Standard Adam implements L2 regularization (weight decay) by adding $\lambda w_t$ directly to the gradient.
*   Since Adam divides the gradient by $\sqrt{\hat{v}_t}$ (adaptive learning rates), the **effective weight decay varies** for each parameter. Parameters with large gradients get less decay, and small gradients get more.

::right::

<br><br>

**The Solution (AdamW)**
*   Proposed by Loshchilov & Hutter (2019).
*   **Decouples** the weight decay from the gradient-based optimization step.
*   The decay is applied directly to the weights *before* the gradient update, ensuring consistent regularization strength.

**Impact**
*   Improves generalization performance.
*   The de facto standard for training transformers (BERT, GPT) and fine-tuning large models.

---

# AdamW

**Comparison of Update Rules**

**Standard Adam (Coupled):**
$$ w_{t+1} = w_t - \eta \left( \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda w_t \right) $$

<v-divider class="my-4"></v-divider>

**AdamW (Decoupled):**
$$ w_{t+1} = w_t - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} - \eta \lambda w_t $$
$$ \Downarrow \text{Simplified} $$
$$ \boldsymbol{w_{t+1} = (1 - \eta \lambda) w_t - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}} $$

*Where $\lambda$ is the weight decay coefficient and $\eta$ is the learning rate.*


---
layout: center
---

# Some Prerequisites

---
layout: center
---

# Orthogonal Matrix: Definition

An orthogonal matrix is a square matrix whose columns and rows are orthogonal unit vectors (orthonormal vectors).

Mathematically, a square matrix $Q$ is orthogonal if its transpose is equal to its inverse:

$$ Q^T Q = Q Q^T = I $$

where $I$ is the identity matrix.

---
layout: center
---

# Orthogonal Matrix: Implications

<v-clicks>

- **Preserves lengths and angles**: When you multiply a vector by an orthogonal matrix, the length of the vector stays the same. It represents rotations and reflections, which preserve geometric structure.
- **Determinant is ±1**: Since $\det(Q^T Q) = \det(I) = 1$, we get $(\det Q)^2 = 1$, so $\det(Q) = \pm 1$. When the determinant is +1, the matrix represents a rotation; when -1, it represents a reflection combined with a rotation.
- **Orthonormal columns and rows**: Each column has unit length, and distinct columns are orthogonal to each other. The same holds for rows.
- **Eigenvalues have magnitude 1**: All eigenvalues lie on the unit circle in the complex plane, having the form $e^{i\theta}$.
- **Numerically stable**: In computations, orthogonal matrices are extremely well-conditioned (condition number = 1), making them valuable for numerical algorithms.

</v-clicks>

---
layout: center
---

# What is Condition Number?

<v-clicks>

**Definition**: Measures how sensitive a matrix operation is to errors

$$\kappa(A) = \|A\| \cdot \|A^{-1}\| = \frac{\sigma_{\max}(A)}{\sigma_{\min}(A)}$$

**Interpretation**: 
- $\kappa(A) = 1$: Perfectly conditioned (best case) - no error amplification
- $\kappa(A)$ is small (e.g., 10-100): Well-conditioned
- $\kappa(A)$ is large (e.g., $10^{10}$): Ill-conditioned - small errors become large
- $\kappa(A) = \infty$: Singular matrix (det = 0, non-invertible)


**Therefore**: 
- For orthogonal matrix $Q$: $\|Q\| = 1$ and $\|Q^{-1}\| = \|Q^T\| = 1$
- Therefore $\kappa(Q) = 1$ - no error amplification!

</v-clicks>

---
layout: two-cols
---

# Reminder on LA

A few formulas

## 2nd Norm (Spectral Norm)

$$\|A\|_2 = \sigma_{\max}(A) = \lambda_{\max}(A^T A)$$

## Singular Values

$$\sigma_i(A) = \sqrt{\lambda_i(A^T A)}$$

where $\lambda_i(A^T A)$ are eigenvalues of $A^T A$, arranged so $\sigma_1 \geq \sigma_2 \geq ... \geq \sigma_n \geq 0$

::right::

## Eigenvalues

For eigenvalue $\lambda$ and eigenvector $v$ of matrix $A$:

$$Av = \lambda v$$

Find eigenvalues by solving:

$$\det(A - \lambda I) = 0$$

This gives the **characteristic polynomial** whose roots are the eigenvalues.

## Key Difference

- **Eigenvalues** ($\lambda$): Can be negative, complex, or positive
- **Singular values** ($\sigma$): Always $\geq 0$

---
layout: two-cols
---

# Condition Number: Geometric View

Maximum stretching / Minimum stretching

<v-clicks>

**Well-conditioned** ($\kappa \approx 1$):
- Nearly spherical transformation
- Uniform stretching in all directions
- Example: Rotation matrices

**Ill-conditioned** ($\kappa \gg 1$):
- Elongated ellipsoid
- Stretches a lot in some directions, barely in others
- Small errors in "thin" directions get amplified

</v-clicks>

::right::

<v-clicks>

**Example**: 
$$A = \begin{pmatrix} 100 & 0 \\ 0 & 0.01 \end{pmatrix}$$

- $\sigma_{\max} = 100$, $\sigma_{\min} = 0.01$
- $\kappa(A) = \frac{\sigma_{\max}}{\sigma_{\min}} = \frac{100}{0.01} = 10,000$

**Impact on solving** $Ax = b$:
- Error in $b$ of $10^{-10}$ 
- Could produce error in $x$ of $10^{-6}$
- Lost 4 digits of precision!

</v-clicks>


---
layout: two-cols
---

# Orthogonal Matrix: Example

$$
Q = \frac{1}{3} \begin{bmatrix} 
2 & -2 & 1 \\
1 & 2 & 2 \\
2 & 1 & -2 
\end{bmatrix} = \begin{bmatrix} 
\frac{2}{3} & -\frac{2}{3} & \frac{1}{3} \\ 
\\
\frac{1}{3} & \frac{2}{3} & \frac{2}{3} \\ \\
\frac{2}{3} & \frac{1}{3} & -\frac{2}{3} 
\end{bmatrix} 
$$



Verification (rows are orthonormal):
$$
Q^T Q = \frac{1}{9} \begin{bmatrix} 
2 & 1 & 2 \\ 
-2 & 2 & 1 \\ 
1 & 2 & -2 
\end{bmatrix} 
\begin{bmatrix} 
2 & -2 & 1 \\ 
1 & 2 & 2 \\ 
2 & 1 & -2 
\end{bmatrix} 
$$
$$
= \begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 1 \end{bmatrix} = I
$$

::right::

**Determinant Calculation:**

$$
\det(Q) = \left(\frac{1}{3}\right)^3 \det \begin{bmatrix} 2 & -2 & 1 \\ 1 & 2 & 2 \\ 2 & 1 & -2 \end{bmatrix}
$$

$$
= \frac{1}{27} [2(-6) - (-2)(-6) + 1(-3)]
$$

$$
= \frac{-12 - 12 - 3}{27} = -1
$$

**Proof:**

Since $\det(Q^T Q) = \det(I) = 1$:

$$
\det(Q) \det(Q^T) = (\det Q)^2 = 1
$$

$$
\implies \det(Q) = \pm 1
$$



---
layout: two-cols
---

# Orthogonal Matrix: Unit Norm Verification

Here we verify previous slide's matrix is indeed an orthogonal matrix, by checking if its rows and columns are orthonormal.

<br>

$$
Q = \begin{bmatrix} 
\frac{2}{3} & -\frac{2}{3} & \frac{1}{3} \\ 
\\
\frac{1}{3} & \frac{2}{3} & \frac{2}{3} \\ \\
\frac{2}{3} & \frac{1}{3} & -\frac{2}{3} 
\end{bmatrix}  =
$$
$$
\frac{1}{3} 
\begin{bmatrix} 
2 & -2 & 1 \\
1 & 2 & 2 \\
2 & 1 & -2 
\end{bmatrix}
$$

::right:: 

Calculating the $L_2$ norm for each row:

$$
\|\mathbf{r}_1\| = \left\| \frac{1}{3} \begin{bmatrix} 2, -2, 1 \end{bmatrix} \right\| = \frac{1}{3} \sqrt{2^2 + (-2)^2 + 1^2} = 1
$$
$$
\|\mathbf{r}_2\| = \left\| \frac{1}{3} \begin{bmatrix} 1, 2, 2 \end{bmatrix} \right\| = \frac{1}{3} \sqrt{1^2 + 2^2 + 2^2} = 1
$$
$$
\|\mathbf{r}_3\| = \left\| \frac{1}{3} \begin{bmatrix} 2, 1, -2 \end{bmatrix} \right\| = \frac{1}{3} \sqrt{2^2 + 1^2 + (-2)^2} = 1
$$



Columns also have unit length (orthonormal basis):
$$
\|\mathbf{c}_1\| = \left\| \frac{1}{3} \begin{bmatrix} 2, 1, 2 \end{bmatrix} \right\| = \frac{1}{3} \sqrt{2^2 + 1^2 + 2^2} = 1
$$
$$
\|\mathbf{c}_2\| = \left\| \frac{1}{3} \begin{bmatrix} -2, 2, 1 \end{bmatrix} \right\| = \frac{1}{3} \sqrt{(-2)^2 + 2^2 + 1^2} = 1
$$
$$
\|\mathbf{c}_3\| = \left\| \frac{1}{3} \begin{bmatrix} 1, 2, -2 \end{bmatrix} \right\| = \frac{1}{3} \sqrt{1^2 + 2^2 + (-2)^2} = 1
$$

---
layout: center
---

# Orthogonalization
Trying to find an orthogonal varient of a matrix, we will use this definition

$$
\text{Ortho}(G) = \arg\min_{O} \{ \|O - G\|_F : \text{either } O^T O = I \text{ or } O O^T = I \}
$$

---
layout: center
---

# Let's Take a Few Steps Back!
Muon Builds on 2nd Step (SGD + Momentum + NAG)

---
layout: center
---

# Muon!

---
layout: center
---

# **M**oment**U**m Orthogonalized by **N**ewton-**S**chulz

<v-clicks>

- Introduced by [Kelly Jordan](https://kellerjordan.github.io/) in a humble blog post, with help from J. Bernstein who wrote the tangental paper, [Old Optimizer, New Norm: An Anthology](https://arxiv.org/pdf/2409.20325), introducing Newton-Schulz to Kelly and improving on the quintic coefficients.

- Muon builds on top of SGD with simple momentum and NAG, but orthogonalizes the gradient matrix using the Newton-Schulz method, before adding it to params (with respect to the learning rate $\eta$)

- Muon is **Explicitly** for hidden layers, it works on matrices, for biases or other scalars, it is not applicable, and it's recommended to be used with AdamW.

- Muon, became SoTA on [NanoGPT](https://github.com/karpathy/nanoGPT) (124M variant)

- Muon, became SoTA on [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) (de-facto CV speedrun benchmark) going to 94% accuracy from 3.3s to 2.73s on a single A100

</v-clicks>

---
layout: center
---

# **M**oment**U**m Orthogonalized by **N**ewton-**S**chulz

<v-clicks>

- Muon can be used with dimensions higher than 2, by reshaping it (collapsing 2nd to kth dims using `X.reshape(len(X), -1)`). An example of it is used by Keller in his [CIFAR-10 benchmark code](https://github.com/KellerJordan/cifar10-airbench/blob/0e6f9614572d7e8e3c259905aebc7196f91d5d79/research/clean_muon.py#L95)
- Author speculates, high conditional number, which almost makes them low-ranked and dominated by few key directions, dominates updates in SGD and Adam varients, can be mitigated by orthogonalization, by introducing other important but less dominant directions
- Based on empirical results, author found out that it is important to optimize input and output parameters using AdamW, even though these are typically 2D.

</v-clicks>

---
layout: center
---

# Let's Start by Proofing the Effect 

---
layout: center
---

![](./assets/f-iter.png)


---
layout: center
---

# From Theory to Practice

Based on experiments, convergence speed to valid range, matters more than its fluctuations, even with epsilons as high as $\epsilon_1 = 0.3$, which means $\lim_{N \to \infty} \varphi^N(x) \in [0.7, 1.3]$ is Ok, while we get to this range very fast in $0 + \epsilon_2$, where $\epsilon_2 << \epsilon_1$.

The original formula for orthogonalization is:

$$\phi\left(x\right)=2x-1.5x^{3}+0.5x^{5}$$

meaning: $a = 2$, $b = 1.5$, $c = 0.5$

So, we can focus on faster convergence over good match to 1, the alternative satisfying aforementioned by the muon paper for a, b, c is

$$\phi\left(x\right)=3.4445x-4.7740x^{3}+2.0315x^{5}$$

meaning: $a = 3.4445$, $b = 4.7740$, $c = 2.0315$

---
layout: center
---

![](./assets/g_iter.png)

---
layout: center
---

# Newton-Schulz 5 Implementation

```python
def newtonschulz5(G, steps=5, eps=1e-7):
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    X /= (X.norm() + eps) # Frobenius Norm
    if G.size(0) > G.size(1):
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if G.size(0) > G.size(1):
        X = X.T
    return X
```

---
layout: center
---

# Muon Formulation

The update rule is surprisingly simple:

$$
G_t = \nabla_{\theta_{t-1}} \mathcal{L}_{\mathcal{B}_t}(\theta_{t-1}) 
$$

$$
B_t = \mu B_{t-1} + G_t
$$

$$
O_t = \text{NewtonSchulz5}(B_t) \quad \text{5 for Quintic Varient}
$$

$$
\theta_{t} = \theta_{t-1} - \eta \cdot O_t
$$

<!-- + \mu M_{t-1} + \text{Nesterov}(\dots) -->

Where **NewtonSchulz5** uses coefficients $a=3.4445, b=-4.775, c=2.0315$:

$$
X_0 = \frac{B_t}{\|B_t\|_F + \epsilon}, \quad X_{k+1} = a X_k + b A X_k + c A^2 X_k
$$
where $A = X_k X_k^T$. (If $H > W$, we transpose $B_t$ first to reduce cost).

---
layout: center
---

# Wait, isn't that Quadratic?

You see $A$ and $A^2$, so it looks like a quadratic equation. Why "Quintic"?

<v-clicks>

- **It is Quadratic in $A$**: The update involves $A$ and $A^2$.
- **But $A = X X^T \approx X^2$**: So in terms of $X$, the terms are:
  - $X$
  - $A X = (X X^T) X \approx X^3$
  - $A^2 X = (X X^T)^2 X \approx X^5$
- **Result**: It is a **5th-degree (Quintic) polynomial** acting on the singular values.

</v-clicks>

---
layout: center
---

# Why Newton-Schulz Works?

$$
\begin{align*}
G’ &:= aG + b(GG^\top)G + c(GG^\top)^2G \\
&\xrightarrow[\text{Factor G}]{} (aI + b(GG^\top) + c(GG^\top)^2)G \\ % # 
&\xrightarrow[\text{SVD on G}]{} (aI + b(GG^\top) + c(GG^\top)^2)USV^\top \\ % # 
&\xrightarrow[(AA^T)^k = US^{2k}U^T]{} (aI + bUS^2U^\top + cUS^4U^\top)USV^\top \\  % # 
&\xrightarrow[\text{U from right}]{} (aU + bUS^2 + cUS^4)SV^\top \\  % get 
&\xrightarrow[\text{Factor U left}]{} U(a + bS^2 + cS^4)SV^\top \\  % get U out from left
&\xrightarrow[\text{S from right}]{} U(aS + bS^3 + cS^5)V^\top % # US^kU^T remains
\end{align*}
$$

> We get a diagonal matrix of singular values in the end, where our polynomial is applied element-wise. Since the polynomial drives scalars to 1 as proven earlier, in $S^k$, we have $S \to I$ as $k \to \infty$. Therefore $G \to UIV^\top = UV^\top$, which is an orthogonal matrix as both of the multiplicands are orthogonal.


---
layout: center
---

# Relationship to Prior Optimizers

<div class="grid grid-cols-3 gap-2 text-[10px] leading-tight mt-4">

<div>

### Shampoo
*(Gupta et al. 2018)*

Without state accumulation, Shampoo simplifies to an orthogonal update:

$$
\begin{align*}
W_{t+1} &= W_t - \eta (G_tG_t^\top)^{-\frac{1}{4}}G_t(G_t^\top G_t)^{-\frac{1}{4}} \\
&= W_t - \eta (US^2U^\top)^{-\frac{1}{4}} (USV^\top) (VS^2V^\top)^{-\frac{1}{4}} \\
&= W_t - \eta (US^{-\frac{1}{2}}U^\top) (USV^\top) (VS^{-\frac{1}{2}}V^\top) \\
&= W_t - \eta US^{-\frac{1}{2}}SS^{-\frac{1}{2}}V^\top \\
&= W_t - \eta UV^\top
\end{align*}
$$

**Comparison to Muon:**

Muon $\approx$ "Accumulation-free" Shampoo with Momentum.
<span class="text-red-400">**Issue**</span>: Relies on **Inverse-4th roots**, creating significantly higher wallclock and FLOP overhead compared to Newton-Schulz.

</div>

<div>

### Orthogonal-SGDM
*(Tuddenham et al. 2022)*

**Closest** relative to Muon, effectively doing the **same operations but in reverse order**:

1. Get Gradient $G$
2. **Orthogonalize $G \to O$** (via **Full SVD**)
3. Apply Momentum $M \leftarrow \mu M + O$
4. Update Weights

**Comparison to Muon:**

<span class="text-red-400">**Issue**</span>: **Reversal matters**—applying momentum *after* orthogonalization performs worse. Furthermore, it uses **Exact Full SVD** (not even randomized), which is computationally far heavier than Newton-Schulz.

</div>

<div>

### RMSspectral
*(Carlson et al. 2015)*

Proposed optimizing Restricted Boltzmann Machines by orthogonalizing gradient estimates via SVD.

**Key Points:**
- Uses **SVD** (or Randomized SVD) for orthogonalization.
- Scales by nuclear norm.
- Hybridized with RMSProp.

**Comparison to Muon:**

<span class="text-red-400">**Issue**</span>: **Lacked Momentum**. Momentum is essential for SOTA performance. Additionally, even randomized SVD approaches are less efficient than the hardware-friendly Newton-Schulz steps used in Muon.

</div>

</div>


---
layout: center
---

# Why Newton-Schulz?

<v-clicks>

- **SVD / Eigendecomposition**: Accurate but computationally expensive ($O(N^3)$) and hard to parallelize efficiently on GPUs for large matrices.
- **Gram-Schmidt**: Inherently sequential (column by column). Very slow on modern hardware.
- **Newton-Schulz**: 
  - Only uses **Matrix Multiplication** (GPUs are optimized for Gemm (General Matrix Multiplication)).
  - **Quintic Convergence**: Error decreases as $\epsilon \to O(\epsilon^5)$. Computes orthogonalization in very few steps (5 steps is plenty).
  - **Normalization**: Pre-normalizing by Frobenius norm ensures eigenvalues are within the convergence basin, preventing numerical explosion.

</v-clicks>

---
layout: center
---

# Scaling Up Muon (Moonshot)

<div class="grid grid-cols-3 gap-2 text-[10px] leading-tight mt-4">

<div>

### 1. Weight Decay
*(Addressing Unbounded Growth)*

**What Muon Lacked:**
Vanilla Muon lacks weight decay. On large-scale training (100B+ tokens), weights and layer output RMS grow uncontrollably, exceeding the **bf16** dynamic range and hurting performance.

**Moonshot's Addition:**
Integrated standard AdamW-style weight decay:
$$
W_t = W_{t-1} - \eta_t(O_t + \lambda W_{t-1})
$$

**Outcome:**
Prevents numerical instability and outperforms Vanilla Muon in the over-train regime.

</div>

<div>

### 2. Consistent Update RMS
*(Addressing Shape Bias)*

**What Muon Lacked:**
Muon's update RMS varies by parameter shape ($[A, B]$), following $\text{RMS} \propto \frac{1}{\sqrt{\max(A, B)}}$.
- **Large matrices** (e.g. MLP) $\to$ Updates too small.
- **Small matrices** (e.g. GQA heads) $\to$ Updates too large (instability).

**Moonshot's Addition:**
Scale the update by $\sqrt{\max(A, B)}$ to cancel this effect.

**Outcome:**
Ensures consistent update magnitude across all parameter shapes.

</div>

<div>

### 3. Matching AdamW
*(Unified Hyperparameters)*

**What Muon Lacked:**
Muon (matrices) and AdamW (vectors) operated at different update scales, requiring separate hyperparameter tuning.

**Moonshot's Addition:**
Scaled Muon's RMS to match AdamW's empirical range ($0.2 - 0.4$):
$$
W_t = W_{t-1} - \eta_t(0.2 \cdot O_t \cdot \sqrt{\max(A, B)} + \lambda W_{t-1})
$$

**Outcome:**
Allows directly reusing **AdamW's** learning rate ($\eta$) and weight decay ($\lambda$) for Muon.

</div>

</div>

<div class="mt-4 text-[10px] opacity-75 text-center">

*Note: The report contains further analysis on distribution and additional insights that are outside the scope of this summary.*

</div>

---
layout: center
---

![](./assets/moonshot.png)

---
layout: center
---

# Moonshot New LLMs ***Kimi K2*** and ***Kimi K2.5*** Varients are Trained by Moonshot Varient of Muon

---
layout: center
---

# Two Ideas for Further Research

- **Mixed application of Quintic formulas**: 4 Iteration of g for faster convergence followed by 2 iteration of f for a better epsilon, my results are in the next page, and they out perform 9 iteration of f, while maintaining a negligable $\epsilon$.
- Analyzing a Frobenius-only approach

---
layout: center
---

![](./assets/my_iter.png)

---
layout: center
---

![](./assets/my_iter-zoom.png)

---
layout: center
---

![](./assets/pareto-frontier.png)

---
layout: center
---

![](./assets/my_iter-zoom.png)

---
layout: center
---

# Key References

- [Adam: A Method for Stochastic Optimization - by Kingma & Ba](https://arxiv.org/abs/1412.6980)
- [Decoupled Weight Decay Regularization - by Loshchilov & Hutter](https://arxiv.org/abs/1711.05101)
- [Old Optimizer, New Norm: An Anthology - by Bernstein et al.](https://arxiv.org/pdf/2409.20325)
- [Muon: An optimizer for hidden layers in neural networks - by K. Jordan et al.](https://kellerjordan.github.io/posts/muon/)
- [Muon is Scalable for LLM Training - by Moonshot & UCLA](https://arxiv.org/pdf/2502.16982)


<!--methods of orthogonalization  -->
<!-- solution to curse of dimensionality and crazy explosion out of range and why it is important  -->
<!-- paper's which did it already , comparing muon loss with others -->
