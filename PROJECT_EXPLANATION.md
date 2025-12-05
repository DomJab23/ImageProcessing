# Image Denoising Project - Complete Code Explanation

## Overview
This project implements various image denoising techniques, comparing classical filters, gradient-based optimization methods, and Particle Swarm Optimization (PSO). The goal is to remove noise from grayscale images while preserving important features.

---

## Table of Contents
1. [Image Loading and Normalization](#1-image-loading-and-normalization)
2. [Adding Noise](#2-adding-noise)
3. [Classical Denoising Filters](#3-classical-denoising-filters)
4. [Optimization-Based Denoising](#4-optimization-based-denoising)
5. [Particle Swarm Optimization (PSO)](#5-particle-swarm-optimization-pso)
6. [PSO TV Denoising on Patches](#6-pso-tv-denoising-on-patches)

---

## 1. Image Loading and Normalization

### What it does:
- Loads a standard test image (camera image from scikit-image)
- Normalizes pixel values to the range [0, 1]

### Code explanation:
```python
image_original = data.camera()
image_normalized = img_as_float(image_original)
```

**Why normalize?**
- Many algorithms work better with normalized values
- Prevents numerical overflow/underflow
- Makes parameter tuning more consistent

**Key concept:** Original image has pixel values 0-255 (uint8), normalized image has values 0.0-1.0 (float64).

---

## 2. Adding Noise

### What it does:
Adds different types of noise to test denoising algorithms:
- **Gaussian noise**: Random noise from normal distribution
- **Salt & Pepper noise**: Random black/white pixels
- **Speckle noise**: Multiplicative noise

### Code explanation:
```python
image_noisy_gaussian = random_noise(image_normalized, 'gaussian', var=noise_sigma**2)
```

**Parameters:**
- `var`: Variance of Gaussian noise (σ² where σ = 0.1)
- Higher variance = more noise

**Why add noise artificially?**
- Allows us to compare with ground truth (original clean image)
- Enables quantitative evaluation (PSNR, SSIM)

---

## 3. Classical Denoising Filters

### 3.1 Mean Filter (Box Blur)
**How it works:**
- Replaces each pixel with the average of its neighbors
- Simple but effective for Gaussian noise
- **Downside**: Blurs edges

```python
image_mean = uniform_filter(image_noisy_gaussian, size=kernel_size)
```

### 3.2 Median Filter
**How it works:**
- Replaces each pixel with the median of its neighbors
- **Advantage**: Preserves edges better than mean filter
- Excellent for salt & pepper noise

```python
image_median = median_filter(image_noisy_gaussian, size=kernel_size)
```

### 3.3 Bilateral Filter
**How it works:**
- Averages pixels that are both spatially close AND similar in intensity
- **Two parameters:**
  - `sigma_spatial`: How far to look for neighbors
  - `sigma_color`: How similar intensities must be
- **Advantage**: Preserves edges while smoothing

```python
image_bilateral = denoise_bilateral(image_noisy_gaussian, 
                                     sigma_color=0.1, 
                                     sigma_spatial=1.5)
```

### Evaluation Metrics

**PSNR (Peak Signal-to-Noise Ratio):**
- Measures difference between clean and denoised images
- Higher is better (measured in dB)
- Formula: `10 * log10(MAX² / MSE)`

**SSIM (Structural Similarity Index):**
- Measures perceptual similarity (0 to 1)
- Considers luminance, contrast, and structure
- Closer to 1 is better

---

## 4. Optimization-Based Denoising

### Mathematical Background

Both Tikhonov and TV methods solve optimization problems:
**Minimize: E(u) = Data_Fidelity + λ × Regularization**

- **Data Fidelity**: `||u - f||²` (keep solution close to noisy image)
- **Regularization**: Enforces smoothness
- **λ**: Balance between fidelity and smoothness

### 4.1 Tikhonov Regularization

**Objective Function:**
```
E(u) = ||u - f||² + λ||∇u||²
```

**What it means:**
- Minimize squared difference from noisy image
- Penalize large gradients (enforce smoothness)
- Uses L2 norm (Euclidean distance)

**Gradient Descent Update:**
```python
gradient = 2(u - f) + 2λ × Laplacian(u)
u = u - step_size × gradient
```

**Key Functions:**

1. **Compute Gradient:**
```python
grad_x[:, :-1] = image[:, 1:] - image[:, :-1]  # Forward difference in x
grad_y[:-1, :] = image[1:, :] - image[:-1, :]  # Forward difference in y
```

2. **Compute Divergence (Laplacian):**
- Laplacian = -div(∇u)
- Measures how much pixel differs from neighbors
- Used in regularization term

**Properties:**
- Creates smooth results
- May over-smooth edges
- Fast convergence

### 4.2 Total Variation (TV) Regularization

**Objective Function:**
```
E(u) = ||u - f||² + λ × TV(u)
where TV(u) = Σ sqrt(|∇u_x|² + |∇u_y|²)
```

**What makes TV different from Tikhonov:**
- Uses L1 norm instead of L2
- **Better edge preservation**
- Non-smooth optimization (needs special handling)

**Gradient Descent Update:**
```python
# Normalize gradients to avoid division by zero
grad_mag = sqrt(grad_x² + grad_y² + ε)
grad_x_norm = grad_x / grad_mag
grad_y_norm = grad_y / grad_mag

# Total gradient
gradient = 2(u - f) + λ × (-div(normalized_gradients))
u = u - step_size × gradient
```

**Why TV is better for images:**
- Allows sharp edges (gradient can be large)
- Smooths flat regions (small gradients)
- Preserves important features

---

## 5. Particle Swarm Optimization (PSO)

### What is PSO?

PSO is a **population-based optimization algorithm** inspired by bird flocking:
- Multiple "particles" explore the search space
- Each particle has position and velocity
- Particles share information about best locations found

### PSO Algorithm Steps:

1. **Initialize**: Random positions and velocities
2. **Evaluate**: Calculate fitness (objective function) for each particle
3. **Update Personal Best**: If current position is better than particle's history
4. **Update Global Best**: Best position found by any particle
5. **Update Velocity**:
   ```
   v = w×v + c₁×r₁×(personal_best - position) + c₂×r₂×(global_best - position)
   ```
   - `w`: Inertia weight (momentum)
   - `c₁`: Cognitive parameter (self-confidence)
   - `c₂`: Social parameter (swarm confidence)
   - `r₁, r₂`: Random values [0,1]

6. **Update Position**: `position = position + velocity`
7. **Repeat** until convergence

### 5.1 PSO for Gaussian Filter (1D Optimization)

**Goal:** Find optimal sigma (σ) for Gaussian filter

**Search Space:** σ ∈ [0.1, 5.0]

**Objective Function:**
```python
def gaussian_objective(sigma):
    denoised = gaussian_filter(image_noisy, sigma=sigma)
    return -psnr(clean, denoised)  # Minimize negative PSNR = Maximize PSNR
```

**Why this works:**
- PSO explores different sigma values
- Evaluates each by applying filter and computing PSNR
- Converges to sigma that gives highest PSNR

**Advantages:**
- No manual parameter tuning needed
- Finds globally optimal sigma
- Can escape local minima

### 5.2 PSO for Bilateral Filter (2D Optimization)

**Goal:** Find optimal (sigma_color, sigma_spatial)

**Search Space:** 
- sigma_color ∈ [0.01, 0.3]
- sigma_spatial ∈ [0.5, 5.0]

**Challenges:**
- 2D search space (more complex)
- Bilateral filter is computationally expensive
- Takes longer to run

**Implementation differences:**
```python
positions = np.zeros((n_particles, 2))  # 2D positions
velocities = np.zeros((n_particles, 2))  # 2D velocities
```

---

## 6. PSO TV Denoising on Patches

### Why Patches?

**Problem:** Optimizing all pixels of a full image is computationally prohibitive
- Full image: 512×512 = 262,144 dimensions!
- Too slow for PSO

**Solution:** Work on small patches (32×32 = 1,024 dimensions)

### How it Works:

**Extract Patch:**
```python
clean_patch = image_normalized[200:232, 200:232]  # 32×32 region
noisy_patch = image_noisy_gaussian[200:232, 200:232]
```

**Optimization Problem:**
Each particle represents a complete denoised patch (1024 pixel values)

**Cost Function:**
```python
Cost = Data_Fidelity + λ × TV_Regularization

Data_Fidelity = Σ(patch - noisy_patch)²
TV = Σ sqrt(grad_x² + grad_y²)
```

**PSO Process:**
1. Initialize 30 particles as slight variations of noisy patch
2. Each particle = possible denoised patch
3. Evaluate cost for each particle
4. Update particles based on PSO rules
5. Converge to low-cost (high-quality) denoised patch

### Gradient Computation Fix:

**Problem:** Gradients have incompatible shapes
- `grad_x` has shape (32, 31) - one less column
- `grad_y` has shape (31, 32) - one less row

**Solution:**
```python
min_rows = min(grad_x.shape[0], grad_y.shape[0])  # 31
min_cols = min(grad_x.shape[1], grad_y.shape[1])  # 31
tv = sqrt(grad_x[:31, :31]² + grad_y[:31, :31]²)  # Compatible shapes
```

### Comparison: Gradient-based vs PSO-based TV

**Gradient-based TV:**
- Fast (few iterations needed)
- Deterministic (same result each time)
- May get stuck in local minima

**PSO-based TV:**
- Slower (many particles, many iterations)
- Stochastic (different results each run)
- Better at finding global optimum
- More flexible (can optimize any cost function)

---

## Key Concepts Summary

### 1. Regularization
**Purpose:** Prevent overfitting to noisy data
- **L2 (Tikhonov)**: Smooth everywhere, `||∇u||²`
- **L1 (TV)**: Piecewise smooth, allows edges, `Σ|∇u|`

### 2. Gradient Descent
- Iterative optimization method
- Move in direction opposite to gradient
- Step size controls convergence speed
- Too large = instability, too small = slow

### 3. Why PSO?
- **Derivative-free**: Works with any objective function
- **Global search**: Less likely to get stuck in local minima
- **Flexible**: Can optimize filter parameters or image pixels
- **Parallelizable**: Particles can be evaluated independently

### 4. Trade-offs

| Method | Speed | Edge Preservation | Tuning Difficulty |
|--------|-------|-------------------|-------------------|
| Mean Filter | Fast | Poor | Easy |
| Median Filter | Fast | Good | Easy |
| Bilateral | Medium | Excellent | Medium |
| Tikhonov | Medium | Poor | Medium |
| TV | Slow | Excellent | Hard |
| PSO + Filter | Slow | Depends on filter | Automatic |
| PSO + TV | Very Slow | Excellent | Medium |

---

## Results Interpretation

### PSNR Values:
- **< 20 dB**: Poor quality
- **20-25 dB**: Fair quality
- **25-30 dB**: Good quality
- **> 30 dB**: Excellent quality

### SSIM Values:
- **< 0.8**: Poor similarity
- **0.8-0.9**: Good similarity
- **> 0.9**: Excellent similarity

### Typical Results (σ = 0.1 Gaussian noise):
- Noisy: ~20 dB PSNR
- Mean/Median: ~23-25 dB
- Bilateral: ~26-28 dB
- Tikhonov: ~24-26 dB
- TV: ~27-29 dB
- PSO-optimized: ~28-30 dB

---

## Conclusion

This project demonstrates:
1. **Classical filters**: Simple, fast, but limited
2. **Optimization-based methods**: More sophisticated, better results
3. **PSO**: Automatic parameter tuning, global optimization
4. **Trade-off**: Quality vs. computational cost

**Key Takeaway:** 
The best method depends on your application:
- Need speed? → Use bilateral filter
- Need best quality? → Use TV or PSO-TV
- Need automatic tuning? → Use PSO with any filter
- Have edges to preserve? → Avoid mean filter and Tikhonov

---

## Mathematical Notation Reference

- `u`: Denoised image (what we're solving for)
- `f`: Noisy observed image
- `∇u`: Gradient of image (measures change)
- `||·||`: Norm (magnitude/size)
- `λ`: Regularization parameter (controls smoothness)
- `σ`: Standard deviation (noise level or filter width)
- `Σ`: Summation (add up all values)
- `ε`: Small constant (prevents division by zero)

---

## Further Reading

1. **Tikhonov Regularization**: Tikhonov, A.N., "Solution of incorrectly formulated problems"
2. **Total Variation**: Rudin, L.I., Osher, S., Fatemi, E., "Nonlinear total variation based noise removal algorithms"
3. **Particle Swarm Optimization**: Kennedy, J., Eberhart, R., "Particle swarm optimization"
4. **Image Denoising**: Buades, A., Coll, B., Morel, J.M., "A review of image denoising algorithms"

---

*Document generated: December 5, 2025*
