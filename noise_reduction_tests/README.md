# Real-World Noise Reduction Testing

This directory contains a comprehensive testing framework for comparing noise reduction techniques on real-world images.

## 📁 Contents

- `noise_reduction_realworld.ipynb` - Main testing notebook
- `pool_table.jpg` - Test image (pool table scene with people)
- `denoised_results/` - Output directory for comparison (created when notebook runs)

## 🎯 What This Tests

### Noise Reduction Techniques Implemented:
1. **Gaussian Blur** - Simple spatial averaging
2. **Median Filter** - Effective for salt-and-pepper noise
3. **Bilateral Filter** - Edge-preserving smoothing (OpenCV)
4. **Non-Local Means (NLM)** - State-of-the-art denoising
5. **Wavelet Denoising** - Frequency domain approach (scikit-image)
6. **Total Variation (TV)** - Optimization-based method

### Types of Noise Tested:
- Gaussian noise (additive white noise)
- Salt & Pepper noise (impulse noise)
- Speckle noise (multiplicative)

### Quality Metrics:
- **PSNR** (Peak Signal-to-Noise Ratio) - Higher is better
- **SSIM** (Structural Similarity Index) - Closer to 1.0 is better

## 🚀 Quick Start

### 1. Ensure the image is in place
Make sure `pool_table.jpg` is saved in this directory. If not, you'll need to:
- Save the attached pool table image as `pool_table.jpg` in this folder
- Or modify the notebook to use a different image path

### 2. Activate the virtual environment
```bash
source /home/klaus/ImageProcessing/.venv/bin/activate
```

### 3. Open the notebook
```bash
cd /home/klaus/ImageProcessing/ImageProcessing/noise_reduction_tests
jupyter notebook noise_reduction_realworld.ipynb
```

Or open it directly in VS Code!

### 4. Run all cells
Execute the notebook cells in order. The notebook will:
- Load the pool table image
- Add artificial noise for controlled testing
- Apply all 6 noise reduction techniques
- Calculate PSNR and SSIM metrics
- Generate comparison visualizations
- Export results for external comparison

## 📊 What You'll See

### Expected Output:
1. **Original image display** - The pool table scene
2. **Noisy versions** - Gaussian, Salt & Pepper, and Speckle noise added
3. **Denoised results** - All 6 methods side-by-side with metrics
4. **Detail preservation analysis** - Zoomed regions showing edge preservation
5. **Parameter tuning** - Finding optimal settings for NLM
6. **Exported images** - Ready for comparison with commercial tools

### Example Results (typical):
```
Gaussian Noise Reduction:
- Noisy Image:          PSNR = 20.5 dB
- Gaussian Blur:        PSNR = 24.2 dB
- Median Filter:        PSNR = 23.8 dB
- Bilateral Filter:     PSNR = 25.7 dB
- Non-Local Means:      PSNR = 27.3 dB  ← Best
- Wavelet Denoising:    PSNR = 26.8 dB
- TV Denoising:         PSNR = 26.1 dB
```

## 🔍 Comparing with Commercial Tools

### The notebook exports images to `denoised_results/` for external comparison:

### Darktable (Free, Open Source):
1. Open `02_noisy_gaussian.png` in Darktable
2. Enable **denoise (profiled)** or **denoise (non-local means)** module
3. Export the result
4. Compare visually with `06_nonlocal_means.png`

**Expected:** Darktable's profiled denoise should be comparable to our NLM

### GIMP (Free, Open Source):
1. Open `02_noisy_gaussian.png` in GIMP
2. Try **Filters → Enhance → Despeckle**
3. Or install G'MIC and use **Filters → G'MIC → Repair → Denoise**
4. Export and compare

**Expected:** G'MIC's denoise should match or exceed our wavelet method

### Affinity Photo (Commercial):
1. Open `02_noisy_gaussian.png`
2. Apply **Filters → Noise → Noise Reduction**
3. Adjust luminance and color noise sliders
4. Export and compare

**Expected:** AI-based, should outperform traditional methods

### Adobe Photoshop (Commercial):
1. Open `02_noisy_gaussian.png`
2. Try **Filter → Neural Filters → Noise Reduction**
3. Or use **Camera Raw Filter** and adjust noise reduction
4. Export and compare

**Expected:** State-of-the-art results, especially with Neural Filters

## 📐 Testing Methodology

### Why Add Artificial Noise?
The original pool table image may have some natural noise, but we don't know the "ground truth" clean image. By:
1. Starting with a clean image (original)
2. Adding controlled noise
3. Applying denoising
4. Comparing with the ground truth

We can objectively measure effectiveness with PSNR and SSIM.

### Why Multiple Noise Types?
- **Gaussian**: Most common in digital cameras (sensor noise)
- **Salt & Pepper**: Transmission errors, dead pixels
- **Speckle**: Radar, ultrasound, laser imaging

Different techniques excel at different noise types!

## 🎨 Real-World Use Cases

### When to Use Each Method:

| Method | Speed | Quality | Best For | Edge Preservation |
|--------|-------|---------|----------|-------------------|
| Gaussian Blur | ⚡⚡⚡ | ⭐⭐ | Quick preview | ❌ Poor |
| Median Filter | ⚡⚡⚡ | ⭐⭐⭐ | Salt & Pepper | ⚠️ OK |
| Bilateral | ⚡⚡ | ⭐⭐⭐⭐ | General photos | ✅ Good |
| Non-Local Means | ⚡ | ⭐⭐⭐⭐⭐ | High quality | ✅ Excellent |
| Wavelet | ⚡⚡ | ⭐⭐⭐⭐ | Textures | ✅ Good |
| Total Variation | ⚡ | ⭐⭐⭐⭐ | Cartoons, drawings | ⚠️ Smooths |

### Scene-Specific Tips:

**Pool Table Image Contains:**
- Sharp edges (balls, table boundaries) → Test edge preservation
- Smooth areas (table felt) → Should be uniform after denoising
- People (complex textures) → Check for over-smoothing
- Lighting (ceiling) → Look for texture preservation

## 🔬 Advanced Experiments

Try these in the notebook:

1. **Test on the original** (without adding noise):
   ```python
   # In the notebook, use img_float directly as input
   result = apply_nlm_denoising(img_float, h=0.05)
   ```

2. **Adjust parameters**:
   - NLM: Try different `h` values (0.05-0.20)
   - Bilateral: Adjust `sigma_color` and `sigma_space`
   - Median: Test different kernel sizes (3, 5, 7)

3. **Combine methods**:
   ```python
   # First median to remove outliers, then bilateral to smooth
   step1 = apply_median_filter(noisy, size=3)
   step2 = apply_bilateral_filter(step1)
   ```

4. **Regional denoising**:
   - Apply strong denoising to smooth areas (sky, walls)
   - Apply mild denoising to detailed areas (faces, text)

## 📝 Deliverables for Assignment

1. ✅ Implementation of multiple noise reduction techniques
2. ✅ Testing on real-world image (pool table)
3. ✅ Quantitative comparison (PSNR, SSIM)
4. ✅ Visual comparison (side-by-side plots)
5. ✅ Export capability for external tool comparison
6. ✅ Documentation of results and recommendations

### To Complete the Assignment:
1. Run the entire notebook
2. Take screenshots of the comparison plots
3. Export denoised images
4. Test at least 2 commercial tools (Darktable + GIMP are free!)
5. Document your findings in a report:
   - Which method worked best for the pool table image?
   - How do the results compare with Darktable/GIMP/Photoshop?
   - What's the tradeoff between speed and quality?
   - When would you use each method?

## 🐛 Troubleshooting

### "Image not found" error:
- Make sure `pool_table.jpg` exists in this directory
- Check the file path in the notebook
- Try using an absolute path

### Slow execution:
- NLM is computationally intensive (especially on large images)
- Set `fast_mode=True` (already enabled)
- Reduce image size for testing:
  ```python
  from skimage.transform import rescale
  img_small = rescale(img_float, 0.5, channel_axis=-1)
  ```

### Missing packages:
```bash
pip install numpy matplotlib pillow opencv-python scikit-image scipy
```

## 📚 References

- [scikit-image Denoising](https://scikit-image.org/docs/stable/auto_examples/filters/plot_denoise.html)
- [OpenCV Bilateral Filter](https://docs.opencv.org/master/d4/d13/tutorial_py_filtering.html)
- [Non-Local Means Paper](https://www.ipol.im/pub/art/2011/bcm_nlm/)
- [Darktable Manual](https://docs.darktable.org/usermanual/stable/en/)

## 🎉 Have Fun!

Noise reduction is both an art and a science. Experiment with different parameters, try different images, and see what works best for your use case!

---

**Created:** December 2025  
**Course:** Image Processing  
**Topic:** Real-World Noise Reduction Testing
