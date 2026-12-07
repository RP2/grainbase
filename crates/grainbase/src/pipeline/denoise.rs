//! Noise-model denoise on corrected densities, before the print placement.
//!
//! The density transform amplifies transmittance noise in proportion to
//! `1 / (t ln10)`. Measured on the maintainer's scan, the per-pixel noise of the
//! corrected densities is about 0.010 logD in red, 0.015 in green and 0.060 in
//! blue (the blue layer passes almost no light through the orange mask), and it
//! is **common-mode**: the channel noises are positively correlated
//! (`σ(R−G) = 0.014` against `√(σR²+σG²) = 0.019`), because the noise source is
//! a fluctuation in the light, not in the film. A chroma-only filter therefore
//! does nothing; the coloured appearance is a luminance fluctuation on a
//! coloured patch.
//!
//! The noise is also **multi-scale**. Measured on the corrected planes, a 5×5
//! filter removes 15% of it, a σ1.5 Gaussian 37%, σ4 70% and σ8 90%: the energy
//! sits above a few pixels, in the illumination field and the film base rather
//! than in per-pixel shot noise. So the filter is a guided filter (He, Sun &
//! Tang, ECCV 2010) with a wide radius: it averages within the window while
//! following edges, which removes low-frequency mottle without softening them.
//! Its cost is independent of the radius.
//!
//! The strength is measured, not set: each plane's noise comes from the robust
//! difference of adjacent pixels, and the regularisation is a multiple of its
//! variance. This is the standard edge-preserving denoise over the standard
//! noise model (Foi et al., IEEE TIP 2008), applied before the tone placement —
//! the position darktable's profiled denoise occupies relative to negadoctor.
//!
//! Filtering luminance necessarily touches film grain, which shares its scale.
//! That is accepted: grain that cannot be distinguished from visible speckle is
//! not a look a renderer can protect.

/// Radius of the guided filter's window, in pixels.
///
/// The measured noise energy extends past 8 px; sixteen covers the mottle while
/// staying local to a patch's interior.
const RADIUS: usize = 16;

/// Regularisation width, in multiples of the measured noise.
const REGULARISATION_SIGMAS: f32 = 2.0;

/// Lower bound on the measured noise, so a flat plane does not collapse the
/// regularisation to zero.
const MIN_SIGMA: f32 = 1e-4;

/// The per-pixel noise of one plane, in the plane's units.
///
/// The robust estimate is the median absolute difference of horizontally
/// adjacent samples: for independent Gaussian noise that difference has a
/// standard deviation of `sqrt(2)·σ`, and its median is `0.6745` of that. The
/// median ignores real edges, which are a small fraction of the samples.
#[must_use]
pub fn estimate_sigma(plane: &[f32], width: usize) -> f32 {
    if width < 2 || plane.len() < width * 2 {
        return MIN_SIGMA;
    }
    let mut differences: Vec<f32> = Vec::with_capacity(plane.len() / 8);
    for row in plane.chunks_exact(width).step_by(4) {
        for pair in row.windows(2).step_by(2) {
            let difference = pair[1] - pair[0];
            if difference.is_finite() {
                differences.push(difference.abs());
            }
        }
    }
    if differences.is_empty() {
        return MIN_SIGMA;
    }
    let middle = differences.len() / 2;
    let (_, median, _) = differences.select_nth_unstable_by(middle, f32::total_cmp);
    let sigma = *median / (0.674_489_75 * std::f32::consts::SQRT_2);
    sigma.max(MIN_SIGMA)
}

/// Mean over a `(2r+1)²` window, by two separable running sums.
///
/// Coordinates are clamped at the edges. Cost is linear in the pixel count and
/// independent of the radius.
#[expect(
    clippy::cast_precision_loss,
    reason = "prefix sums are index arithmetic over the plane's own dimensions"
)]
#[must_use]
fn box_mean(plane: &[f32], width: usize, height: usize, radius: usize) -> Vec<f32> {
    let radius = radius
        .min(width.saturating_sub(1))
        .min(height.saturating_sub(1));
    let mut horizontal = vec![0.0f32; plane.len()];
    let mut prefix = vec![0.0f32; width.max(height) + 1];
    for (y, row) in plane.chunks_exact(width).enumerate() {
        let base = y * width;
        prefix[0] = 0.0;
        for x in 0..width {
            prefix[x + 1] = prefix[x] + row[x];
        }
        for x in 0..width {
            let left = x.saturating_sub(radius);
            let right = (x + radius).min(width - 1);
            let count = (right - left + 1) as f32;
            horizontal[base + x] = (prefix[right + 1] - prefix[left]) / count;
        }
    }

    let mut out = vec![0.0f32; plane.len()];
    for x in 0..width {
        prefix[0] = 0.0;
        for y in 0..height {
            prefix[y + 1] = prefix[y] + horizontal[y * width + x];
        }
        for y in 0..height {
            let top = y.saturating_sub(radius);
            let bottom = (y + radius).min(height - 1);
            let count = (bottom - top + 1) as f32;
            out[y * width + x] = (prefix[bottom + 1] - prefix[top]) / count;
        }
    }
    out
}

/// Guided filter of one plane with a regularisation variance of `epsilon`.
///
/// The plane guides itself. Where the local variance is small (noise), the
/// output tends to the local mean; where it is large (an edge), the output
/// follows the input. A constant plane is unchanged.
#[must_use]
pub fn guided_filter(plane: &[f32], width: usize, height: usize, epsilon: f32) -> Vec<f32> {
    if width == 0 || height == 0 || plane.len() != width * height {
        return plane.to_vec();
    }
    let epsilon = epsilon.max(f32::MIN_POSITIVE);

    let mean = box_mean(plane, width, height, RADIUS);
    let squared: Vec<f32> = plane.iter().map(|value| value * value).collect();
    let mean_squared = box_mean(&squared, width, height, RADIUS);

    let mut scale = vec![0.0f32; plane.len()];
    let mut offset = vec![0.0f32; plane.len()];
    for index in 0..plane.len() {
        let variance = (mean_squared[index] - mean[index] * mean[index]).max(0.0);
        let a = variance / (variance + epsilon);
        scale[index] = a;
        offset[index] = mean[index] * (1.0 - a);
    }

    let mean_scale = box_mean(&scale, width, height, RADIUS);
    let mean_offset = box_mean(&offset, width, height, RADIUS);

    plane
        .iter()
        .zip(mean_scale.iter().zip(&mean_offset))
        .map(|(value, (a, b))| a * value + b)
        .collect()
}

/// Denoises corrected density planes at the strength each one's own noise
/// implies.
///
/// `planes` holds the three corrected density planes. Each is filtered with a
/// regularisation derived from its own measured noise, so the starved blue
/// channel is smoothed more than the clean red one. `strength` scales the
/// measured noise (1.0 is the measured value); zero returns the planes
/// untouched.
pub fn denoise_density(planes: &mut [Vec<f32>; 3], width: usize, height: usize, strength: f32) {
    if strength <= 0.0 || width == 0 || height == 0 {
        return;
    }
    for plane in planes.iter_mut() {
        if plane.len() != width * height {
            continue;
        }
        let sigma = estimate_sigma(plane, width) * strength;
        let epsilon = (REGULARISATION_SIGMAS * sigma).powi(2);
        *plane = guided_filter(plane, width, height, epsilon);
    }
}

#[cfg(test)]
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "test indices are small and fit exactly in the target types"
)]
mod tests {
    use super::*;

    /// Deterministic pseudo-noise in `-0.5..0.5`, so tests are reproducible.
    fn noise(index: usize, seed: u32) -> f32 {
        let mut value = (index as u32).wrapping_mul(1_664_525).wrapping_add(seed);
        value ^= value >> 13;
        value = value.wrapping_mul(2_654_435_761);
        (value as f32 / u32::MAX as f32) - 0.5
    }

    #[test]
    fn the_noise_estimate_recovers_a_known_sigma() {
        let (width, height) = (256usize, 256usize);
        let amplitude = 0.08f32;
        let plane: Vec<f32> = (0..width * height)
            .map(|index| 0.5 + amplitude * noise(index, 7))
            .collect();
        let sigma = estimate_sigma(&plane, width);
        let expected = amplitude / 12.0f32.sqrt();
        assert!(
            (sigma - expected).abs() < expected * 0.25,
            "expected about {expected}, got {sigma}"
        );
    }

    #[test]
    fn a_flat_plane_is_unchanged() {
        let plane = vec![0.37f32; 64 * 48];
        let out = guided_filter(&plane, 64, 48, 0.01);
        for value in out {
            assert!((value - 0.37).abs() < 1e-6, "got {value}");
        }
    }

    #[test]
    fn common_mode_noise_is_reduced() {
        let (width, height) = (128usize, 128usize);
        let amplitude = 0.05f32;
        let mut planes: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.0f32; width * height]);
        for offset in 0..width * height {
            let grain = amplitude * noise(offset, 11);
            for plane in &mut planes {
                plane[offset] = 0.4 + grain;
            }
        }
        let before = estimate_sigma(&planes[0], width);
        denoise_density(&mut planes, width, height, 1.0);
        let after = estimate_sigma(&planes[0], width);
        assert!(
            after < before * 0.4,
            "common-mode noise should fall: {before} -> {after}"
        );
    }

    #[test]
    fn noise_is_reduced_while_an_edge_is_kept() {
        let (width, height) = (192usize, 192usize);
        let amplitude = 0.04f32;
        let clean = |x: usize| if x < 96 { 0.2f32 } else { 0.8f32 };
        let noisy: Vec<f32> = (0..width * height)
            .map(|index| clean(index % width) + amplitude * noise(index, 11))
            .collect();
        let mut planes = [noisy.clone(), noisy.clone(), noisy.clone()];
        denoise_density(&mut planes, width, height, 1.0);
        let out = &planes[0];

        let sigma = estimate_sigma(&noisy, width);
        let residual = estimate_sigma(out, width);
        assert!(
            residual < sigma * 0.5,
            "noise should fall: {sigma} -> {residual}"
        );

        let left = out[48 * width + 40];
        let right = out[48 * width + 152];
        assert!((left - 0.2).abs() < 0.03, "left edge: {left}");
        assert!((right - 0.8).abs() < 0.03, "right edge: {right}");
    }

    #[test]
    fn zero_strength_is_a_pass_through() {
        let mut planes = [vec![0.1f32; 100], vec![0.2; 100], vec![0.3; 100]];
        let before = planes.clone();
        denoise_density(&mut planes, 10, 10, 0.0);
        assert_eq!(planes, before);
    }
}
