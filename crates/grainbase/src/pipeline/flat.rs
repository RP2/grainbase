//! Flat-field gain from a blank light-table capture.
//!
//! The light table, the lens and the sensor response are never perfectly even,
//! and their product varies slowly across the frame. Measured on the
//! maintainer's rig, a bare-table capture carries a smooth field of about ±4%
//! across the frame, and correcting by it cuts the border's low-frequency
//! variation by four times. It is a per-channel multiplication in linear light,
//! before the density transform, so it changes no tone and blurs nothing.
//!
//! The gain is stored coarsely. The field is smooth by construction (it is a
//! lens and a panel, not a picture), so a small grid sampled bilinearly is
//! enough and keeps the correction cheap for a 24 MP frame.
//!
//! This is the one calibration artifact the maintainer supplies by hand: one
//! bare-table frame per rig, lens, aperture, focus and table brightness. Without
//! it the pipeline still works; it is simply less even.

use crate::image::LinearImage;

/// Long side of the stored gain grid.
///
/// The field varies over tens of pixels at the shortest, so a few hundred
/// samples along the long side resolves it with room to spare.
const GRID_LONG_SIDE: usize = 256;

/// Lower edge of the lit area, as a fraction of the brightest cell.
///
/// Cells darker than this are the holder or the frame's edge, not the table.
const LIT_FRACTION: f32 = 0.35;

/// A per-channel multiplicative correction, sampled bilinearly.
#[derive(Debug, Clone, PartialEq)]
pub struct FlatField {
    width: usize,
    height: usize,
    /// Gain per channel, row-major, `GRID` geometry.
    gain: [Vec<f32>; 3],
}

impl FlatField {
    /// Builds the gain from a decoded, oriented blank capture.
    ///
    /// Each channel is normalised by the mean of its lit area, so the gain is
    /// relative and the blank's exposure level does not matter. A blank with no
    /// usable lit area returns `None` and the caller does no correction.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the gain is bounded to 0.25..=4.0 before the narrowing"
    )]
    #[must_use]
    pub fn from_blank(blank: &LinearImage) -> Option<Self> {
        let (width, height) = grid_size(blank.width as usize, blank.height as usize);
        if width == 0 || height == 0 {
            return None;
        }
        let block_x = (blank.width as usize).div_ceil(width);
        let block_y = (blank.height as usize).div_ceil(height);
        if block_x == 0 || block_y == 0 {
            return None;
        }

        let (pixels, _remainder) = blank.data.as_chunks::<3>();
        let source_width = blank.width as usize;
        let mut sums = vec![[0.0f64; 3]; width * height];
        let mut counts = vec![0.0f64; width * height];
        for y in 0..height {
            for x in 0..width {
                let mut total = [0.0f64; 3];
                let mut count = 0.0f64;
                for sy in y * block_y..((y + 1) * block_y).min(blank.height as usize) {
                    for sx in x * block_x..((x + 1) * block_x).min(source_width) {
                        let pixel = pixels[sy * source_width + sx];
                        for channel in 0..3 {
                            total[channel] += f64::from(pixel[channel]);
                        }
                        count += 1.0;
                    }
                }
                if count > 0.0 {
                    sums[y * width + x] = [total[0] / count, total[1] / count, total[2] / count];
                    counts[y * width + x] = 1.0;
                }
            }
        }

        let mut gain = [
            vec![1.0f32; width * height],
            vec![1.0f32; width * height],
            vec![1.0f32; width * height],
        ];
        let mut any_lit = false;
        for channel in 0..3 {
            let level = sums
                .iter()
                .zip(&counts)
                .filter(|(_, count)| **count > 0.0)
                .map(|(cell, _)| cell[channel])
                .fold(0.0f64, f64::max);
            if level <= f64::EPSILON {
                continue;
            }
            let threshold = level * f64::from(LIT_FRACTION);
            let mut lit_sum = 0.0f64;
            let mut lit_count = 0.0f64;
            for (cell, count) in sums.iter().zip(&counts) {
                if *count > 0.0 && cell[channel] >= threshold {
                    lit_sum += cell[channel];
                    lit_count += 1.0;
                }
            }
            if lit_count == 0.0 {
                continue;
            }
            any_lit = true;
            let mean = lit_sum / lit_count;
            for index in 0..width * height {
                if counts[index] > 0.0 && sums[index][channel] > 0.0 {
                    gain[channel][index] = (mean / sums[index][channel]).clamp(0.25, 4.0) as f32;
                }
            }
        }

        if !any_lit {
            return None;
        }

        Some(Self {
            width,
            height,
            gain,
        })
    }

    /// Applies the gain to a frame, returning a corrected copy.
    ///
    /// # Panics
    ///
    /// Panics only if the copy's sample count disagreed with its dimensions,
    /// which cannot happen for a same-size copy of the input.
    #[must_use]
    pub fn flatten(&self, image: &LinearImage) -> LinearImage {
        let (pixels, _remainder) = image.data.as_chunks::<3>();
        let mut out = image.data.clone();
        let source_width = image.width as usize;
        let source_height = image.height as usize;
        for y in 0..source_height {
            let gy = grid_coordinate(y, source_height, self.height);
            for x in 0..source_width {
                let gx = grid_coordinate(x, source_width, self.width);
                let index = y * source_width + x;
                for channel in 0..3 {
                    out[index * 3 + channel] =
                        pixels[index][channel] * self.sample(channel, gx, gy);
                }
            }
        }
        LinearImage::new(image.width, image.height, out).expect("same dimensions")
    }

    /// Bilinear sample of one channel's gain at fractional grid coordinates.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "grid coordinates are non-negative and bounded by the grid size"
    )]
    fn sample(&self, channel: usize, x: f32, y: f32) -> f32 {
        let x0 = (x.floor() as usize).min(self.width.saturating_sub(1));
        let y0 = (y.floor() as usize).min(self.height.saturating_sub(1));
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let fx = x - x0 as f32;
        let fy = y - y0 as f32;
        let at = |gx: usize, gy: usize| self.gain[channel][gy * self.width + gx];
        let top = at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx;
        let bottom = at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx;
        top * (1.0 - fy) + bottom * fy
    }
}

/// The stored grid's dimensions, keeping the capture's aspect ratio.
fn grid_size(width: usize, height: usize) -> (usize, usize) {
    if width == 0 || height == 0 {
        return (0, 0);
    }
    if width >= height {
        let grid_width = GRID_LONG_SIDE.min(width);
        (grid_width.max(2), (height * grid_width / width).max(2))
    } else {
        let grid_height = GRID_LONG_SIDE.min(height);
        ((width * grid_height / height).max(2), grid_height.max(2))
    }
}

/// A pixel coordinate as a fractional coordinate on the gain grid.
#[expect(
    clippy::cast_precision_loss,
    reason = "pixel coordinates are exact in f32 below 2^24, and a gain grid lookup does not need more"
)]
fn grid_coordinate(position: usize, size: usize, grid: usize) -> f32 {
    if size <= 1 || grid <= 1 {
        return 0.0;
    }
    (position as f32) * ((grid - 1) as f32) / ((size - 1) as f32)
}

#[cfg(test)]
#[expect(clippy::cast_possible_truncation, reason = "test dimensions are small")]
mod tests {
    use super::*;

    #[test]
    fn a_uniform_blank_leaves_the_frame_alone() {
        let blank = LinearImage::new(64, 48, vec![0.5f32; 64 * 48 * 3]).expect("well-formed");
        let field = FlatField::from_blank(&blank).expect("a lit blank");
        let frame = LinearImage::new(32, 24, vec![0.2f32; 32 * 24 * 3]).expect("well-formed");
        let out = field.flatten(&frame);
        for value in out.data {
            assert!((value - 0.2).abs() < 1e-4, "got {value}");
        }
    }

    #[test]
    fn a_known_gradient_is_flattened() {
        // Blank twice as bright on the right: the gain must halve that side.
        let (width, height) = (128usize, 64usize);
        let mut data = Vec::new();
        for _y in 0..height {
            for x in 0..width {
                let value = if x < width / 2 { 0.4f32 } else { 0.8f32 };
                data.extend_from_slice(&[value, value, value]);
            }
        }
        let blank = LinearImage::new(width as u32, height as u32, data).expect("well-formed");
        let field = FlatField::from_blank(&blank).expect("a lit blank");

        // A frame lit by the same field: twice as bright on the right.
        let mut frame_data = Vec::new();
        for _y in 0..height {
            for x in 0..width {
                let value = if x < width / 2 { 0.2f32 } else { 0.4f32 };
                frame_data.extend_from_slice(&[value, value, value]);
            }
        }
        let flat = LinearImage::new(width as u32, height as u32, frame_data).expect("well-formed");
        let out = field.flatten(&flat);

        // Every corrected sample is near the same level: the field is gone.
        let (pixels, _remainder) = out.data.as_chunks::<3>();
        let left = pixels[20 * width + 10][0];
        let right = pixels[20 * width + 110][0];
        assert!(
            (left - right).abs() / left < 0.05,
            "left {left}, right {right}"
        );
    }

    #[test]
    fn an_unlit_blank_is_refused() {
        let blank = LinearImage::new(16, 16, vec![0.0f32; 16 * 16 * 3]).expect("well-formed");
        assert!(FlatField::from_blank(&blank).is_none());
    }
}
