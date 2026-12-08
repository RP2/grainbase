//! Per-frame bounds and level: the frame's own range placed on the print.
//!
//! A negative exposed a stop hot prints a stop bright, and a frame whose three
//! layers do not carry the same scene range prints warm or cool no matter how
//! neutral the film base is. The film base corrects the *stock*; it cannot
//! correct the *frame*.
//!
//! The bounds are the reference's (`NegPy` docs/PIPELINE.md §2, `_sample_log_bounds`):
//! two percentile passes over a block-median grid, then one shared, luma-derived
//! reach beyond the colour references:
//!
//! - the **luma pass** (0.01%) sets how wide the window is,
//! - the **colour pass** (1%) sets each channel's references,
//! - the luma window reaches past the colour references by one *shared fraction*
//!   of each channel's own span, so a film whose channels differ in range keeps a
//!   gray scale neutral.
//!
//! That shared reach is the part that matters for noise. Mapping each channel by
//! its own percentiles gives each channel a different slope through the print,
//! and a common density fluctuation then renders as a colour fluctuation; a
//! shared reach keeps the slopes equal, so common-mode scan noise stays
//! luminance. Independent per-channel bounds tinted the chart and compressed its
//! blue when the scene's blue range ran past the print's.
//!
//! The **level** is metered on textured cells (activity blocks, Boyack & Juenger
//! US 5,724,456) and pooled per roll, then applied as the reference's partial,
//! bounded pull. A frame with no scene texture gets no level move.

use crate::image::LinearImage;

use super::meter::{self, Block};
use super::{FilmBase, MAX_DENSITY, denoise, mix, percentile};

/// Analysis grid: the block-median prefilter reduces the frame to about this
/// many samples on its long side, which removes isolated extremes (speculars,
/// dust pinholes) and makes the statistics nearly resolution-invariant.
const ANALYSIS_GRID: usize = 1024;

/// Percentile clip of the luma pass: how wide the window is.
const LUMA_CLIP: f32 = 0.01;

/// Percentile clip of the colour pass: the per-channel references.
const COLOR_CLIP: f32 = 1.0;

/// A cell is textured when its internal variation exceeds this many times the
/// frame's measured per-pixel noise.
pub const TEXTURE_SIGMAS: f32 = 2.0;

/// Share of the gap between the roll's level and a frame's level that the
/// anchor closes.
pub const ANCHOR_PULL: f32 = 0.2;

/// Largest density shift the anchor may apply to the *frame's* density axis,
/// in log10 units. `NegPy` documents `0.12`.
pub const MAX_ANCHOR_SHIFT: f32 = 0.12;

/// Densest the analysis will read, in log10 units.
///
/// The film's printable window is about three decades (the reference's
/// `TRANSFER_DENSITY_RANGE`). Beyond it there is no detail, only black, and a
/// structural dark region reaching the safety clamp would otherwise set the
/// window's dense end and compress everything else.
const PRINTABLE_DENSITY: f32 = 3.0;

/// Smallest density span the stretch will divide by.
const MIN_SPAN: f32 = 1e-3;

/// What one frame's content says about its range and level, in corrected
/// density (positive, base-relative; the print curve's input space).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Measurement {
    /// The dense end of each channel's window: maps to the print's black.
    pub dense: [f32; 3],
    /// The thin end of each channel's window: maps to the print's white.
    pub thin: [f32; 3],
    /// The level metered on the frame's textured cells, when it has enough of
    /// them. `None` is a frame with no scene texture to read a level from.
    pub midpoint: Option<[f32; 3]>,
}

/// The grade applied to one frame: its own window, its level, and the roll's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Grade {
    /// The frame's dense end per channel.
    pub dense: [f32; 3],
    /// The frame's thin end per channel.
    pub thin: [f32; 3],
    /// The level metered on the frame's own textured cells.
    pub level: Option<[f32; 3]>,
    /// The roll's pooled level, the anchor's reference: a one-frame roll, or a
    /// frame that could not be measured, is its own reference and does not move.
    pub reference: Option<[f32; 3]>,
}

impl Grade {
    /// Builds a frame's grade from its own measurement and the roll's level.
    #[must_use]
    pub fn new(measurement: &Measurement, pooled_midpoint: Option<[f32; 3]>) -> Self {
        Self {
            dense: measurement.dense,
            thin: measurement.thin,
            level: measurement.midpoint,
            reference: pooled_midpoint.or(measurement.midpoint),
        }
    }

    /// The density shift the anchor applies to one channel, on the frame's own
    /// density axis.
    ///
    /// Positive moves the print darker. The pull is partial and bounded: a grade
    /// places the frame, it does not rescue an exposure that was never made.
    #[must_use]
    pub fn anchor(&self, channel: usize) -> f32 {
        match (self.level, self.reference) {
            (Some(level), Some(reference)) => ((level[channel] - reference[channel]) * ANCHOR_PULL)
                .clamp(-MAX_ANCHOR_SHIFT, MAX_ANCHOR_SHIFT),
            _ => 0.0,
        }
    }

    /// How many print-input density units one frame density unit becomes:
    /// the factor the anchor's raw-density shift must be scaled by.
    #[must_use]
    pub fn scale(&self, channel: usize, target: [f32; 2]) -> f32 {
        let span = self.dense[channel] - self.thin[channel];
        if span.abs() < MIN_SPAN {
            1.0
        } else {
            (target[1] - target[0]) / span
        }
    }

    /// The frame's normalized position for one channel: 0 at the window's
    /// thin end (print white), 1 at its dense end (print black).
    #[must_use]
    pub fn normalized_position(&self, channel: usize, density: f32) -> f32 {
        let span = self.dense[channel] - self.thin[channel];
        if span.abs() < MIN_SPAN {
            0.5
        } else {
            (density - self.thin[channel]) / span
        }
    }

    /// The anchor's shift in normalized print units.
    #[must_use]
    pub fn normalized_anchor(&self, channel: usize) -> f32 {
        let span = (self.dense[channel] - self.thin[channel])
            .abs()
            .max(MIN_SPAN);
        self.anchor(channel) / span
    }

    /// Maps one channel's density onto `target`, the print's own density span,
    /// then applies the anchor (already in print-input units).
    ///
    /// Out-of-window content maps outside `target` and is rolled off by the
    /// print curve's toe and shoulder.
    #[must_use]
    pub fn apply(&self, channel: usize, density: f32, target: [f32; 2], anchor: f32) -> f32 {
        let span = self.dense[channel] - self.thin[channel];
        if span.abs() < MIN_SPAN {
            return density - anchor;
        }
        target[0] + (density - self.thin[channel]) / span * (target[1] - target[0]) - anchor
    }
}

/// Measures one frame's window and textured-cell level.
///
/// `rect` is `[x0, y0, x1, y1]` in fractions of the image, the same analysis
/// region the meter takes. `crosstalk` is applied to every density (the window
/// is measured on the corrected planes the print will read); `floor` is the
/// density shift already applied to the frame. Returns `None` when the frame is
/// too flat to place.
#[must_use]
pub fn measure(
    image: &LinearImage,
    base: &FilmBase,
    rect: [f32; 4],
    crosstalk: [[f32; 3]; 3],
    floor: [f32; 3],
) -> Option<Measurement> {
    let range = window(image, base, rect, crosstalk, floor)?;
    let midpoint = textured_midpoint(image, base, rect, crosstalk, floor);
    Some(Measurement { midpoint, ..range })
}

/// The luma-tied per-channel window, in corrected density.
///
/// The reference's two passes and shared reach, ported from `NegPy`
/// `analyze_log_exposure_bounds_from_log`: per-channel percentiles at the luma
/// clip give the overall window, per-channel percentiles at the colour clip give
/// the references, and the window reaches past the references by one shared
/// fraction of each channel's span. The same-pixel chroma-gated floor refs of the
/// reference are replaced by its documented fallback (the percentile pass): they
/// matter for coloured highlights, and this renderer's input is a neutral ramp
/// with scene content around it.
fn window(
    image: &LinearImage,
    base: &FilmBase,
    rect: [f32; 4],
    crosstalk: [[f32; 3]; 3],
    floor: [f32; 3],
) -> Option<Measurement> {
    let mut samples = block_median_grid(image, base, rect, crosstalk, floor)?;
    if samples[0].is_empty() {
        return None;
    }

    // NegPy works in log transmittance; ours is positive density. `t = -d`.
    let mut bounds = |clip: f32| -> Option<([f32; 3], [f32; 3])> {
        let mut floors = [0.0f32; 3];
        let mut ceils = [0.0f32; 3];
        for channel in 0..3 {
            let values = &mut samples[channel];
            let low = percentile::value_at(values, clip)?;
            let high = percentile::value_at(values, 100.0 - clip)?;
            floors[channel] = -low.max(high);
            ceils[channel] = -low.min(high);
        }
        Some((floors, ceils))
    };
    let (luma_floors, luma_ceils) = bounds(LUMA_CLIP)?;
    let (mut colour_floors, colour_ceils) = bounds(COLOR_CLIP)?;
    // The dense reference is the low-chroma part of the luma-extreme band, not a
    // per-channel percentile: a chromatic shadow must not set the print's white.
    match dense_refs(&samples, luma_floors, luma_ceils, colour_ceils, COLOR_CLIP) {
        Some(refs) => {
            if std::env::var_os("GRAINBASE_TRACE").is_some() {
                eprintln!("trace: chroma-gated dense refs {refs:?} (percentile {colour_floors:?})");
            }
            colour_floors = refs;
        }
        None => {
            if std::env::var_os("GRAINBASE_TRACE").is_some() {
                eprintln!("trace: chroma-gated dense refs refused; percentile {colour_floors:?}");
            }
        }
    }

    let spans: [f32; 3] =
        std::array::from_fn(|channel| colour_floors[channel] - colour_ceils[channel]);
    let total: f32 = spans.iter().sum();
    let (floors, ceils) = if spans.iter().all(|span| span * total > 0.0) {
        let reach_f = (0..3)
            .map(|channel| luma_floors[channel] - colour_floors[channel])
            .sum::<f32>()
            / total;
        let reach_c = (0..3)
            .map(|channel| luma_ceils[channel] - colour_ceils[channel])
            .sum::<f32>()
            / total;
        let mut sorted = colour_ceils;
        sorted.sort_by(f32::total_cmp);
        let shift = (colour_ceils.iter().sum::<f32>() - 3.0 * sorted[1]) / total;
        (
            std::array::from_fn::<f32, 3, _>(|channel| {
                colour_floors[channel] + (reach_f + shift) * spans[channel]
            }),
            std::array::from_fn::<f32, 3, _>(|channel| {
                colour_ceils[channel] + (reach_c + shift) * spans[channel]
            }),
        )
    } else {
        let mut sorted_floors = colour_floors;
        let mut sorted_ceils = colour_ceils;
        sorted_floors.sort_by(f32::total_cmp);
        sorted_ceils.sort_by(f32::total_cmp);
        let (mean_floor, mean_ceil) = (
            luma_floors.iter().sum::<f32>() / 3.0,
            luma_ceils.iter().sum::<f32>() / 3.0,
        );
        (
            std::array::from_fn(|channel| mean_floor + (colour_floors[channel] - sorted_floors[1])),
            std::array::from_fn(|channel| mean_ceil + (colour_ceils[channel] - sorted_ceils[1])),
        )
    };

    let dense: [f32; 3] = std::array::from_fn(|channel| -floors[channel]);
    let thin: [f32; 3] = std::array::from_fn(|channel| -ceils[channel]);
    if (0..3).any(|channel| (dense[channel] - thin[channel]).abs() < MIN_SPAN) {
        return None;
    }
    Some(Measurement {
        dense,
        thin,
        midpoint: None,
    })
}

/// Per-channel block medians of the corrected density, in the analysis region.
///
/// The reference's prefilter: one median per `b × b` block, with `b` chosen so
/// the frame is reduced to about [`ANALYSIS_GRID`] samples on its long side.
fn block_median_grid(
    image: &LinearImage,
    base: &FilmBase,
    rect: [f32; 4],
    crosstalk: [[f32; 3]; 3],
    floor: [f32; 3],
) -> Option<[Vec<f32>; 3]> {
    let (x0, y0, x1, y1) = meter::pixel_rect(image, rect)?;
    let width = image.width as usize;
    let (pixels, _remainder) = image.data.as_chunks::<3>();
    let long = (x1 - x0).max(y1 - y0);
    let block = long.div_ceil(ANALYSIS_GRID).max(1);
    let columns = (x1 - x0) / block;
    let rows = (y1 - y0) / block;
    if columns == 0 || rows == 0 {
        return None;
    }

    let mut grid = [
        Vec::with_capacity(columns * rows),
        Vec::with_capacity(columns * rows),
        Vec::with_capacity(columns * rows),
    ];
    let mut block_values = [
        Vec::with_capacity(block * block),
        Vec::with_capacity(block * block),
        Vec::with_capacity(block * block),
    ];
    for row in 0..rows {
        for column in 0..columns {
            for values in &mut block_values {
                values.clear();
            }
            for y in y0 + row * block..y0 + (row + 1) * block {
                for x in x0 + column * block..x0 + (column + 1) * block {
                    let pixel = pixels[y * width + x];
                    let density = [
                        density_of(pixel[0], base.transmittance[0]).min(PRINTABLE_DENSITY),
                        density_of(pixel[1], base.transmittance[1]).min(PRINTABLE_DENSITY),
                        density_of(pixel[2], base.transmittance[2]).min(PRINTABLE_DENSITY),
                    ];
                    let corrected = mix(crosstalk, density);
                    for (channel, (values, &value)) in
                        block_values.iter_mut().zip(&corrected).enumerate()
                    {
                        values.push(value - floor[channel]);
                    }
                }
            }
            for (values, out) in block_values.iter_mut().zip(&mut grid) {
                out.push(median(values));
            }
        }
    }
    Some(grid)
}

/// The middle of `values`, reordering it in place.
fn median(values: &mut [f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_unstable_by(f32::total_cmp);
    let middle = values.len() / 2;
    if values.len().is_multiple_of(2) {
        f32::midpoint(values[middle - 1], values[middle])
    } else {
        values[middle]
    }
}

/// The level of the frame's textured cells: the midpoint of their window.
fn textured_midpoint(
    image: &LinearImage,
    base: &FilmBase,
    rect: [f32; 4],
    crosstalk: [[f32; 3]; 3],
    floor: [f32; 3],
) -> Option<[f32; 3]> {
    let textured_floor = luma_noise(image) * TEXTURE_SIGMAS;
    let cells: Vec<Block> = meter::blocks(image, base, rect)
        .into_iter()
        .filter(|cell| cell.activity > textured_floor)
        .collect();
    if cells.len() < meter::MIN_BLOCKS {
        return None;
    }

    let mut midpoint = [0.0f32; 3];
    for channel in 0..3 {
        let mut values: Vec<f32> = cells
            .iter()
            .map(|cell| mix(crosstalk, cell.density)[channel] - floor[channel])
            .collect();
        let low = percentile::value_at(&mut values, COLOR_CLIP)?;
        let high = percentile::value_at(&mut values, 100.0 - COLOR_CLIP)?;
        midpoint[channel] = f32::midpoint(low.min(high), low.max(high));
    }
    Some(midpoint)
}

/// Optical density of one sample relative to the film base.
fn density_of(value: f32, base: f32) -> f32 {
    let base = base.max(f32::MIN_POSITIVE);
    let transmittance = (value / base).clamp(0.0, 1.0);
    (-transmittance.log10()).min(MAX_DENSITY)
}

/// The frame's per-pixel luma noise, from the median adjacent-sample difference.
#[expect(
    clippy::integer_division_remainder_used,
    reason = "the sampled grid is a whole-number fraction of the image"
)]
fn luma_noise(image: &LinearImage) -> f32 {
    const STEP: usize = 2;
    let width = image.width as usize;
    let height = image.height as usize;
    let sampled_width = width / STEP;
    let sampled_height = height / STEP;
    if sampled_width < 2 || sampled_height < 2 {
        return 0.0;
    }
    let (pixels, _remainder) = image.data.as_chunks::<3>();
    let mut luma = Vec::with_capacity(sampled_width * sampled_height);
    for y in (0..sampled_height * STEP).step_by(STEP) {
        for x in (0..sampled_width * STEP).step_by(STEP) {
            let pixel = pixels[y * width + x];
            luma.push((pixel[0] + pixel[1] + pixel[2]) / 3.0);
        }
    }
    denoise::estimate_sigma(&luma, sampled_width)
}

// The dense-end reference, ported behaviorally from the reference
// implementation (NegPy `negpy_core::bounds::same_pixel_color_floor_refs`;
// math and behavior only, own code).
//
// Why it exists: a per-channel percentile at the dense end cannot tell a
// neutral shadow from a blue-absorbing one. On a frame with both a chart and
// scene foliage, the scene's blue shadows set blue's dense reference, and the
// print then maps the chart's blue white to mid-grey. The reference takes the
// dense reference from the lowest-chroma subset of the luma-extreme band, where
// "chroma" is each channel's offset from the thin reference over its own span,
// refined once from the selected band's median offsets.

/// Width of the luma band at the dense end, in percentiles of the luma window.
const DENSE_BAND_WIDTH: f32 = 4.0;

/// Fraction of the band kept as lowest-chroma, first and second pass.
const DENSE_CHROMA_QUANTILE: f32 = 0.30;

/// Largest median chroma the first pass may have (loose: the second pass
/// self-normalizes a homogeneous colored cluster to zero).
const DENSE_FIRST_CAP: f32 = 0.55;

/// Largest median chroma the second pass may have.
const DENSE_CHROMA_CAP: f32 = 0.29;

/// Fewest band samples for the refs to be a measurement.
const DENSE_MIN_PIXELS: usize = 64;

/// Rec. 709 luma weights.
const LUMA_WEIGHTS: [f32; 3] = [0.2126, 0.7152, 0.0722];

/// Root-mean-square chroma of one offset triplet.
fn rms_chroma([red, green, blue]: [f32; 3]) -> f32 {
    (((red - green) * (red - green)
        + (green - blue) * (green - blue)
        + (red - blue) * (red - blue))
        / 3.0)
        .sqrt()
}

/// Dense-end references in log-transmittance space, from the same-pixel low-chroma set.
///
/// `samples` holds the analysis grid's per-channel densities; `luma_floors` and
/// `luma_ceils` are the luma pass's bounds in log transmittance; `base` is the
/// colour pass's thin end. Returns `None` when the band has too few samples or
/// is too chromatic, and the caller then keeps its percentile reference.
#[must_use]
fn dense_refs(
    samples: &[Vec<f32>; 3],
    luma_floors: [f32; 3],
    luma_ceils: [f32; 3],
    base: [f32; 3],
    color_clip: f32,
) -> Option<[f32; 3]> {
    let count = samples[0].len();
    if count < DENSE_MIN_PIXELS {
        return None;
    }
    let denom: [f32; 3] = std::array::from_fn(|channel| {
        let span = luma_ceils[channel] - luma_floors[channel];
        if span.abs() < f32::MIN_POSITIVE {
            if span >= 0.0 { 1e-6 } else { -1e-6 }
        } else {
            span
        }
    });

    // Luma in the luma window's own coordinates: 0 at the dense end.
    let mut luma = Vec::with_capacity(count);
    for ((&red, &green), &blue) in samples[0].iter().zip(&samples[1]).zip(&samples[2]) {
        let position =
            |value: f32, channel: usize| (-value - luma_floors[channel]) / denom[channel];
        luma.push(
            LUMA_WEIGHTS[0] * position(red, 0)
                + LUMA_WEIGHTS[1] * position(green, 1)
                + LUMA_WEIGHTS[2] * position(blue, 2),
        );
    }

    let clip = 1e-5f32.max((50.0 - DENSE_BAND_WIDTH).min(color_clip));
    let mut sorted = luma.clone();
    let low = percentile::value_at(&mut sorted, clip)?;
    let high = percentile::value_at(&mut sorted, clip + DENSE_BAND_WIDTH)?;
    let band: Vec<usize> = (0..count)
        .filter(|&index| luma[index] >= low && luma[index] <= high)
        .collect();
    if band.len() < DENSE_MIN_PIXELS {
        return None;
    }

    // Offsets from the thin reference, in log transmittance.
    let offset = |index: usize| -> [f32; 3] {
        std::array::from_fn(|channel| -samples[channel][index] - base[channel])
    };
    let select = |gamma: [f32; 3]| -> Option<(Vec<usize>, f32)> {
        let gamma = gamma.map(|value| {
            if value.abs() < f32::MIN_POSITIVE {
                1e-6
            } else {
                value
            }
        });
        let chroma: Vec<f32> = band
            .iter()
            .map(|&index| {
                rms_chroma(std::array::from_fn(|channel| {
                    offset(index)[channel] / gamma[channel]
                }))
            })
            .collect();
        let mut sorted = chroma.clone();
        let threshold = percentile::value_at(&mut sorted, DENSE_CHROMA_QUANTILE * 100.0)?;
        let mut selected = Vec::new();
        let mut picked = Vec::new();
        for (slot, &index) in band.iter().enumerate() {
            if chroma[slot] <= threshold {
                selected.push(index);
                picked.push(chroma[slot]);
            }
        }
        if selected.len() < DENSE_MIN_PIXELS {
            return None;
        }
        Some((selected, median(&mut picked)))
    };
    let columns = |rows: &[usize]| -> [f32; 3] {
        std::array::from_fn(|channel| {
            let mut values: Vec<f32> = rows.iter().map(|&index| offset(index)[channel]).collect();
            median(&mut values)
        })
    };

    let spans: [f32; 3] = std::array::from_fn(|channel| luma_floors[channel] - base[channel]);
    let (first, first_chroma) = select(spans)?;
    if first_chroma > DENSE_FIRST_CAP {
        return None;
    }
    let provisional = columns(&first);
    if provisional
        .iter()
        .any(|value| value.abs() < f32::MIN_POSITIVE)
    {
        return None;
    }
    let (second, second_chroma) = select(provisional)?;
    if second_chroma > DENSE_CHROMA_CAP {
        return None;
    }
    let offsets = columns(&second);
    Some(std::array::from_fn(|channel| {
        base[channel] + offsets[channel]
    }))
}

#[cfg(test)]
#[expect(
    clippy::cast_precision_loss,
    reason = "test frame coordinates are small and fit f32 exactly"
)]
mod tests {
    use super::*;

    const CELL: usize = 16;
    const GRID: usize = 5;

    fn finished_base() -> FilmBase {
        FilmBase {
            transmittance: [1.0, 1.0, 1.0],
        }
    }

    /// A `GRID × GRID` cell frame. Each cell carries the given density and is
    /// split into two flat halves 0.1 logD apart — a real edge inside the block
    /// — except cells at or past `flat_from`, which are uniform.
    fn cell_frame_with_flat(densities: &[[f32; 3]], flat_from: usize) -> LinearImage {
        let side = u32::try_from(GRID * CELL).expect("test frame fits u32");
        let mut data = Vec::with_capacity(side as usize * side as usize * 3);
        for y in 0..GRID * CELL {
            for x in 0..GRID * CELL {
                let cell = (y / CELL) * GRID + x / CELL;
                let half = if cell >= flat_from {
                    0.0
                } else if x % CELL < CELL / 2 {
                    0.1
                } else {
                    -0.1
                };
                data.extend(
                    densities[cell]
                        .iter()
                        .map(|density| 10f32.powf(-(density + half)).clamp(0.0, 1.0)),
                );
            }
        }
        LinearImage::new(side, side, data).expect("well-formed")
    }

    fn gradient_frame() -> LinearImage {
        let (width, height) = (200usize, 64usize);
        let mut data = Vec::with_capacity(width * height * 3);
        for _ in 0..height {
            for x in 0..width {
                data.extend([10f32.powf(-(x as f32 / (width - 1) as f32)); 3]);
            }
        }
        LinearImage::new(
            u32::try_from(width).expect("fits"),
            u32::try_from(height).expect("fits"),
            data,
        )
        .expect("well-formed")
    }

    fn split_frame() -> LinearImage {
        let (width, height) = (200usize, 64usize);
        let mut data = Vec::with_capacity(width * height * 3);
        for _ in 0..height {
            for x in 0..width {
                let density = if x < width / 2 { 0.1 } else { 0.9 };
                data.extend([10f32.powf(-density); 3]);
            }
        }
        LinearImage::new(
            u32::try_from(width).expect("fits"),
            u32::try_from(height).expect("fits"),
            data,
        )
        .expect("well-formed")
    }

    fn flat_frame(density: f32) -> LinearImage {
        let side = u32::try_from(GRID * CELL).expect("test frame fits u32");
        LinearImage::new(
            side,
            side,
            vec![10f32.powf(-density); side as usize * side as usize * 3],
        )
        .expect("well-formed")
    }

    fn measure_plain(image: &LinearImage) -> Option<Measurement> {
        measure(
            image,
            &finished_base(),
            [0.0, 0.0, 1.0, 1.0],
            crate::pipeline::IDENTITY,
            [0.0; 3],
        )
    }

    #[test]
    fn the_window_recovers_a_known_range() {
        let measured = measure_plain(&gradient_frame()).expect("a frame with range");
        for channel in 0..3 {
            assert!(
                measured.thin[channel] < 0.05,
                "channel {channel} thin: {:?}",
                measured.thin
            );
            assert!(
                measured.dense[channel] > 0.95,
                "channel {channel} dense: {:?}",
                measured.dense
            );
        }
    }

    #[test]
    fn a_frame_without_range_is_not_measured() {
        assert_eq!(measure_plain(&flat_frame(0.4)), None);
    }

    #[test]
    fn the_level_ignores_flat_cells() {
        // Nine flat cells sit at 3.0 logD, far past the textured range; they are
        // base and blank, not scene, and must not set the level.
        let mut densities: Vec<[f32; 3]> = (0..GRID * GRID)
            .map(|index| [0.1 + 0.08 * index as f32; 3])
            .collect();
        for cell in densities.iter_mut().skip(16) {
            *cell = [3.0; 3];
        }
        let measured =
            measure_plain(&cell_frame_with_flat(&densities, 16)).expect("a frame with range");
        let midpoint = measured.midpoint.expect("sixteen textured cells remain");
        for channel in 0..3 {
            assert!(
                midpoint[channel] < 1.0,
                "a flat cell set the level: {midpoint:?}"
            );
        }
    }

    #[test]
    fn a_frame_without_texture_keeps_a_zero_anchor() {
        let measured = measure_plain(&split_frame()).expect("a frame with range");
        assert_eq!(measured.midpoint, None);
        let grade = Grade::new(&measured, None);
        for channel in 0..3 {
            assert_eq!(grade.anchor(channel), 0.0);
        }
    }

    #[test]
    fn the_window_maps_onto_the_span() {
        let grade = Grade {
            dense: [0.9; 3],
            thin: [0.1; 3],
            level: None,
            reference: None,
        };
        let target = [0.0, 2.0];
        assert!((grade.apply(0, 0.1, target, 0.0) - 0.0).abs() < 1e-6);
        assert!((grade.apply(0, 0.5, target, 0.0) - 1.0).abs() < 1e-6);
        assert!((grade.apply(0, 0.9, target, 0.0) - 2.0).abs() < 1e-6);
        assert!((grade.scale(0, target) - 2.5).abs() < 1e-6);
    }

    #[test]
    fn the_anchor_is_partial_and_clamped() {
        let near = Grade {
            dense: [0.9; 3],
            thin: [0.1; 3],
            level: Some([0.6; 3]),
            reference: Some([0.5; 3]),
        };
        assert!((near.anchor(0) - 0.02).abs() < 1e-6);
        let far = Grade {
            dense: [0.9; 3],
            thin: [0.1; 3],
            level: Some([3.0; 3]),
            reference: Some([0.5; 3]),
        };
        assert!((far.anchor(0) - MAX_ANCHOR_SHIFT).abs() < 1e-6);
        let below = Grade {
            dense: [0.9; 3],
            thin: [0.1; 3],
            level: Some([0.0; 3]),
            reference: Some([3.0; 3]),
        };
        assert!((below.anchor(0) + MAX_ANCHOR_SHIFT).abs() < 1e-6);
    }

    #[test]
    fn a_cast_renders_neutral_once_graded() {
        use crate::pipeline::{self, FilmMode, Settings, tone};

        let span = [0.6f32; 3];
        let cast = [0.10f32, 0.20, 0.30];
        let positions = [0.0f32, 0.25, 0.5, 0.75, 1.0];
        let pixels: Vec<[f32; 3]> = positions
            .iter()
            .map(|position| {
                std::array::from_fn(|channel| {
                    10f32.powf(-(cast[channel] + position * span[channel]))
                })
            })
            .collect();
        let data = pixels.iter().flatten().copied().collect();
        let image = LinearImage::new(u32::try_from(positions.len()).unwrap(), 1, data)
            .expect("well-formed");

        // A normalized print: knots are positions, values the shared tones.
        let curve = tone::ToneCurve::new(
            [[0.0, 0.2, 0.4, 0.6, 0.8, 1.0]; 3],
            [0.05, 0.2, 0.4, 0.6, 0.85, 0.95],
        )
        .expect("valid curve");
        let grade = Grade {
            dense: cast.map(|value| value + span[0]),
            thin: cast,
            level: Some(cast.map(|value| value + 0.5)),
            reference: Some(cast.map(|value| value + 0.5)),
        };
        let settings = Settings {
            tone_curve: Some(curve),
            grade: Some(grade),
            density_denoise: 0.0,
            ..Settings::default()
        };

        let result = pipeline::convert(
            &image,
            Some(&finished_base()),
            &settings,
            FilmMode::ColorNegative,
            false,
        );
        let (out, _remainder) = result.data.as_chunks::<3>();
        for (index, pixel) in out.iter().enumerate() {
            assert!(
                (pixel[0] - pixel[1]).abs() < 1e-3 && (pixel[1] - pixel[2]).abs() < 1e-3,
                "position {index} is still cast: {pixel:?}"
            );
        }
        // And the middle position really is the print's middle, not a clamped
        // black: the curve is normalized as the render expects.
        let middle = out[2][0];
        assert!(
            (middle - 0.5).abs() < 0.05,
            "middle position rendered {middle}, not the print's middle"
        );
    }
}
