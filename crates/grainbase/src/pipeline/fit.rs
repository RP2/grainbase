//! Fitting a calibration profile from a color-target capture.
//!
//! The capture protocol (maintainer's docs, sibling repo) defines the input:
//! one scanned frame of a ColorChecker-class panel, where a neutral dark and
//! a neutral light patch anchor the per-channel density range and the color
//! patches identify the dye crosstalk. Everything here is pure: patches in,
//! [`Settings`] out, and both stages are closed-form solves — there is no
//! optimizer to tune, so results are deterministic by construction.
//!
//! The fitter is generic. It knows nothing about any stock's numbers, and no
//! collected measurement lives here: the measurement corpus is data owned
//! outside this tree; a fitted profile file is only its visible artifact.
//!
//! Model under fit:
//!
//! ```text
//! corrected    = crosstalk * density          // per pixel
//! positive     = (corrected - floor) / (ceiling - floor)
//! ```
//!
//! `floor`/`ceiling` solve per channel from the two neutrals' measured
//! densities and intended print tones; `crosstalk` solves per row with the
//! diagonal held at `1.0` once the anchors are fixed.

use super::{
    IDENTITY, Settings, mix,
    tone::{KNOTS, ToneCurve, ToneCurveError},
};

/// The intended print value of the dark neutral patch.
///
/// Prints do not put true black at their darkest reachable sample: the
/// standard observation is that the darkest chart neutral sits just above
/// the paper's own floor, which leaves it a tenth of the way up the display
/// range.
pub const DARK_PRINT_TONE: f32 = 0.1;

/// The intended print value of the light neutral patch.
///
/// Symmetric to [`DARK_PRINT_TONE`]: the lightest chart neutral sits just
/// under the paper's shoulder, never at a clipped white.
pub const LIGHT_PRINT_TONE: f32 = 0.9;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FitError {
    /// The neutral densities are degenerate or not strictly increasing, or the
    /// intended tones coincide: no placement range or curve exists to fit.
    DegenerateAnchors,
    /// Clamped neutral densities or shared tones are not strictly increasing.
    NeutralRampCollapsed {
        /// Channel with collapsed densities, or `None` for shared tone failure.
        channel: Option<usize>,
    },
    /// The color patches do not span the mixing plane: not enough
    /// independent patches identify the crosstalk row.
    UnderdeterminedCrosstalk,
}

impl std::fmt::Display for FitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DegenerateAnchors => {
                write!(
                    f,
                    "the neutral patches do not span strictly increasing density ranges"
                )
            }
            Self::NeutralRampCollapsed {
                channel: Some(channel),
            } => write!(
                f,
                "neutral ramp collapsed in channel {channel}: flare pushed two neutral patches to the film base"
            ),
            Self::NeutralRampCollapsed { channel: None } => {
                write!(
                    f,
                    "the shared neutral print tones are not strictly increasing"
                )
            }
            Self::UnderdeterminedCrosstalk => {
                write!(f, "the color patches do not span both other dye columns")
            }
        }
    }
}

impl std::error::Error for FitError {}

/// One channel's density anchors: the black and white points, as absolute
/// densities above the film base.
///
/// The pair is the crossover correction — a channel's measured densities get
/// their own black and white points here, which absorbs the dye layer's
/// log-response difference directly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Anchors {
    pub floor: f32,
    pub ceiling: f32,
}

/// Fits one channel's anchors.
///
/// `dark`/`light` are the channel's measured densities for the chart's dark
/// and light neutral patches; `dark_tone`/`light_tone` are the print tones
/// they should occupy, between 0 and 1.
///
/// # Errors
///
/// [`FitError::DegenerateAnchors`] when the neutrals measure equal densities
/// or the intended tones coincide.
pub fn fit_anchor(
    dark: f32,
    light: f32,
    dark_tone: f32,
    light_tone: f32,
) -> Result<Anchors, FitError> {
    let tone_span = light_tone - dark_tone;
    let density_span = light - dark;
    if tone_span.abs() < f32::EPSILON || density_span.abs() < f32::EPSILON {
        return Err(FitError::DegenerateAnchors);
    }

    // positive = (x - floor)/range with the two neutrals pinned:
    //   light - dark = (light_tone - dark_tone) * range
    //   floor = dark - dark_tone * range
    let range = density_span / tone_span;
    let floor = dark - dark_tone * range;
    Ok(Anchors {
        floor,
        ceiling: floor + range,
    })
}

/// Fits all three channels' ceilings from the light neutral's density vector.
///
/// # Errors
///
/// [`FitError::DegenerateAnchors`] when any channel's tone is degenerate.
///
/// Fits one crosstalk row's two off-diagonals by least squares.
///
/// For an output channel, the other two dye lines mix toward the target:
/// each patch gives one linear equation `x*a + y*b = r`, with `r` the
/// residual after the diagonal's own contribution. `x`/`y` are the normal
/// equations of the two-variable least squares, closed form; returns `None`
/// when the patch densities collapse rank (no spanning patch set).
fn fit_row(one: &[(f32, f32, f32)]) -> Option<(f32, f32)> {
    let (mut saa, mut sab, mut sbb) = (0.0f32, 0.0f32, 0.0f32);
    let (mut sar, mut sbr) = (0.0f32, 0.0f32);
    for &(a, b, r) in one {
        saa += a * a;
        sab += a * b;
        sbb += b * b;
        sar += a * r;
        sbr += b * r;
    }

    let det = saa * sbb - sab * sab;
    if det.abs() <= f32::EPSILON * (saa.abs() + sbb.abs()) {
        return None;
    }
    Some(((sbb * sar - sab * sbr) / det, (saa * sbr - sab * sar) / det))
}

/// Fits the crosstalk matrix given fixed anchors plus the color patches.
///
/// `patch` pairs a patch's measured density with its intended print tones
/// (per channel, from the checker's known reflectance targets). Each matrix
/// row solves independently with the diagonal held at 1.0; the target is
/// brought to the mixing space the same way the render maps out of it.
///
/// # Errors
///
/// [`FitError::UnderdeterminedCrosstalk`] when any row is rank-deficient,
/// which happens whenever the patch set is empty or does not span both other
/// dye columns.
///
/// # Panics
///
/// Panics if `anchors` is not exactly three channels or a patch's density is
/// not three samples: a type error in the caller, not bad data.
pub fn fit_crosstalk(
    anchors: &[Anchors; 3],
    patch: &[([f32; 3], [f32; 3])],
) -> Result<[[f32; 3]; 3], FitError> {
    assert!(anchors.len() == 3, "three channels under fit");
    assert!(
        !patch.iter().any(|(density, _)| density.len() < 3),
        "patches carry three densities"
    );
    if patch.is_empty() {
        return Err(FitError::UnderdeterminedCrosstalk);
    }

    let mut matrix = IDENTITY;
    for output in 0..3 {
        // Excluding the output dye's own density, the other two mix toward
        // the residual after holding the diagonal.
        let mut equations: Vec<(f32, f32, f32)> = Vec::with_capacity(patch.len());
        for (density, print) in patch {
            // (x) pairs with the first other-daughter dye column in ascending
            // order, (y) with the second.
            // The two other-dye densities, in ascending column order.
            let mut columns = (0..3).filter(|col| *col != output);
            let (a, b) = (
                density[columns.next().unwrap()],
                density[columns.next().unwrap()],
            );
            let anchor = anchors[output];
            let target = print[output] * (anchor.ceiling - anchor.floor) + anchor.floor;
            equations.push((a, b, target - density[output]));
        }
        let (x, y) = fit_row(&equations).ok_or(FitError::UnderdeterminedCrosstalk)?;

        // Writing the row back: the same two columns the equations read.
        let mut columns = (0..3).filter(|col| *col != output);
        matrix[output][columns.next().unwrap()] = x;
        matrix[output][columns.next().unwrap()] = y;
    }
    Ok(matrix)
}

/// Composes both stages into the settings a fitted profile carries.
///
/// The print's black is the film base: density is measured relative to the
/// base, so nothing on the film can be thinner than it and the floor is zero
/// by definition. Only the white anchor is fitted: the ceiling is where the
/// light neutral's unmixed density must land to print at `light_tone`. A
/// floor fitted from the chart's dark patch went below the base whenever
/// scanning flare lifted the patch above it, and every shadow in the frame
/// then printed at the floor's offset — the lifted, foggy blacks.
///
/// # Errors
///
/// Both stages' errors propagate.
pub fn fit_profile(
    light: [f32; 3],
    light_tone: [f32; 3],
    patch: &[([f32; 3], [f32; 3])],
) -> Result<Settings, FitError> {
    // The pipeline applies the crosstalk unmix before it places densities, so
    // the anchor must hold in unmixed density. The light neutral pins the
    // ceiling to the matrix: its unmixed density must land on its own print
    // tone. Substituting that pin into the chromatic residuals makes every
    // residual linear in a row's two off-diagonal unknowns, so the joint
    // system has a closed-form one-pass solve.
    let crosstalk = fit_crosstalk_anchored(light, light_tone, patch)?;
    let anchors = fit_anchors(mix(crosstalk, light), light_tone)?;

    Ok(Settings {
        density_max: Some(anchors.map(|anchor| anchor.ceiling)),
        density_floor: Some([0.0; 3]),
        gamma: None,
        pivot_density: None,
        crosstalk,
        ..Settings::default()
    })
}

/// Fits the three channels' ceilings from the light neutral.
///
/// `unmixed_light` is the light neutral's density after the crosstalk unmix;
/// the ceiling is where it must land to print at `light_tone`.
///
/// # Errors
///
/// [`FitError::DegenerateAnchors`] when any channel's tone is degenerate.
pub fn fit_anchors(
    unmixed_light: [f32; 3],
    light_tone: [f32; 3],
) -> Result<[Anchors; 3], FitError> {
    Ok([
        fit_ceilings(unmixed_light[0], light_tone[0])?,
        fit_ceilings(unmixed_light[1], light_tone[1])?,
        fit_ceilings(unmixed_light[2], light_tone[2])?,
    ])
}

/// The anchor pair with the floor at the film base and the ceiling from the
/// light neutral.
fn fit_ceilings(unmixed_light: f32, light_tone: f32) -> Result<Anchors, FitError> {
    if unmixed_light <= 0.0 || light_tone <= f32::EPSILON {
        return Err(FitError::DegenerateAnchors);
    }
    Ok(Anchors {
        floor: 0.0,
        ceiling: unmixed_light / light_tone,
    })
}

/// Fits the crosstalk rows with the anchors pinned to the matrix.
///
/// For output channel `o`, the dark and light neutrals' unmixed densities must
/// land on `DARK_PRINT_TONE` and `LIGHT_PRINT_TONE`. That pin expresses each
/// anchor as an affine function of the row's two off-diagonal unknowns, and
/// the chromatic residual `corrected - anchor_target` stays linear in them, so
/// each patch contributes one linear equation and the normal equations close
/// in one pass.
/// Fits the crosstalk rows with the ceiling pinned to the light neutral.
///
/// The print model after the pin is `corrected = print * ceiling`, where the
/// ceiling itself is `M * d_light / light_tone` — affine in the row's two
/// off-diagonal unknowns. The chromatic residual
/// `corrected - print * ceiling` therefore stays linear in them, and each
/// patch contributes one linear equation; the normal equations close in one
/// pass. The dark neutral no longer pins anything: the print's black is the
/// film base, which the floor already holds.
fn fit_crosstalk_anchored(
    light: [f32; 3],
    light_tone: [f32; 3],
    patch: &[([f32; 3], [f32; 3])],
) -> Result<[[f32; 3]; 3], FitError> {
    let mut matrix = IDENTITY;
    for output in 0..3 {
        let mut columns = (0..3).filter(|col| *col != output);
        let (a_col, b_col) = (columns.next().unwrap(), columns.next().unwrap());

        let mut equations: Vec<(f32, f32, f32)> = Vec::with_capacity(patch.len());
        for (density, print) in patch {
            let weight = print[output] / light_tone[output];
            let axis = |col: usize| -> f32 { density[col] - weight * light[col] };
            let constant = density[output] - weight * light[output];
            equations.push((axis(a_col), axis(b_col), -constant));
        }

        let (x, y) = fit_row(&equations).ok_or(FitError::UnderdeterminedCrosstalk)?;
        matrix[output][a_col] = x;
        matrix[output][b_col] = y;
    }
    Ok(matrix)
}

/// Maps measured-curve validation to the chart measurement that failed.
fn tone_curve_fit_error(error: ToneCurveError) -> FitError {
    match error {
        ToneCurveError::NonIncreasingDensity { channel, .. } => FitError::NeutralRampCollapsed {
            channel: Some(channel),
        },
        ToneCurveError::NonIncreasingValue { .. } => {
            FitError::NeutralRampCollapsed { channel: None }
        }
        ToneCurveError::NonFiniteDensity { .. }
        | ToneCurveError::NonFiniteValue { .. }
        | ToneCurveError::ValueOutOfRange { .. } => FitError::DegenerateAnchors,
    }
}

/// Builds the measured tone curve produced by one crosstalk matrix.
fn tone_curve_from_crosstalk(
    crosstalk: [[f32; 3]; 3],
    cells: &[[f32; 3]; 24],
    targets: &[[f32; 3]; 24],
) -> Result<ToneCurve, ToneCurveError> {
    let corrected: Vec<[f32; 3]> = cells
        .iter()
        .map(|density| mix(crosstalk, *density))
        .collect();
    // The chart's neutral row runs white to black. Reverse that fixed patch
    // order, never sort a channel: crossed densities are a measurement error.
    let tone_density: [[f32; KNOTS]; 3] = std::array::from_fn(|channel| {
        std::array::from_fn(|knot| corrected[18 + (KNOTS - 1 - knot)][channel].max(0.0))
    });
    let tone_value: [f32; KNOTS] = std::array::from_fn(|knot| {
        let target = targets[18 + (KNOTS - 1 - knot)];
        (target[0] + target[1] + target[2]) / 3.0
    });
    ToneCurve::new(tone_density, tone_value)
}

/// Re-solves the crosstalk rows through the render's measured placement.
fn fit_crosstalk_through_curve(
    cells: &[[f32; 3]; 24],
    targets: &[[f32; 3]; 24],
    curve: &ToneCurve,
) -> Option<[[f32; 3]; 3]> {
    let mut matrix = IDENTITY;
    for output in 0..3 {
        let mut columns = (0..3).filter(|column| *column != output);
        let (a_column, b_column) = (columns.next().unwrap(), columns.next().unwrap());
        let mut equations = Vec::with_capacity(18);
        for (density, target) in cells[..18].iter().zip(&targets[..18]) {
            let desired = curve.inverse(output, target[output]);
            equations.push((
                density[a_column],
                density[b_column],
                desired - density[output],
            ));
        }
        let (x, y) = fit_row(&equations)?;
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        matrix[output][a_column] = x;
        matrix[output][b_column] = y;
    }
    Some(matrix)
}

/// How much of the fitted crosstalk survives the pull toward identity.
///
/// Measured on the maintainer's chart at delivery size (chart chromatic MAE,
/// blue-patch sd(R-G)/sd(B-G) of the placed positive, all in 0..255):
///
/// | pull | chart | sd R-G | sd B-G |
/// |---|---|---|---|
/// | free fit | 14.8 | 40.3 | 31.5 |
/// | 0.50 | 16.7 | 15.5 | 11.5 |
/// | 0.35 | 17.2 | 9.5 | 9.2 |
/// | 0.25 | — | — | — |
/// | 0.20 | 17.6 | 7.5 | 10.5 |
///
/// The free fit spends large off-diagonals on the chart's starved blue patch and
/// pays for it in blue-channel noise (the cyan flecks). 0.35 cleaned the dark
/// blue but the lighter blue still showed cyan to the eye at delivery size, so
/// this sits at 0.25: the chart stays within a few levels of the free fit and the
/// residual chroma noise is close to the lab's. The sweep row for 0.25 is
/// measured with the per-frame bounds change and recorded in the handoff.
const IDENTITY_BLEND: f32 = 0.25;

/// Normalizes every crosstalk row to sum one.
///
/// The scale of a row is absorbed by that channel's placement curve, so it does
/// not change a neutral ramp; it does change noise. A common-mode density
/// fluctuation δ reaches output channel c as `δ · sum(row c)`, so an
/// un-normalized row turns luminance noise into chroma — the fitted blue row
/// sums to 1.41, a third more blue noise than red, which is the cyan speckle —
/// and it shifts a uniform gray. Every row summing to one makes the unmix
/// redistribute only colour differences, and a gray stays gray. This is
/// `NegPy`'s rule (`docs/CROSSTALK.md`: `M / row_sums(M)`).
#[must_use]
fn row_normalized(matrix: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
    matrix.map(|row| {
        let sum = row[0] + row[1] + row[2];
        if sum.is_finite() && sum.abs() > f32::MIN_POSITIVE {
            row.map(|value| value / sum)
        } else {
            row
        }
    })
}

/// Blends the fitted crosstalk toward the identity, then row-normalizes.
///
/// The free fit will use large off-diagonals if they buy chart accuracy: the
/// chart's blue patch is nearly opaque, so the fit is willing to mix 50% of red
/// into blue. That is not physical dye crosstalk, and it multiplies the blue
/// channel's noise (independent noise gain is the row's sum of squares), which
/// is what puts cyan flecks on blue. The reference fit pulls the off-diagonals
/// toward identity for exactly this reason and accepts the colour drift; the
/// strength is a taste dial, not a measurement.
#[must_use]
fn pulled_toward_identity(matrix: [[f32; 3]; 3], strength: f32) -> [[f32; 3]; 3] {
    let strength = strength.clamp(0.0, 1.0);
    row_normalized(std::array::from_fn(|row| {
        std::array::from_fn(|column| {
            let identity = if row == column { 1.0 } else { 0.0 };
            identity * (1.0 - strength) + matrix[row][column] * strength
        })
    }))
}

/// Composes the full fit from all 24 chart cells.
///
/// The chromatic rows fit the crosstalk matrix against their print targets.
/// The print's black stays at the film base, and the ceiling comes from the
/// light neutral. The six neutral cells become measured per-channel tone-curve
/// knots in black-to-white order, with their shared tone taken as the channel
/// mean of each neutral target.
///
/// # Errors
///
/// Both stages' errors propagate.
pub fn fit_profile_with_cells(
    cells: &[[f32; 3]; 24],
    targets: &[[f32; 3]; 24],
    light_tone: [f32; 3],
) -> Result<Settings, FitError> {
    let light = cells[18];
    let chromatic: Vec<([f32; 3], [f32; 3])> = cells[..18]
        .iter()
        .zip(targets[..18].iter())
        .map(|(&density, &target)| (density, target))
        .collect();
    let strength = IDENTITY_BLEND;
    let seed = pulled_toward_identity(
        fit_crosstalk_anchored(light, light_tone, &chromatic)?,
        strength,
    );
    let anchors = fit_anchors(mix(seed, light), light_tone)?;
    let seed_curve =
        tone_curve_from_crosstalk(seed, cells, targets).map_err(tone_curve_fit_error)?;
    let mut crosstalk = seed;
    let mut refined = true;

    // The crosstalk is the inverse of the placement the render actually applies,
    // so it is solved through that placement; four fixed-point rounds suffice
    // because the off-diagonals are small and the curve is smooth.
    for _ in 0..4 {
        let Ok(curve) = tone_curve_from_crosstalk(crosstalk, cells, targets) else {
            refined = false;
            break;
        };
        let Some(next) = fit_crosstalk_through_curve(cells, targets, &curve) else {
            refined = false;
            break;
        };
        crosstalk = pulled_toward_identity(next, strength);
    }

    // A rank-deficient or non-finite refinement is numerical bad luck, not a
    // reason to reject the chart: retain the stable linear seed and its curve.
    let crosstalk = pulled_toward_identity(crosstalk, strength);
    let (crosstalk, tone_curve) = if refined {
        match tone_curve_from_crosstalk(crosstalk, cells, targets) {
            Ok(curve) => (crosstalk, curve),
            Err(_) => (seed, seed_curve),
        }
    } else {
        (seed, seed_curve)
    };
    let floor = [0.0f32; 3];
    let max = anchors.map(|anchor| anchor.ceiling);

    Ok(Settings {
        density_max: Some(max),
        density_floor: Some(floor),
        gamma: None,
        pivot_density: None,
        tone_curve: Some(tone_curve),
        crosstalk,
        ..Settings::default()
    })
}

/// sRGB display encoding, 0-1 linear in.
#[must_use]
pub fn srgb_encode(linear: f32) -> f32 {
    if linear <= 0.003_130_8 {
        linear * 12.92
    } else {
        1.055 * linear.powf(1.0 / 2.4) - 0.055
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn apply_matrix(matrix: [[f32; 3]; 3], vector: [f32; 3]) -> [f32; 3] {
        let mut out = [0.0f32; 3];
        for (row, value) in out.iter_mut().enumerate() {
            *value = matrix[row]
                .iter()
                .zip(vector.iter())
                .map(|(m, v)| m * v)
                .sum();
        }
        out
    }

    fn close(actual: f32, expected: f32, what: &str) {
        assert!(
            (actual - expected).abs() < 1e-3,
            "{what}: expected {expected}, got {actual}"
        );
    }

    fn invert_matrix(m: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
        let cofactor = |r: usize, c: usize| -> f32 {
            let (r1, r2, c1, c2) = match (r, c) {
                (0, 0) => (1, 2, 1, 2),
                (0, 1) => (1, 2, 0, 2),
                (0, 2) => (1, 2, 0, 1),
                (1, 0) => (0, 2, 1, 2),
                (1, 1) => (0, 2, 0, 2),
                (1, 2) => (0, 2, 0, 1),
                (2, 0) => (0, 1, 1, 2),
                (2, 1) => (0, 1, 0, 2),
                _ => (0, 1, 0, 1),
            };
            let minor = m[r1][c1] * m[r2][c2] - m[r1][c2] * m[r2][c1];
            if (r + c).is_multiple_of(2) {
                minor
            } else {
                -minor
            }
        };
        let det = m[0][0] * cofactor(0, 0) + m[0][1] * cofactor(0, 1) + m[0][2] * cofactor(0, 2);
        let mut inv = [[0.0f32; 3]; 3];
        for (row, out_row) in inv.iter_mut().enumerate() {
            for (col, cell) in out_row.iter_mut().enumerate() {
                *cell = cofactor(col, row) / det;
            }
        }
        inv
    }

    #[test]
    fn a_channel_anchor_fits_its_range() {
        // Ground truth chosen, neutrals computed from it, fit must recover it.
        let (floor, range) = (0.25f32, 2.0);
        let dark = floor + DARK_PRINT_TONE * range;
        let light = floor + LIGHT_PRINT_TONE * range;

        let fit = fit_anchor(dark, light, DARK_PRINT_TONE, LIGHT_PRINT_TONE).expect("range exists");
        close(fit.floor, floor, "black point");
        close(fit.ceiling - fit.floor, range, "density range");
    }

    #[test]
    fn degenerate_anchors_are_errors_not_zero_fits() {
        assert_eq!(
            fit_anchor(0.5, 0.5, DARK_PRINT_TONE, LIGHT_PRINT_TONE),
            Err(FitError::DegenerateAnchors)
        );
        assert_eq!(
            fit_anchor(0.3, 0.9, 0.5, 0.5),
            Err(FitError::DegenerateAnchors)
        );
    }

    #[test]
    fn crosstalk_recovers_a_known_gallery_row() {
        // Known mixing with a unit diagonal. Patches generated exactly from
        // the model; the fitter must recover the chosen rows.
        let chosen = [[1.0, 0.05, 0.02], [0.03, 1.0, 0.04], [0.01, 0.02, 1.0]];
        let (floor, range) = (0.25f32, 2.0);
        let anchor = Anchors {
            floor,
            ceiling: floor + range,
        };
        let anchors = [anchor; 3];

        let densities = [[0.50, 0.29, 0.20], [0.29, 0.60, 0.30], [0.21, 0.24, 0.55]];
        let patch: Vec<([f32; 3], [f32; 3])> = densities
            .iter()
            .map(|d| {
                let mut print = [0.0f32; 3];
                for o in 0..3 {
                    let corrected = chosen[o][0] * d[0] + chosen[o][1] * d[1] + chosen[o][2] * d[2];
                    print[o] = (corrected - floor) / range;
                }
                (*d, print)
            })
            .collect();

        let fit = fit_crosstalk(&anchors, &patch).expect("patches span the plane");
        for (row, expected_row) in chosen.iter().enumerate() {
            for (col, expected) in expected_row.iter().enumerate() {
                close(fit[row][col], *expected, "mixing recovered");
            }
        }
    }

    #[test]
    fn an_empty_patch_set_is_underetermined_not_silent() {
        let anchor = Anchors {
            floor: 0.25,
            ceiling: 2.25,
        };
        assert_eq!(
            fit_crosstalk(&[anchor; 3], &[]),
            Err(FitError::UnderdeterminedCrosstalk)
        );
    }

    fn synthetic_cells() -> ([[f32; 3]; 24], [[f32; 3]; 24]) {
        let chromatic = [
            [0.5, 0.2, 0.1],
            [0.2, 0.6, 0.2],
            [0.1, 0.3, 0.7],
            [0.8, 0.4, 0.2],
            [0.3, 0.9, 0.4],
            [0.4, 0.3, 1.0],
        ];
        let neutral_density = [0.0, 0.15, 0.4, 0.75, 1.2, 1.8].map(|density| [density; 3]);
        // Mild nonlinearity keeps the linear seed's off-diagonals small, which
        // is the fixed-point iteration's stated operating condition.
        let neutral_tone = [0.0, 0.0755, 0.2005, 0.3755, 0.6005, LIGHT_PRINT_TONE];
        let curve_density = std::array::from_fn(|channel| {
            std::array::from_fn(|knot| neutral_density[knot][channel])
        });
        let known_curve = ToneCurve::new(curve_density, neutral_tone).expect("valid curve");

        let mut cells = [[0.0; 3]; 24];
        let mut targets = [[0.0; 3]; 24];
        for index in 0..18 {
            cells[index] = chromatic[index % chromatic.len()];
            targets[index] =
                [0, 1, 2].map(|channel| known_curve.evaluate(channel, cells[index][channel]));
        }
        for row in 0..6 {
            let knot = 5 - row;
            cells[18 + row] = neutral_density[knot];
            targets[18 + row] = [neutral_tone[knot]; 3];
        }
        (cells, targets)
    }

    #[test]
    fn cell_fit_reproduces_the_six_measured_neutral_tones() {
        let (cells, targets) = synthetic_cells();
        let settings = fit_profile_with_cells(&cells, &targets, [LIGHT_PRINT_TONE; 3])
            .expect("synthetic chart fits");
        assert_eq!(settings.gamma, None);
        assert_eq!(settings.pivot_density, None);
        for (row, expected_row) in IDENTITY.iter().enumerate() {
            for (column, expected) in expected_row.iter().enumerate() {
                close(
                    settings.crosstalk[row][column],
                    *expected,
                    "identity crosstalk",
                );
            }
        }
        assert!(settings.tone_curve.is_some());
        let data = cells
            .iter()
            .flatten()
            .map(|density| 10f32.powf(-*density))
            .collect();
        let image = crate::image::LinearImage::new(24, 1, data).expect("synthetic chart image");
        let base = crate::pipeline::FilmBase {
            transmittance: [1.0; 3],
        };
        let rendered = crate::pipeline::invert(&image, &base, &settings);

        for (row, target) in targets.iter().enumerate().skip(18) {
            for (channel, expected) in target.iter().enumerate() {
                close(
                    rendered.data[row * 3 + channel],
                    *expected,
                    &format!("neutral cell {row}, channel {channel}"),
                );
            }
        }
        let ceilings = settings.density_max.expect("fit retains ceilings");
        for ceiling in ceilings {
            close(ceiling, 2.0, "known ceiling");
        }
    }

    #[test]
    fn every_fitted_crosstalk_row_sums_to_one() {
        // A row's scale is absorbed by the placement, but not by the noise: a
        // common-mode fluctuation reaches channel c multiplied by that row's
        // sum, so an un-normalized row turns luminance noise into chroma. The
        // fit must emit rows that sum to one, as the reference does.
        let (cells, targets) = synthetic_cells();
        let settings = fit_profile_with_cells(&cells, &targets, [LIGHT_PRINT_TONE; 3])
            .expect("synthetic chart fits");
        for row in settings.crosstalk {
            let sum: f32 = row.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "row {row:?} sums to {sum}");
        }
    }

    #[test]
    fn cell_fit_keeps_identity_and_renders_chromatic_targets() {
        let (cells, targets) = synthetic_cells();
        let settings = fit_profile_with_cells(&cells, &targets, [LIGHT_PRINT_TONE; 3])
            .expect("synthetic chart fits");
        let curve = settings.tone_curve.expect("fit emits a tone curve");

        let mut max_residual = 0.0f32;
        for (index, target) in targets[..18].iter().enumerate() {
            let corrected = mix(settings.crosstalk, cells[index]);
            for channel in 0..3 {
                let actual = curve.evaluate(channel, corrected[channel]);
                max_residual = max_residual.max((actual - target[channel]).abs());
            }
        }
        let mut max_matrix_residual = 0.0f32;
        for (actual_row, expected_row) in settings.crosstalk.iter().zip(IDENTITY) {
            for (actual, expected) in actual_row.iter().zip(expected_row) {
                max_matrix_residual = max_matrix_residual.max((actual - expected).abs());
            }
        }
        println!("synthetic chromatic max residual {max_residual:.9}");
        println!("synthetic matrix max residual {max_matrix_residual:.9}");
        assert!(max_matrix_residual <= 1e-3, "{max_matrix_residual}");
        assert!(max_residual <= 1e-3, "{max_residual}");
    }

    #[test]
    fn cell_fit_is_deterministic() {
        let (cells, targets) = synthetic_cells();
        let first = fit_profile_with_cells(&cells, &targets, [LIGHT_PRINT_TONE; 3])
            .expect("first synthetic fit");
        let second = fit_profile_with_cells(&cells, &targets, [LIGHT_PRINT_TONE; 3])
            .expect("second synthetic fit");
        assert_eq!(first, second);
    }

    #[test]
    fn cell_fit_rejects_neutral_densities_that_collapse_when_clamped() {
        let (mut cells, targets) = synthetic_cells();
        cells[22][0] = -0.2;
        cells[23][0] = -0.1;
        assert_eq!(
            fit_profile_with_cells(&cells, &targets, [LIGHT_PRINT_TONE; 3]),
            Err(FitError::NeutralRampCollapsed { channel: Some(0) })
        );
    }

    #[test]
    fn cell_fit_rejects_non_increasing_shared_neutral_tones() {
        let (cells, mut targets) = synthetic_cells();
        targets[22] = targets[21];
        assert_eq!(
            fit_profile_with_cells(&cells, &targets, [LIGHT_PRINT_TONE; 3]),
            Err(FitError::NeutralRampCollapsed { channel: None })
        );
    }

    #[test]
    fn fit_profile_composes_both_stages() {
        let chosen = [[1.0, 0.05, 0.02], [0.03, 1.0, 0.04], [0.01, 0.02, 1.0]];
        // The print's black is the film base (density zero) by definition, so
        // the generating model has no floor: print = M * d / ceiling.
        let ceiling = 2.0f32;
        let densities = [[0.50, 0.29, 0.20], [0.29, 0.60, 0.30], [0.21, 0.24, 0.55]];
        // The light anchor: the white neutral's measured density is the
        // inverse model of its print tone: M * d = tone * ceiling.
        let inv = invert_matrix(chosen);
        let light = apply_matrix(inv, [LIGHT_PRINT_TONE * ceiling; 3]);
        let patch: Vec<([f32; 3], [f32; 3])> = densities
            .iter()
            .map(|d| {
                let mut render = [0.0f32; 3];
                for o in 0..3 {
                    let corrected = chosen[o][0] * d[0] + chosen[o][1] * d[1] + chosen[o][2] * d[2];
                    render[o] = corrected / ceiling;
                }
                (*d, render)
            })
            .collect();

        let settings = fit_profile(light, [LIGHT_PRINT_TONE; 3], &patch).expect("nondegenerate");
        let floors = settings.density_floor.expect("a fit emits floors");
        let ceilings = settings.density_max.expect("a fit emits ceilings");
        for (i, actual_floor) in floors.iter().enumerate() {
            close(*actual_floor, 0.0, &format!("channel {i} black point"));
        }
        for (i, actual_ceiling) in ceilings.iter().enumerate() {
            close(
                *actual_ceiling,
                ceiling,
                &format!("channel {i} white point"),
            );
        }
        for (row, expected_row) in chosen.iter().enumerate() {
            for (col, expected) in expected_row.iter().enumerate() {
                close(settings.crosstalk[row][col], *expected, "mixing recovered");
            }
        }
    }
}
