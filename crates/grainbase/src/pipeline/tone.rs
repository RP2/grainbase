//! Measured print-tone curves for the neutral ramp.
//!
//! The three dye channels have separate density axes, but the ramp is neutral:
//! every channel prints the same patch at the same shared tone. Monotone cubic
//! interpolation reproduces those measurements without overshoot, and an
//! exponential shoulder continues above the chart's white patch.

use std::fmt;

/// Number of measured patches in the neutral ramp.
pub const KNOTS: usize = 6;

/// The shoulder's density width as a share of the ramp's density span.
///
/// A print bends toward its Dmax over a range proportional to the tonal range it
/// carries. Measured against the maintainer's sunlit frame: with the last
/// segment's slope the red shoulder reaches 1.0 within 0.15 logD, so highlights
/// a stop above the chart clip; at half the ramp span the same frame keeps its
/// texture, matching the lab's rolloff.
const SHOULDER_SPAN_SHARE: f32 = 0.5;

/// A per-channel monotone curve from corrected density to linear print tone.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToneCurve {
    density: [[f32; KNOTS]; 3],
    // Shared by channels because the measured ramp is neutral.
    value: [f32; KNOTS],
    slope: [[f32; KNOTS]; 3],
}

/// Why measured tone-curve knots were rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToneCurveError {
    /// A density knot was not finite.
    NonFiniteDensity {
        /// Dye channel containing the knot.
        channel: usize,
        /// Zero-based knot index.
        knot: usize,
    },
    /// A density knot did not exceed the preceding knot in its channel.
    NonIncreasingDensity {
        /// Dye channel containing the knot.
        channel: usize,
        /// Zero-based knot index of the offending knot.
        knot: usize,
    },
    /// A shared print tone was not finite.
    NonFiniteValue {
        /// Zero-based knot index.
        knot: usize,
    },
    /// A shared print tone did not exceed the preceding tone.
    NonIncreasingValue {
        /// Zero-based knot index of the offending tone.
        knot: usize,
    },
    /// A shared print tone was outside `0.0..=1.0`.
    ValueOutOfRange {
        /// Zero-based knot index.
        knot: usize,
    },
}

impl fmt::Display for ToneCurveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteDensity { channel, knot } => {
                write!(f, "channel {channel} density knot {knot} is not finite")
            }
            Self::NonIncreasingDensity { channel, knot } => write!(
                f,
                "channel {channel} density does not strictly increase at knot {knot}"
            ),
            Self::NonFiniteValue { knot } => {
                write!(f, "print tone at knot {knot} is not finite")
            }
            Self::NonIncreasingValue { knot } => {
                write!(f, "print tone does not strictly increase at knot {knot}")
            }
            Self::ValueOutOfRange { knot } => {
                write!(f, "print tone at knot {knot} is outside 0..=1")
            }
        }
    }
}

impl std::error::Error for ToneCurveError {}

impl ToneCurve {
    /// Constructs a curve from measured knots.
    ///
    /// The shared values encode the neutral-ramp invariant: all three channels
    /// print each patch at the same tone.
    ///
    /// # Errors
    ///
    /// Returns an error when a density is not finite or strictly increasing in
    /// every channel, or when a shared value is not finite, strictly increasing,
    /// and in `0.0..=1.0`.
    pub fn new(density: [[f32; KNOTS]; 3], value: [f32; KNOTS]) -> Result<Self, ToneCurveError> {
        for (channel, knots) in density.iter().enumerate() {
            for (knot, &density) in knots.iter().enumerate() {
                if !density.is_finite() {
                    return Err(ToneCurveError::NonFiniteDensity { channel, knot });
                }
                if knot > 0 && density <= knots[knot - 1] {
                    return Err(ToneCurveError::NonIncreasingDensity { channel, knot });
                }
            }
        }
        for (knot, &tone) in value.iter().enumerate() {
            if !tone.is_finite() {
                return Err(ToneCurveError::NonFiniteValue { knot });
            }
            if !(0.0..=1.0).contains(&tone) {
                return Err(ToneCurveError::ValueOutOfRange { knot });
            }
            if knot > 0 && tone <= value[knot - 1] {
                return Err(ToneCurveError::NonIncreasingValue { knot });
            }
        }

        let slope = std::array::from_fn(|channel| pchip_slopes(&density[channel], &value));
        Ok(Self {
            density,
            value,
            slope,
        })
    }

    /// Returns the measured per-channel density knots for serialization.
    pub(crate) const fn density(&self) -> &[[f32; KNOTS]; 3] {
        &self.density
    }

    /// Returns the shared neutral print tones for serialization.
    pub(crate) const fn value(&self) -> &[f32; KNOTS] {
        &self.value
    }

    /// Returns the print tone for one channel's corrected density.
    ///
    /// The curve holds the measured black below the first knot and approaches
    /// white exponentially above the last knot. It is defined for every finite
    /// `density`.
    #[must_use]
    pub fn evaluate(&self, channel: usize, density: f32) -> f32 {
        let knots = &self.density[channel];
        if density <= knots[0] {
            return self.value[0];
        }

        let last = KNOTS - 1;
        if density > knots[last] {
            let last_value = self.value[last];
            // The shoulder's width is a fraction of the measured ramp's own
            // density span, not of the last measured segment. The print bends
            // over a range proportional to its tonal range, and a frame exposed
            // denser than the chart rides past the white knot: the last segment
            // alone is too narrow there and crushes the highlights flat.
            let span = (knots[last] - knots[0]).max(f32::MIN_POSITIVE);
            let scale = (SHOULDER_SPAN_SHARE * span).clamp(0.05, 1.0);
            return 1.0 - (1.0 - last_value) * (-(density - knots[last]) / scale).exp();
        }

        let upper = knots.partition_point(|knot| *knot <= density);
        let index = upper.saturating_sub(1).min(KNOTS - 2);
        let width = knots[index + 1] - knots[index];
        let t = (density - knots[index]) / width;
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;
        (h00 * self.value[index]
            + h10 * width * self.slope[channel][index]
            + h01 * self.value[index + 1]
            + h11 * width * self.slope[channel][index + 1])
            .clamp(0.0, 1.0)
    }

    /// Returns the same print in per-frame-normalized coordinates.
    ///
    /// The neutral ramp's knots are not evenly spaced in density, and each
    /// channel's spacing differs; averaging each knot's normalized position
    /// across the channels gives one shared grid. Evaluating a frame at its own
    /// normalized position on this shared curve is what gives every channel the
    /// same slope through the print, so a common-mode density fluctuation stays
    /// luminance instead of becoming colour. The chart's own knots land within a
    /// few normalized points of the shared grid, so its tones move by less than
    /// a level.
    #[must_use]
    pub fn normalized_curve(&self) -> Option<Self> {
        let mut knots = [0.0f32; KNOTS];
        for (knot, slot) in knots.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for channel in 0..3 {
                let span = self.density[channel][KNOTS - 1] - self.density[channel][0];
                if span <= f32::MIN_POSITIVE {
                    return None;
                }
                sum += (self.density[channel][knot] - self.density[channel][0]) / span;
            }
            *slot = sum / 3.0;
        }
        knots[0] = 0.0;
        knots[KNOTS - 1] = 1.0;
        Self::new([knots; 3], self.value).ok()
    }

    /// Returns the corrected density that renders at `tone` for one channel.
    ///
    /// Bisection searches the measured knots and two density units of shoulder.
    /// Values below the measured black and above white clamp to that search's
    /// bounds. Every finite `tone` returns without panicking.
    #[must_use]
    pub fn inverse(&self, channel: usize, tone: f32) -> f32 {
        let knots = &self.density[channel];
        let high = knots[KNOTS - 1] + 2.0;
        if tone <= self.value[0] {
            return knots[0];
        }
        if tone >= 1.0 {
            return high;
        }

        let mut low = knots[0];
        let mut high = high;
        for _ in 0..80 {
            let middle = f32::midpoint(low, high);
            if self.evaluate(channel, middle) < tone {
                low = middle;
            } else {
                high = middle;
            }
        }
        f32::midpoint(low, high)
    }
}

/// Computes Fritsch-Carlson derivatives for one channel.
fn pchip_slopes(density: &[f32; KNOTS], value: &[f32; KNOTS]) -> [f32; KNOTS] {
    let mut width = [0.0; KNOTS - 1];
    let mut secant = [0.0; KNOTS - 1];
    for index in 0..KNOTS - 1 {
        width[index] = density[index + 1] - density[index];
        secant[index] = (value[index + 1] - value[index]) / width[index];
    }

    let mut slope = [0.0; KNOTS];
    slope[0] = endpoint_slope(width[0], width[1], secant[0], secant[1]);
    slope[KNOTS - 1] = endpoint_slope(
        width[KNOTS - 2],
        width[KNOTS - 3],
        secant[KNOTS - 2],
        secant[KNOTS - 3],
    );
    for index in 1..KNOTS - 1 {
        let before = secant[index - 1];
        let after = secant[index];
        if before == 0.0 || after == 0.0 || before.signum() != after.signum() {
            slope[index] = 0.0;
        } else {
            let weight1 = 2.0 * width[index] + width[index - 1];
            let weight2 = width[index] + 2.0 * width[index - 1];
            slope[index] = (weight1 + weight2) / (weight1 / before + weight2 / after);
        }
    }
    slope
}

/// Computes a shape-preserving PCHIP endpoint derivative.
fn endpoint_slope(width: f32, next_width: f32, secant: f32, next_secant: f32) -> f32 {
    if secant == 0.0 {
        return 0.0;
    }
    let slope = ((2.0 * width + next_width) * secant - width * next_secant) / (width + next_width);
    if slope.signum() != secant.signum() {
        0.0
    } else if secant.signum() != next_secant.signum() && slope.abs() > 3.0 * secant.abs() {
        3.0 * secant
    } else {
        slope
    }
}

#[cfg(test)]
mod tests {
    use super::{KNOTS, ToneCurve, ToneCurveError};

    fn densities() -> [[f32; KNOTS]; 3] {
        [
            [0.0, 0.1, 0.25, 0.45, 0.7, 1.0],
            [0.05, 0.2, 0.4, 0.65, 0.95, 1.3],
            [0.1, 0.3, 0.55, 0.85, 1.2, 1.6],
        ]
    }

    fn tones() -> [f32; KNOTS] {
        [0.02, 0.12, 0.35, 0.6, 0.82, 0.9]
    }

    fn curve() -> ToneCurve {
        ToneCurve::new(densities(), tones()).expect("valid measured knots")
    }

    #[test]
    fn reproduces_every_measured_knot() {
        let curve = curve();
        for channel in 0..3 {
            for knot in 0..KNOTS {
                let actual = curve.evaluate(channel, densities()[channel][knot]);
                assert!(
                    (actual - tones()[knot]).abs() <= 1e-5,
                    "channel {channel}, knot {knot}: expected {}, got {actual}",
                    tones()[knot]
                );
            }
        }
    }

    #[test]
    fn is_monotone_and_in_range_across_each_channel() {
        let curve = curve();
        for channel in 0..3 {
            let mut previous = curve.evaluate(channel, 0.0);
            for step in 1..=300_u16 {
                let input = f32::from(step) / 100.0;
                let actual = curve.evaluate(channel, input);
                assert!(
                    actual >= previous,
                    "channel {channel} decreased at {input}: {previous} -> {actual}"
                );
                assert!(
                    (0.0..=1.0).contains(&actual),
                    "channel {channel} left the print range at {input}: {actual}"
                );
                previous = actual;
            }
        }
    }

    #[test]
    fn inverse_round_trips_reachable_tones_including_the_shoulder() {
        let curve = curve();
        for channel in 0..3 {
            let mut max_residual = 0.0f32;
            for step in 2..=98_u16 {
                let tone = f32::from(step) / 100.0;
                let actual = curve.evaluate(channel, curve.inverse(channel, tone));
                max_residual = max_residual.max((actual - tone).abs());
                assert!(
                    (actual - tone).abs() <= 1e-4,
                    "channel {channel}, tone {tone}: got {actual}"
                );
            }

            let last = densities()[channel][KNOTS - 1];
            let shoulder_tone = curve.evaluate(channel, last + 0.5);
            let shoulder_density = curve.inverse(channel, shoulder_tone);
            assert!(shoulder_density > last);
            let actual = curve.evaluate(channel, shoulder_density);
            assert!((actual - shoulder_tone).abs() <= 1e-4);
            println!("inverse channel {channel}: max residual {max_residual:.9}");
        }
    }

    #[test]
    fn inverse_clamps_finite_tones_to_the_search_bounds() {
        let curve = curve();
        for channel in 0..3 {
            let high = densities()[channel][KNOTS - 1] + 2.0;
            assert_eq!(curve.inverse(channel, -1.0), densities()[channel][0]);
            assert_eq!(curve.inverse(channel, 1.0), high);
            assert_eq!(curve.inverse(channel, f32::MAX), high);
        }
    }

    #[test]
    fn toe_holds_the_measured_black() {
        let curve = curve();
        for channel in 0..3 {
            assert_eq!(curve.evaluate(channel, -10.0), tones()[0]);
            assert_eq!(curve.evaluate(channel, densities()[channel][0]), tones()[0]);
        }
    }

    #[test]
    fn shoulder_rises_smoothly_toward_white() {
        let curve = curve();
        for channel in 0..3 {
            let last = densities()[channel][KNOTS - 1];
            let at_knot = curve.evaluate(channel, last);
            let shoulder = curve.evaluate(channel, last + 0.5);
            let far_shoulder = curve.evaluate(channel, last + 5.0);
            assert!(
                shoulder > at_knot,
                "channel {channel} shoulder did not rise"
            );
            assert!(shoulder < 1.0, "channel {channel} shoulder clipped");
            assert!(
                far_shoulder > 0.99,
                "channel {channel} did not approach white"
            );

            let epsilon = 1e-4;
            let before = curve.evaluate(channel, last - epsilon);
            let after = curve.evaluate(channel, last + epsilon);
            assert!(
                (after - before).abs() <= 1e-3,
                "channel {channel} is discontinuous: {before} -> {after}"
            );
        }
    }

    #[test]
    fn rejects_non_increasing_densities() {
        let mut density = densities();
        density[1][3] = density[1][2];
        assert!(ToneCurve::new(density, tones()).is_err());

        let mut density = densities();
        density[2][4] = density[2][5];
        assert!(ToneCurve::new(density, tones()).is_err());
    }

    #[test]
    fn rejects_non_finite_or_out_of_range_knots() {
        let mut density = densities();
        density[0][2] = f32::NAN;
        assert!(ToneCurve::new(density, tones()).is_err());

        let mut value = tones();
        value[4] = 1.1;
        assert!(ToneCurve::new(densities(), value).is_err());

        let mut value = tones();
        value[4] = f32::INFINITY;
        assert!(ToneCurve::new(densities(), value).is_err());
    }

    #[test]
    fn rejects_non_increasing_shared_tones() {
        let mut value = tones();
        value[3] = value[2];
        assert!(matches!(
            ToneCurve::new(densities(), value),
            Err(ToneCurveError::NonIncreasingValue { knot: 3 })
        ));
    }
}
