//! Fitted calibration profiles.
//!
//! A profile is the measured answer to "what does this film, shot on this rig,
//! need?" — the per-channel density ceilings and the dye crosstalk correction.
//! It is data, not code: a fitted profile can be shared, versioned, and edited
//! by hand, and it is what a calibration run produces and a conversion run
//! consumes.
//!
//! The format is deliberately plain text, one `key = value` per line, with `#`
//! comments. It is six fields; a parser for that is smaller than the dependency
//! it would take to avoid writing one. Unknown keys are an error rather than a
//! shrug, because a typo in a hand-edited profile should not silently fall back
//! to defaults and produce plausible-looking wrong output.

use std::fmt;

use crate::pipeline::{
    FilmMode, IDENTITY, Settings,
    tone::{KNOTS, ToneCurve, ToneCurveError},
};

/// Format version, so an old profile can be rejected rather than misread.
pub const VERSION: u32 = 1;

/// How a profile's numbers were arrived at.
///
/// Mandatory provenance (ADR 0006). A hand-tuned profile is not wrong, but it
/// must say so: a consumer is entitled to weigh a number against how it was
/// produced, and a library of unlabelled numbers is worse than no library.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Method {
    /// Built-in neutral defaults. Nothing was fitted.
    #[default]
    Neutral,
    /// Fitted from paired scans on a known rig.
    Fitted,
    /// Derived from published spectral data rather than measured.
    Derived,
    /// Adjusted by hand until it looked right.
    Tuned,
}

impl fmt::Display for Method {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Neutral => "neutral",
            Self::Fitted => "fitted",
            Self::Derived => "derived",
            Self::Tuned => "tuned",
        })
    }
}

/// Text keyword for a film family.
fn family_keyword(mode: FilmMode) -> &'static str {
    match mode {
        FilmMode::ColorNegative => "c41",
        FilmMode::BlackAndWhite => "bw",
        FilmMode::Slide => "slide",
    }
}

/// Parses a film-family keyword, rejecting unknown spellings.
fn parse_family(line: usize, key: &str, value: &str) -> Result<FilmMode, ParseError> {
    match value {
        "c41" => Ok(FilmMode::ColorNegative),
        "bw" => Ok(FilmMode::BlackAndWhite),
        "slide" => Ok(FilmMode::Slide),
        other => Err(ParseError::BadValue {
            line,
            key: key.to_owned(),
            reason: format!("`{other}` is not a family (expected c41, bw or slide)"),
        }),
    }
}

impl Method {
    /// Parses a method keyword, rejecting unknown spellings.
    fn parse(line: usize, key: &str, value: &str) -> Result<Self, ParseError> {
        match value {
            "neutral" => Ok(Self::Neutral),
            "fitted" => Ok(Self::Fitted),
            "derived" => Ok(Self::Derived),
            "tuned" => Ok(Self::Tuned),
            other => Err(ParseError::BadValue {
                line,
                key: key.to_owned(),
                reason: format!(
                    "`{other}` is not a method (expected neutral, fitted, derived or tuned)"
                ),
            }),
        }
    }
}

/// A fitted calibration profile.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Profile {
    /// Film stock the profile was fitted for, for the reader's benefit.
    pub film: String,
    /// Camera or rig the profile was fitted on. Crosstalk is a property of the
    /// whole scanning setup, not the film, so the same stock can need different
    /// values on a different rig.
    pub camera: String,
    /// How these numbers were arrived at.
    pub method: Method,
    /// Frames the fit used. A fit from three frames and one from sixty are not
    /// equally trustworthy, and should not look identical.
    pub frames: u32,
    /// Process family this profile was fitted for, if any.
    ///
    /// A family-scoped profile (e.g. a rig calibration from a neutral wedge)
    /// applies to every stock processed through that family. A per-stock
    /// profile omits the key.
    pub family: Option<FilmMode>,
    /// The fitted conversion settings.
    ///
    /// A profile text is explicit by definition, so these always carry concrete
    /// values: a neutral profile states the pipeline's own defaults rather than
    /// leaving the bounds unset, and `Default` therefore serialises.
    pub settings: Settings,
}

impl Profile {
    /// The neutral built-in profile: exactly the pipeline's default render.
    ///
    /// It exists because a profile text is explicit by definition — the reader
    /// requires `density_max` — so a profile that means "no fit" still has to say
    /// what it means. What it means is [`Settings::default`]'s own ceilings, not
    /// a flat 2.0: a neutral profile that renders differently from no profile at
    /// all is a different profile wearing the name.
    #[must_use]
    pub fn neutral() -> Self {
        Self::default()
    }
}

/// Why a profile could not be read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseError {
    /// A line was neither blank, a comment, nor `key = value`.
    Malformed {
        /// 1-based line number.
        line: usize,
        /// The line as written.
        text: String,
    },
    /// A key the format does not define. Almost always a typo.
    UnknownKey {
        /// 1-based line number.
        line: usize,
        /// The unrecognised key.
        key: String,
    },
    /// A known key with a value that could not be interpreted.
    BadValue {
        /// 1-based line number.
        line: usize,
        /// The key whose value was rejected.
        key: String,
        /// What was wrong with it.
        reason: String,
    },
    /// A version this build does not understand.
    UnsupportedVersion {
        /// The version found in the file.
        found: u32,
    },
    /// A required key was absent.
    MissingKey {
        /// The key that was not found.
        key: &'static str,
    },
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Malformed { line, text } => {
                write!(f, "line {line} is not `key = value`: {text}")
            }
            Self::UnknownKey { line, key } => {
                write!(f, "line {line}: unknown key `{key}` (typo?)")
            }
            Self::BadValue { line, key, reason } => {
                write!(f, "line {line}: bad value for `{key}`: {reason}")
            }
            Self::UnsupportedVersion { found } => write!(
                f,
                "profile version {found} is not supported, this build reads version {VERSION}"
            ),
            Self::MissingKey { key } => write!(f, "required key `{key}` is missing"),
        }
    }
}

impl std::error::Error for ParseError {}

impl fmt::Display for Profile {
    /// Renders the profile as text.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Some(max) = self.settings.density_max else {
            // Unreachable in practice: every constructor of `Profile` carries
            // explicit bounds, so a `None` here is a caller bug, and the
            // failure to serialise is the honest report.
            return Err(fmt::Error);
        };
        let matrix = self.settings.crosstalk;

        writeln!(f, "# grainbase calibration profile")?;
        writeln!(
            f,
            "# Fitted from paired scans. Edit by hand if you know why."
        )?;
        writeln!(f)?;
        writeln!(f, "version = {VERSION}")?;
        writeln!(f, "film = {}", quote(&self.film))?;
        writeln!(f, "camera = {}", quote(&self.camera))?;
        writeln!(f, "method = {}", self.method)?;
        writeln!(f, "frames = {}", self.frames)?;
        if let Some(family) = self.family {
            writeln!(f, "family = {}", family_keyword(family))?;
        }
        writeln!(f, "density_max = {:.6} {:.6} {:.6}", max[0], max[1], max[2])?;
        // Optional keys stay optional on both sides: an older profile parses
        // as well as a newer one.
        if let Some(key) = self.settings.key_density {
            writeln!(f, "key_density = {key:.6}")?;
        }
        if let Some([red, green, blue]) = self.settings.density_floor {
            writeln!(f, "density_floor = {red:.6} {green:.6} {blue:.6}")?;
        }
        if let Some([red, green, blue]) = self.settings.gamma {
            writeln!(f, "gamma = {red:.6} {green:.6} {blue:.6}")?;
        }
        if let Some([red, green, blue]) = self.settings.pivot_density {
            writeln!(f, "pivot_density = {red:.6} {green:.6} {blue:.6}")?;
        }
        if let Some(curve) = self.settings.tone_curve.as_ref() {
            write!(f, "tone_density =")?;
            for channel in curve.density() {
                for density in channel {
                    write!(f, " {density}")?;
                }
            }
            writeln!(f)?;
            write!(f, "tone_value =")?;
            for value in curve.value() {
                write!(f, " {value}")?;
            }
            writeln!(f)?;
        }
        writeln!(f, "# Rows are output channels, columns are dye densities.")?;
        writeln!(
            f,
            "crosstalk = {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6}",
            matrix[0][0],
            matrix[0][1],
            matrix[0][2],
            matrix[1][0],
            matrix[1][1],
            matrix[1][2],
            matrix[2][0],
            matrix[2][1],
            matrix[2][2],
        )?;
        Ok(())
    }
}

impl Profile {
    /// Reads a profile from text.
    ///
    /// # Errors
    ///
    /// Returns [`ParseError`] for a malformed line, an unknown key, an
    /// unsupported version, a missing required key, or a value that cannot be
    /// interpreted.
    pub fn parse(text: &str) -> Result<Self, ParseError> {
        let mut version = None;
        let mut film = None;
        let mut camera = None;
        let mut method = None;
        let mut frames = None;
        let mut family = None;
        let mut density_max = None;
        let mut key_density = None;
        let mut density_floor = None;
        let mut gamma = None;
        let mut pivot_density = None;
        let mut tone_density = None;
        let mut tone_value = None;
        let mut crosstalk = None;

        for (index, raw) in text.lines().enumerate() {
            let line = index + 1;
            let content = raw.trim();
            if content.is_empty() || content.starts_with('#') {
                continue;
            }

            let Some((key, value)) = content.split_once('=') else {
                return Err(ParseError::Malformed {
                    line,
                    text: raw.to_owned(),
                });
            };
            let (key, value) = (key.trim(), value.trim());

            match key {
                "version" => version = Some(parse_u32(line, key, value)?),
                "film" => film = Some(unquote(line, key, value)?),
                "camera" => camera = Some(unquote(line, key, value)?),
                "method" => method = Some(Method::parse(line, key, value)?),
                "frames" => frames = Some(parse_u32(line, key, value)?),
                "family" => family = Some(parse_family(line, key, value)?),
                "density_max" => density_max = Some(parse_floats::<3>(line, key, value)?),
                "density_floor" => density_floor = Some(parse_floats::<3>(line, key, value)?),
                "key_density" => {
                    key_density = Some(parse_floats::<1>(line, key, value)?[0]);
                }
                "gamma" => gamma = Some(parse_floats::<3>(line, key, value)?),
                "pivot_density" => pivot_density = Some(parse_floats::<3>(line, key, value)?),
                "tone_density" => {
                    tone_density = Some((line, parse_floats::<{ KNOTS * 3 }>(line, key, value)?));
                }
                "tone_value" => {
                    tone_value = Some((line, parse_floats::<KNOTS>(line, key, value)?));
                }
                "crosstalk" => {
                    let flat = parse_floats::<9>(line, key, value)?;
                    crosstalk = Some([
                        [flat[0], flat[1], flat[2]],
                        [flat[3], flat[4], flat[5]],
                        [flat[6], flat[7], flat[8]],
                    ]);
                }
                other => {
                    return Err(ParseError::UnknownKey {
                        line,
                        key: other.to_owned(),
                    });
                }
            }
        }

        let found = version.ok_or(ParseError::MissingKey { key: "version" })?;
        if found != VERSION {
            return Err(ParseError::UnsupportedVersion { found });
        }

        let tone_curve = parse_tone_curve(tone_density, tone_value)?;

        Ok(Self {
            film: film.ok_or(ParseError::MissingKey { key: "film" })?,
            camera: camera.ok_or(ParseError::MissingKey { key: "camera" })?,
            method: method.ok_or(ParseError::MissingKey { key: "method" })?,
            frames: frames.ok_or(ParseError::MissingKey { key: "frames" })?,
            family,
            settings: Settings {
                // A parsed profile's bounds are explicit by definition.
                density_max: Some(
                    density_max.ok_or(ParseError::MissingKey { key: "density_max" })?,
                ),
                density_floor,
                gamma,
                pivot_density,
                tone_curve,
                crosstalk: crosstalk.ok_or(ParseError::MissingKey { key: "crosstalk" })?,
                key_density,
                ..Settings::default()
            },
        })
    }
}

/// Parses the paired optional tone-curve keys.
fn parse_tone_curve(
    tone_density: Option<(usize, [f32; KNOTS * 3])>,
    tone_value: Option<(usize, [f32; KNOTS])>,
) -> Result<Option<ToneCurve>, ParseError> {
    let curve = match (tone_density, tone_value) {
        (None, None) => None,
        (Some((line, _)), None) => {
            return Err(ParseError::BadValue {
                line,
                key: "tone_density".to_owned(),
                reason: "requires `tone_value` as well".to_owned(),
            });
        }
        (None, Some((line, _))) => {
            return Err(ParseError::BadValue {
                line,
                key: "tone_value".to_owned(),
                reason: "requires `tone_density` as well".to_owned(),
            });
        }
        (Some((density_line, flat)), Some((value_line, value))) => {
            let density = std::array::from_fn(|channel| {
                std::array::from_fn(|knot| flat[channel * KNOTS + knot])
            });
            let curve = ToneCurve::new(density, value).map_err(|error| {
                let bad_value = matches!(
                    error,
                    ToneCurveError::NonFiniteValue { .. }
                        | ToneCurveError::NonIncreasingValue { .. }
                        | ToneCurveError::ValueOutOfRange { .. }
                );
                ParseError::BadValue {
                    line: if bad_value { value_line } else { density_line },
                    key: if bad_value {
                        "tone_value"
                    } else {
                        "tone_density"
                    }
                    .to_owned(),
                    reason: error.to_string(),
                }
            })?;
            Some(curve)
        }
    };
    Ok(curve)
}

/// Wraps a string in quotes, escaping embedded quotes and backslashes.
fn quote(value: &str) -> String {
    format!("\"{}\"", value.replace('\\', "\\\\").replace('"', "\\\""))
}

/// Undoes [`quote`].
fn unquote(line: usize, key: &str, value: &str) -> Result<String, ParseError> {
    let bad = |reason: &str| ParseError::BadValue {
        line,
        key: key.to_owned(),
        reason: reason.to_owned(),
    };

    let Some(inner) = value
        .strip_prefix('"')
        .and_then(|rest| rest.strip_suffix('"'))
    else {
        return Err(bad("expected a quoted string"));
    };

    let mut out = String::with_capacity(inner.len());
    let mut characters = inner.chars();
    while let Some(character) = characters.next() {
        if character != '\\' {
            out.push(character);
            continue;
        }
        match characters.next() {
            Some('\\') => out.push('\\'),
            Some('"') => out.push('"'),
            _ => return Err(bad("dangling escape")),
        }
    }
    Ok(out)
}

/// Parses a whole number.
fn parse_u32(line: usize, key: &str, value: &str) -> Result<u32, ParseError> {
    value.parse().map_err(|_| ParseError::BadValue {
        line,
        key: key.to_owned(),
        reason: format!("`{value}` is not a whole number"),
    })
}

/// Parses `N` whitespace-separated floats.
fn parse_floats<const N: usize>(
    line: usize,
    key: &str,
    value: &str,
) -> Result<[f32; N], ParseError> {
    let bad = |reason: String| ParseError::BadValue {
        line,
        key: key.to_owned(),
        reason,
    };

    let parts: Vec<&str> = value.split_whitespace().collect();
    if parts.len() != N {
        return Err(bad(format!("expected {N} numbers, found {}", parts.len())));
    }

    let mut out = [0.0f32; N];
    for (slot, part) in out.iter_mut().zip(parts) {
        let parsed: f32 = part
            .parse()
            .map_err(|_| bad(format!("`{part}` is not a number")))?;
        if !parsed.is_finite() {
            return Err(bad(format!("`{part}` is not finite")));
        }
        *slot = parsed;
    }
    Ok(out)
}

/// The identity crosstalk matrix, for tests and callers that want it by name.
pub const NO_CROSSTALK: [[f32; 3]; 3] = IDENTITY;

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Profile {
        Profile {
            film: "Portra 400".to_owned(),
            camera: "Sony ILCE-6000".to_owned(),
            method: Method::Fitted,
            frames: 12,
            family: None,
            settings: Settings {
                density_max: Some([1.85, 1.92, 1.74]),
                density_floor: None,
                gamma: None,
                pivot_density: None,
                crosstalk: [[1.0, 0.05, 0.02], [0.03, 1.0, 0.04], [0.01, 0.02, 1.0]],
                key_density: Some(0.3123),
                ..Settings::default()
            },
        }
    }

    #[test]
    fn a_profile_survives_a_round_trip() {
        let original = sample();
        let text = original.to_string();
        let parsed = Profile::parse(&text).expect("should parse");
        assert_eq!(parsed, original);
    }

    #[test]
    fn the_default_profile_is_valid_and_neutral() {
        let text = Profile::neutral().to_string();
        let parsed = Profile::parse(&text).expect("should parse");

        // The one thing a neutral profile must do: render exactly like no
        // profile. Loading one used to write a flat 2.0 into every ceiling, which
        // made "neutral" a different look rather than the absence of one.
        assert_eq!(parsed.settings.density_floor, None);
        assert_eq!(parsed.settings.gamma, None);
        assert_eq!(parsed.settings.pivot_density, None);
        assert_eq!(
            parsed.settings.crosstalk, IDENTITY,
            "default means no correction"
        );

        let ceilings = parsed
            .settings
            .density_max
            .expect("a neutral profile states its ceilings");
        let defaults = crate::pipeline::default_density_max();
        for channel in 0..3 {
            assert!(
                (ceilings[channel] - defaults[channel]).abs() < 1e-5,
                "a neutral profile carries the pipeline's own ceilings, within the \
                 profile text's precision: got {} for channel {channel}, expected {}",
                ceilings[channel],
                defaults[channel]
            );
        }
    }

    #[test]
    fn print_curve_terms_round_trip() {
        let text = "# c\n# a\nversion = 1\nfilm = \"x\"\ncamera = \"y\"\n\
                    method = fitted\nframes = 3\ndensity_max = 1 2 3\n\
                    density_floor = 0.1 0.2 0.3\ngamma = 1.2 0.9 1.1\n\
                    pivot_density = 1.45 1.45 1.45\ncrosstalk = 1 0 0 0 1 0 0 0 1\n";
        let parsed = Profile::parse(text).expect("parses");
        assert_eq!(
            parsed.settings.gamma,
            Some([1.2, 0.9, 1.1]),
            "the curve's per-channel exponents"
        );
        assert_eq!(
            parsed.settings.pivot_density,
            Some([1.45; 3]),
            "the pivot's density anchor"
        );

        // And the round trip keeps them.
        let again = Profile::parse(&parsed.to_string()).expect("round trip");
        assert_eq!(again.settings.gamma, parsed.settings.gamma);
        assert_eq!(again.settings.pivot_density, parsed.settings.pivot_density);
    }

    #[test]
    fn a_measured_tone_curve_round_trips() {
        let mut original = sample();
        original.settings.tone_curve = Some(
            crate::pipeline::tone::ToneCurve::new(
                [
                    [0.0, 0.1, 0.25, 0.45, 0.7, 1.0],
                    [0.05, 0.2, 0.4, 0.65, 0.95, 1.3],
                    [0.1, 0.3, 0.55, 0.85, 1.2, 1.6],
                ],
                [0.02, 0.12, 0.35, 0.6, 0.82, 0.9],
            )
            .expect("valid curve"),
        );

        let text = original.to_string();
        assert!(text.contains("tone_density ="));
        assert!(text.contains("tone_value ="));
        let parsed = Profile::parse(&text).expect("tone curve should round-trip");
        assert_eq!(parsed, original);
    }

    #[test]
    fn half_a_tone_curve_is_rejected() {
        let density = "tone_density = 0 0.1 0.25 0.45 0.7 1.0 \
                       0.05 0.2 0.4 0.65 0.95 1.3 0.1 0.3 0.55 0.85 1.2 1.6\n";
        let value = "tone_value = 0.02 0.12 0.35 0.6 0.82 0.9\n";
        for extra in [density, value] {
            let text = format!(
                "version = 1\nfilm = \"x\"\ncamera = \"y\"\nmethod = fitted\nframes = 3\n\
                 density_max = 1 2 3\n{extra}crosstalk = 1 0 0 0 1 0 0 0 1\n"
            );
            assert!(matches!(
                Profile::parse(&text),
                Err(ParseError::BadValue { .. })
            ));
        }
    }

    #[test]
    fn non_increasing_tone_curve_density_is_a_bad_value() {
        let text = "version = 1\nfilm = \"x\"\ncamera = \"y\"\nmethod = fitted\nframes = 3\n\
                    density_max = 1 2 3\n\
                    tone_density = 0 0.1 0.1 0.45 0.7 1.0 \
                    0.05 0.2 0.4 0.65 0.95 1.3 0.1 0.3 0.55 0.85 1.2 1.6\n\
                    tone_value = 0.02 0.12 0.35 0.6 0.82 0.9\n\
                    crosstalk = 1 0 0 0 1 0 0 0 1\n";
        assert!(matches!(
            Profile::parse(text),
            Err(ParseError::BadValue { .. })
        ));
    }

    #[test]
    fn comments_and_blank_lines_are_ignored() {
        let text = "# a comment\n\nversion = 1\n\n# another\nfilm = \"x\"\ncamera = \"y\"\n\
                    method = fitted\nframes = 3\n\
                    density_max = 1 2 3\ncrosstalk = 1 0 0 0 1 0 0 0 1\n";
        assert!(Profile::parse(text).is_ok());
    }

    #[test]
    fn a_typo_in_a_key_is_an_error_not_a_silent_default() {
        // The failure this guards: a mistyped key silently falls back to the
        // default and produces plausible-looking wrong output.
        let text = "version = 1\nfilm = \"x\"\ncamera = \"y\"\ndensity_mx = 1 2 3\n\
                    crosstalk = 1 0 0 0 1 0 0 0 1\n";
        assert_eq!(
            Profile::parse(text),
            Err(ParseError::UnknownKey {
                line: 4,
                key: "density_mx".to_owned()
            })
        );
    }

    #[test]
    fn a_wrong_number_count_is_rejected() {
        let text = "version = 1\nfilm = \"x\"\ncamera = \"y\"\ndensity_max = 1 2\n\
                    crosstalk = 1 0 0 0 1 0 0 0 1\n";
        assert!(matches!(
            Profile::parse(text),
            Err(ParseError::BadValue { line: 4, .. })
        ));
    }

    #[test]
    fn a_missing_required_key_is_reported() {
        let text = "version = 1\nfilm = \"x\"\ncamera = \"y\"\nmethod = fitted\nframes = 3\n\
                    density_max = 1 2 3\n";
        assert_eq!(
            Profile::parse(text),
            Err(ParseError::MissingKey { key: "crosstalk" })
        );
    }

    #[test]
    fn provenance_is_required_and_not_defaulted() {
        // ADR 0006: a profile must say how its numbers were produced. Silently
        // assuming a method would let a guess pass as a measurement.
        for (omit, key) in [("method", "method"), ("frames", "frames")] {
            let mut lines = vec![
                "version = 1".to_owned(),
                "film = \"x\"".to_owned(),
                "camera = \"y\"".to_owned(),
                "method = fitted".to_owned(),
                "frames = 3".to_owned(),
                "density_max = 1 2 3".to_owned(),
                "crosstalk = 1 0 0 0 1 0 0 0 1".to_owned(),
            ];
            lines.retain(|line| !line.starts_with(omit));

            assert_eq!(
                Profile::parse(&lines.join("\n")),
                Err(ParseError::MissingKey { key }),
                "omitting {omit} should be reported, not defaulted"
            );
        }
    }

    #[test]
    fn an_unknown_method_is_rejected() {
        let text = "version = 1\nfilm = \"x\"\ncamera = \"y\"\nmethod = vibes\nframes = 3\n\
                    density_max = 1 2 3\ncrosstalk = 1 0 0 0 1 0 0 0 1\n";
        assert!(matches!(
            Profile::parse(text),
            Err(ParseError::BadValue { line: 4, .. })
        ));
    }

    #[test]
    fn the_built_in_default_declares_itself_unfitted() {
        assert_eq!(Profile::default().method, Method::Neutral);
        assert_eq!(Profile::default().frames, 0);
    }

    #[test]
    fn a_neutral_profile_renders_like_no_profile_at_output_precision() {
        // The profile text carries six decimals, so a written neutral profile's
        // values are within rounding of the defaults rather than bit-identical.
        // What matters is that they are indistinguishable in the 16-bit output the
        // encoder writes — a neutral profile must not be a look.
        let source = crate::image::LinearImage::new(2, 1, vec![0.6, 0.4, 0.2, 0.1, 0.9, 0.3])
            .expect("well-formed");
        let base = crate::pipeline::FilmBase {
            transmittance: [0.8, 0.5, 0.3],
        };

        let default = crate::pipeline::invert(&source, &base, &Settings::default());
        let parsed = Profile::parse(&Profile::neutral().to_string()).expect("parses");
        let neutral = crate::pipeline::invert(&source, &base, &parsed.settings);

        for (plain, from_profile) in default.data.iter().zip(&neutral.data) {
            let plain = i32::from(crate::encode::to_srgb16(*plain));
            let from_profile = i32::from(crate::encode::to_srgb16(*from_profile));
            assert!(
                (plain - from_profile).abs() <= 1,
                "a neutral profile must be indistinguishable at the encoder's \
                 resolution: {plain} vs {from_profile}"
            );
        }
    }

    #[test]
    fn provenance_survives_a_round_trip() {
        let parsed = Profile::parse(&sample().to_string()).expect("should parse");
        assert_eq!(parsed.method, Method::Fitted);
        assert_eq!(parsed.frames, 12);
    }

    #[test]
    fn a_future_version_is_refused_rather_than_misread() {
        let text = "version = 99\nfilm = \"x\"\ncamera = \"y\"\ndensity_max = 1 2 3\n\
                    crosstalk = 1 0 0 0 1 0 0 0 1\n";
        assert_eq!(
            Profile::parse(text),
            Err(ParseError::UnsupportedVersion { found: 99 })
        );
    }

    #[test]
    fn a_non_finite_value_is_refused() {
        let text = "version = 1\nfilm = \"x\"\ncamera = \"y\"\ndensity_max = 1 inf 3\n\
                    crosstalk = 1 0 0 0 1 0 0 0 1\n";
        assert!(matches!(
            Profile::parse(text),
            Err(ParseError::BadValue { line: 4, .. })
        ));
    }

    #[test]
    fn a_line_that_is_not_key_value_is_rejected_with_its_number() {
        let text = "version = 1\ngarbage\n";
        assert_eq!(
            Profile::parse(text),
            Err(ParseError::Malformed {
                line: 2,
                text: "garbage".to_owned()
            })
        );
    }

    #[test]
    fn quoted_strings_round_trip_with_awkward_characters() {
        let profile = Profile {
            film: "Fuji \"Neopan\" 400".to_owned(),
            camera: "rig\\1".to_owned(),
            ..Profile::neutral()
        };
        let parsed = Profile::parse(&profile.to_string()).expect("should parse");
        assert_eq!(parsed.film, profile.film);
        assert_eq!(parsed.camera, profile.camera);
    }

    #[test]
    fn family_round_trips_with_each_value() {
        for family in [
            FilmMode::ColorNegative,
            FilmMode::BlackAndWhite,
            FilmMode::Slide,
        ] {
            let mut profile = sample();
            profile.family = Some(family);
            let parsed = Profile::parse(&profile.to_string()).expect("should parse");
            assert_eq!(parsed.family, Some(family));
        }
    }

    #[test]
    fn profile_without_family_round_trips() {
        let mut profile = sample();
        profile.family = None;
        let parsed = Profile::parse(&profile.to_string()).expect("should parse");
        assert_eq!(parsed.family, None);
    }

    #[test]
    fn unknown_family_value_is_rejected() {
        let text = "version = 1\nfilm = \"x\"\ncamera = \"y\"\nmethod = fitted\nframes = 3\n\
                    family = e6\ndensity_max = 1 2 3\ncrosstalk = 1 0 0 0 1 0 0 0 1\n";
        assert!(matches!(
            Profile::parse(text),
            Err(ParseError::BadValue { line: 6, .. })
        ));
    }
}
