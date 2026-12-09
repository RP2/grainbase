//! Batch conversion: a folder of scans in, finished positives out.
//!
//! The folder is treated as one roll. That matters for the film base: the mask,
//! the light source and the camera's channel gains are all fixed by the setup,
//! while the scene changes from frame to frame, so the base is a roll property.
//! Measuring it per frame would let scan noise move the cast around between
//! frames of the same roll.

use std::fmt;
use std::path::{Path, PathBuf};
use std::{fs, io};

use rayon::prelude::*;

use crate::geometry;
pub use crate::image::Flips;
use crate::image::LinearImage;
use crate::overlay;
use crate::pipeline::{self, FilmBase, Settings, film_base, flat, grade};
use crate::{decode, encode};

pub use crate::pipeline::FilmMode;

/// Extensions treated as camera RAW input, matched case-insensitively.
const RAW_EXTENSIONS: &[&str] = &[
    "arw", "dng", "cr2", "cr3", "nef", "nrw", "rw2", "raf", "orf", "pef", "srw",
];

/// Sample points drawn in the diagnostic overlay.
///
/// A drawing of every point the base sample reads is a filled rectangle; this
/// is enough marks to show the shape of the sample and which side of the strip
/// it came from.
const OVERLAY_SAMPLE_MARKS: usize = 400;

/// Frames sampled to measure the roll's film base.
///
/// Decoding is the expensive part, and these frames are decoded twice: once to
/// sample the base, once to convert. A handful is enough, and they are spread
/// across the folder so one unusual frame cannot set the base for the roll.
const BASE_SAMPLE: usize = 3;

/// Largest per-frame exposure correction, in log10 density.
///
/// 2115 needs about 0.3 against the calibration key; the bound stops a
/// deliberately dark scene from being rescued into daylight.
const MAX_EXPOSURE_DENSITY: f32 = 0.4;

/// Largest per-frame cast correction, in log10 density.
///
/// The reference implementation's midtone cast bound (`midtone_cast_max_offset`
/// = 0.20). A cast is small area-wide filtration; a larger
/// deviation is scene colour. The confidence ramp below is ours: the reference
/// excludes foliage/sky/water by hue, which this renderer does not port, so the
/// magnitude fade is the guard that keeps a one-colour scene neutral.
const MAX_CAST_DENSITY: f32 = 0.20;

/// Deviation at which the cast correction falls to zero, and the width of that
/// ramp: below `CAST_FULL` the frame is corrected fully, at `CAST_NONE` never.
///
/// Ours, not the reference's (which gates by hue): measured on the fixtures, a
/// genuine cast sits well under 0.05 logD while a one-colour scene is far past
/// 0.20, so the ramp prefers no correction when the frame is ambiguous.
const CAST_FULL: f32 = 0.05;
const CAST_NONE: f32 = 0.20;

/// What to convert, and where to put it.
#[derive(Debug, Clone, PartialEq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "each bool names an independent operator decision; the alternatives \
              would obscure which decisions are active"
)]
pub struct Job {
    /// Folder of scans. Treated as one roll.
    pub input: PathBuf,
    /// Folder for the finished positives. Mirrors the input tree.
    pub output: PathBuf,
    /// Which film the scans are.
    pub mode: FilmMode,
    /// Conversion settings. Neutral unless a calibration profile was loaded.
    pub settings: Settings,
    /// Whether to locate the film frame and crop to it.
    ///
    /// Off in the free CLI: the frame's edges are what a camera scan states
    /// least reliably — the film's aspect varies with the crop the lab or the
    /// rig applied, and content edges inside the picture imitate the film's own
    /// — so the conversion keeps the whole scan and the operator crops. The
    /// base measurement does not depend on this: it is taken from the film the
    /// punch bands bound, which is found without a frame.
    pub crop: bool,
    /// The operator's orientation decision (spec step 1), carried by the whole
    /// roll: a roll is scanned one way.
    pub flips: Flips,
    /// Whether to write a diagnostic overlay beside each positive.
    ///
    /// The overlay is the oriented scan with the pipeline's own marks on it:
    /// the frame it found, the punch bands, and the film the base was measured
    /// from. Off by default: it is a debugging surface, not an output.
    pub overlay: bool,
    /// Whether to meter each frame's integral color before rendering.
    ///
    /// The meter pulls the frame's integral density back toward its own
    /// neutral, so a film or scanning cast is corrected without the scene's own
    /// light being neutralized; the pull is weighted down when the frame is a
    /// scene that is genuinely one color rather than a cast. Per frame, because
    /// the cast moves while the unexposed stock does not.
    ///
    /// Applies only to [`FilmMode::ColorNegative`] and [`FilmMode::BlackAndWhite`];
    /// slide is already a positive, so the integral-to-neutral model does not
    /// apply.
    pub meter: bool,
    /// Whether to normalize a slide scan by its clear film base.
    ///
    /// Only meaningful for [`FilmMode::Slide`]; for color and B&W negatives the
    /// base is always used to neutralize the film. Off by default: the scan is
    /// the positive.
    pub slide_normalize: bool,
    /// Optional authoritative base sample rectangle, as fractions `[x0, y0, x1,
    /// y1]` of the uncropped scan.
    ///
    /// When supplied, the film base is measured from exactly this rectangle and
    /// the band machinery is ignored. For glare-heavy rigs a hand-placed
    /// rebate rectangle beats every heuristic.
    pub base_sample: Option<[f32; 4]>,
    /// The film base supplied by hand, as per-channel transmittance.
    ///
    /// The reference tools' own escape hatch for a border they cannot locate:
    /// NLP and `VueScan` both document sampling the film border by hand rather
    /// than inferring it from frame statistics. When set, it is authoritative
    /// and no detector runs.
    pub film_base: Option<[f32; 3]>,
    /// A per-channel gain measured from a blank light-table capture.
    ///
    /// Optional: without it the conversion runs unchanged. With it, the gain is
    /// applied in linear light before the base is measured, which removes the
    /// rig's smooth illumination field — measured at about ±4% across this
    /// rig's frame, and a four-fold reduction in the border's low-frequency
    /// variation.
    pub flat: Option<flat::FlatField>,
    /// Whether to place each frame's own density range on the print.
    ///
    /// The grade is the per-frame counterpart of the film base: it stretches the
    /// frame's textured-cell percentile bounds onto the print's density span
    /// (which fixes an exposure that is a stop hot and a per-frame channel
    /// imbalance) and applies a bounded level anchor on the frame's own level.
    /// Nothing here is pooled: a frame's level is the frame's own.
    pub autograde: bool,
    /// Long side of the delivered positive, in pixels; `0` keeps full size.
    ///
    /// Delivery is a box average, so the output is what a screen shows anyway:
    /// nine source pixels in every delivered pixel, which is also where the
    /// measured noise drops by 2.7×. A scan delivered at full size is a working
    /// file, not the finished positive.
    pub max_dimension: u32,
    /// Captures averaged per frame, in linear light, before conversion.
    ///
    /// For a static capture (copy stand, fixed exposure and white balance):
    /// sensor shot noise falls by the square root of the count while the film's
    /// own grain stays, because the grain is fixed in the emulsion and the
    /// sensor noise is fresh in every exposure. Files are grouped in sorted
    /// order, so the captures of one frame must sort together. `1` disables it.
    pub stack: usize,
}

/// What happened to one frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// Converted to this output path.
    Converted(PathBuf),
    /// Output was already up to date.
    Skipped(PathBuf),
    /// Failed, with a human-readable reason.
    Failed(PathBuf, String),
}

/// The result of a whole run.
#[derive(Debug, Default, Clone)]
pub struct Report {
    /// One entry per input frame, in input order.
    pub outcomes: Vec<Outcome>,
}

impl Report {
    /// How many frames were converted.
    #[must_use]
    pub fn converted(&self) -> usize {
        self.count_matching(|outcome| matches!(outcome, Outcome::Converted(_)))
    }

    /// How many frames were skipped as already up to date.
    #[must_use]
    pub fn skipped(&self) -> usize {
        self.count_matching(|outcome| matches!(outcome, Outcome::Skipped(_)))
    }

    /// The failures, as `(path, reason)`.
    #[must_use]
    pub fn failures(&self) -> Vec<(&Path, &str)> {
        self.outcomes
            .iter()
            .filter_map(|outcome| match outcome {
                Outcome::Failed(path, reason) => Some((path.as_path(), reason.as_str())),
                Outcome::Converted(_) | Outcome::Skipped(_) => None,
            })
            .collect()
    }

    fn count_matching(&self, predicate: impl Fn(&Outcome) -> bool) -> usize {
        self.outcomes.iter().filter(|o| predicate(o)).count()
    }
}

/// Why a frame could not be converted.
#[derive(Debug)]
pub enum Error {
    /// The scan could not be decoded.
    Decode(decode::Error),
    /// The positive could not be written.
    Encode(encode::Error),
    /// The output directory could not be created.
    Io(io::Error),
    /// The captures in one stack do not match.
    ///
    /// Averaging assumes the same geometry and orientation; a hand-held shot or
    /// a mixed-orientation group would smear instead of denoise.
    StackMismatch(String),
    /// The film base could not be measured from the scan.
    ///
    /// The punch bands are what a base measurement is built on: they mark where
    /// the film is, and the film between them holds the unexposed base. A scan
    /// whose bands are not visible leaves nothing to measure, and inventing a
    /// value there is worse than refusing — the operator knows their film and
    /// can hand the base over.
    NoFilmBase,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Decode(err) => write!(f, "{err}"),
            Self::Encode(err) => write!(f, "{err}"),
            Self::Io(err) => write!(f, "{err}"),
            Self::StackMismatch(detail) => write!(f, "captures in a stack must match: {detail}"),
            Self::NoFilmBase => write!(
                f,
                "no film base could be measured: the scan shows no sprocket bands to measure \
                 between. Measure the base by hand and pass --film-base r,g,b, or a rebate \
                 rectangle as --base-sample x0,y0,x1,y1"
            ),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Decode(err) => Some(err),
            Self::Encode(err) => Some(err),
            Self::Io(err) => Some(err),
            Self::NoFilmBase | Self::StackMismatch(_) => None,
        }
    }
}

impl From<decode::Error> for Error {
    fn from(err: decode::Error) -> Self {
        Self::Decode(err)
    }
}

impl From<encode::Error> for Error {
    fn from(err: encode::Error) -> Self {
        Self::Encode(err)
    }
}

impl From<io::Error> for Error {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

/// Whether a job needs a measured film base.
///
/// Color negative and black-and-white always need a base to neutralize the
/// film. Slide needs a base only when normalization is requested; otherwise the
/// scan is the output.
#[must_use]
fn needs_measured_base(mode: FilmMode, slide_normalize: bool) -> bool {
    match mode {
        FilmMode::ColorNegative | FilmMode::BlackAndWhite => true,
        FilmMode::Slide => slide_normalize,
    }
}

/// Converts every scan in the job's folder.
///
/// Frames are processed in parallel. A frame that fails does not stop the run:
/// one unreadable scan should not cost a whole roll, so failures are collected
/// in the report. Order is preserved regardless of thread scheduling.
#[must_use]
pub fn run(job: &Job) -> Report {
    let mut inputs = Vec::new();
    if let Err(err) = collect_inputs(&job.input, &mut inputs) {
        return Report {
            outcomes: vec![Outcome::Failed(job.input.clone(), err.to_string())],
        };
    }
    // Deterministic order, so the sampling below is reproducible.
    inputs.sort();

    // Slide without normalization needs no base: skip the expensive pooled
    // measurement and the per-frame detection entirely.
    let calibration = if needs_measured_base(job.mode, job.slide_normalize) {
        roll_calibration(job, &inputs)
    } else {
        RollCalibration::default()
    };

    // Groups of `stack` consecutive files are one frame. A trailing group
    // smaller than the count is still converted; the average is over what is
    // there, and one missing capture is not worth failing a roll.
    let stack = job.stack.max(1);
    let groups: Vec<&[PathBuf]> = if stack > 1 {
        inputs.chunks(stack).collect()
    } else {
        Vec::new()
    };
    let outcomes = if stack > 1 {
        groups
            .par_iter()
            .map(|group| convert_one(job, group, calibration.base.as_ref()))
            .collect()
    } else {
        inputs
            .par_iter()
            .map(|input| convert_one(job, std::slice::from_ref(input), calibration.base.as_ref()))
            .collect()
    };

    Report { outcomes }
}

/// Converts one frame, or reports why not.
fn convert_one(job: &Job, inputs: &[PathBuf], base: Option<&FilmBase>) -> Outcome {
    let Some(input) = inputs.first() else {
        return Outcome::Failed(PathBuf::new(), "empty stack".to_owned());
    };
    let Some(output) = output_path_for(&job.input, &job.output, input) else {
        return Outcome::Failed(
            input.clone(),
            "input is not inside the job's input folder".to_owned(),
        );
    };

    if is_up_to_date(inputs, &output) {
        return Outcome::Skipped(output);
    }

    match convert_frame(
        inputs,
        &output,
        &job.settings,
        base,
        job.flips,
        job.crop,
        job.base_sample,
        job.film_base,
        job.overlay,
        job.meter,
        job.mode,
        job.slide_normalize,
        job.flat.as_ref(),
        job.autograde,
        job.max_dimension,
    ) {
        Ok(()) => Outcome::Converted(output),
        Err(err) => Outcome::Failed(input.clone(), err.to_string()),
    }
}

/// Crops to the film frame, when asked and when one can be found.
///
/// Anything ambiguous leaves the image alone. A bad crop is worse than no crop,
/// and an underexposed frame has weaker edges.
fn cropped(image: &LinearImage, frame: &geometry::Frame) -> LinearImage {
    geometry::apply(image, frame)
}

/// Decodes one frame, locates it, measures its base, crops it, inverts it, and
/// writes the positive.
///
/// The order is fixed by the documented lab pipeline (see the private repo's
/// `docs/protocol/negative-scan-order-of-operations.md`; numbered steps below
/// cite it):
///
/// 1. *Orient first*: the operator's flips — the emulsion-side mirror and any
///    180° — are applied to the raw scan before anything is detected, one
///    mirror decision per roll, never derived from EXIF.
/// 2. *Find the frame* on the oriented scan. The frame carries the mechanical
///    knowledge of where the film and its rebate are.
/// 3. *Measure the film base on the still-uncropped scan*, by source
///    precedence. A caller-supplied roll-level base wins (the roll's base is
///    one measurement, per the lab tools' border-lock practice); then a
///    manually supplied per-channel base; then a manually supplied sample
///    rectangle; then the film between the punch bands, which the film's own
///    geometry locates. Nothing else: a scan whose bands cannot be found is
///    refused, because the operator's hand measurement is the documented
///    fallback there — a further heuristic would be a guess in the one place
///    the reference tools say not to guess.
/// 4. *Crop* to the exposed frame, so the inversion only sees picture pixels.
/// 5. *Invert*, with the settings (a profile when loaded).
///
/// # Errors
///
/// Propagates decode, encode, and output-directory failures.
#[expect(
    clippy::too_many_arguments,
    reason = "the documented order has five measured inputs plus the operator's \
              switches; collapsing them into a struct would hide which \
              parameters the caller did not supply"
)]
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "each bool parameter names an independent operator decision; \
              replacing them with enums would add indirection without \
              clarifying the call sites"
)]
pub fn convert_frame(
    inputs: &[PathBuf],
    output: &Path,
    settings: &Settings,
    base: Option<&FilmBase>,
    flips: Flips,
    crop: bool,
    base_sample: Option<[f32; 4]>,
    film_base: Option<[f32; 3]>,
    overlay: bool,
    meter: bool,
    mode: FilmMode,
    slide_normalize: bool,
    flat: Option<&flat::FlatField>,
    autograde: bool,
    max_dimension: u32,
) -> Result<(), Error> {
    let scan = decode_stack(inputs, |path| decode::decode(path).map_err(Error::from))?;

    // Orient before anything is measured: the flips are the operator's
    // decision about which side of the film faced the lens.
    let uncropped = scan.linear.flipped(flips);

    // The rig's illumination field, when a blank was supplied. It is applied
    // before the base is measured, so the base and every density are read on the
    // corrected light.
    let uncropped = match flat {
        Some(field) => field.flatten(&uncropped),
        None => uncropped,
    };

    // Find the frame once. Its punch bands and the film they bound are what the
    // base is measured from; its rectangle is what a crop would use, when the
    // caller asked for one.
    let frame = geometry::find(&uncropped).unwrap_or_else(|| geometry::Frame::whole(&uncropped));
    let cropped = if crop {
        let c = cropped(&uncropped, &frame);
        if c.width == 0 || c.height == 0 {
            None
        } else {
            Some(c)
        }
    } else {
        None
    };

    // The base is always measured on the uncropped scan: neutralizing the
    // mask precedes the crop in the documented order. Slide without
    // normalization needs no base at all, so the whole measurement is skipped.
    let measured;
    let base: Option<&FilmBase> = if !needs_measured_base(mode, slide_normalize) {
        None
    } else if let Some(base) = base {
        Some(base)
    } else if let Some(values) = film_base {
        measured = FilmBase {
            transmittance: values.map(|value| value.max(f32::MIN_POSITIVE)),
        };
        Some(&measured)
    } else if let Some(rect) = base_sample {
        measured = FilmBase::detect_in_rect(&uncropped, rect, film_base::DEFAULT_PERCENTILE);
        Some(&measured)
    } else if let Some(base) = measured_between_sprockets(&uncropped, &frame) {
        // The base is the unexposed film. The punch rows between the
        // perforations are where it is guaranteed to be: outside the exposure,
        // and clear of the light table. Nothing here reads the picture.
        measured = base;
        Some(&measured)
    } else {
        // Nothing to measure from: refuse rather than invent a base.
        return Err(Error::NoFilmBase);
    };

    // The meter pulls the frame's integral back to neutral. It runs here, after
    // the base is measured and the frame is located, so the region it reads is the
    // exposure rather than the rebate or the light table. The model is for
    // negatives/film casts only, so it is skipped for slide.
    let mut frame_settings = match base {
        Some(base) => exposed_settings(settings, &uncropped, base, &frame),
        None => *settings,
    };
    // The frame's colour against the profile's neutral axis. Per frame, bounded:
    // a cast is small area-wide filtration, not scene colour.
    if let (Some(axis), Some(base)) = (neutral_axis(&frame_settings), base) {
        let region = frame.sample_region().exposure_region(&uncropped, base);
        if let Some(cast) = cast_correction(
            &uncropped,
            base,
            region.rect_fractions(&uncropped),
            frame_settings.crosstalk,
            axis,
        ) {
            frame_settings.cast = Some(cast);
        }
    }
    if meter
        && mode != FilmMode::Slide
        && let Some(base) = base
    {
        frame_settings = metered_settings(&frame_settings, &uncropped, base, &frame);
    }
    // The grade places the frame's own range; slide is the positive and B&W has
    // no per-channel range to balance, so only the color negative is graded.
    if autograde
        && mode == FilmMode::ColorNegative
        && let Some(base) = base
    {
        frame_settings = graded_settings(&frame_settings, &uncropped, base, &frame);
    }

    if std::env::var_os("GRAINBASE_TRACE").is_some() {
        eprintln!(
            "trace: exposure {:?} cast {:?}",
            frame_settings.exposure, frame_settings.cast
        );
    }
    // One dispatcher for every mode; slide's normalize option rides alongside
    // the settings, since it is not part of the color model.
    let source = cropped.as_ref().unwrap_or(&uncropped);
    let positive = pipeline::convert(source, base, &frame_settings, mode, slide_normalize);

    // With the crop off, the output *is* the scan the decisions were made on, so
    // the marks belong on it: one image shows the final frame and where the
    // pipeline looked, in the same coordinates. With the crop on, the output is
    // a sub-rectangle the marks would not line up with, so they go to a separate
    // annotated scan instead.
    let positive = if overlay {
        let bands: Vec<film_base::FilmRegion> = frame.holes.iter().flatten().copied().collect();
        let samples = FilmBase::sprocket_sample_points(&uncropped, &bands, OVERLAY_SAMPLE_MARKS);
        let sprockets = FilmBase::sprocket_holes(&uncropped, &bands);
        let color_region = base.map(|base| frame.sample_region().exposure_region(&uncropped, base));
        let marks = overlay::Marks {
            holes: &frame.holes,
            sprockets: &sprockets,
            film: frame.film.as_ref(),
            samples: &samples,
            color_region: color_region.as_ref(),
            crop: if crop { Some(&frame) } else { None },
        };
        if cropped.is_some() {
            encode::encode(&overlay::annotate(&uncropped, &marks), overlay_path(output))?;
            positive
        } else {
            overlay::annotate(&positive, &marks)
        }
    } else {
        positive
    };

    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)?;
    }
    // Delivery comes last: the grade, the denoise and the print all work at the
    // scan's resolution, and only the finished positive is reduced.
    encode::encode(&positive.downscaled(max_dimension), output)?;
    Ok(())
}

/// The roll's film constants, measured from a spread of frames.
///
/// Only constants belong here. The base is set by the stock, the processing and
/// the rig — the same film on every frame — so it is pooled to beat scan noise.
/// Anything inside the exposed frame (level, cast, bounds) is the frame's own
/// and is measured per frame; pooling it would let one scene move another.
#[derive(Debug, Default, Clone, Copy)]
struct RollCalibration {
    /// The pooled film base, when the roll could be sampled.
    base: Option<FilmBase>,
}

/// The roll calibration a run starts from, empty when a base was supplied by hand.
///
/// A hand-supplied base is authoritative. The documented precedence puts the
/// operator's value ahead of every detector, and the base is a roll property, so
/// supplying it disables the pooled estimate for the whole run — not only for the
/// frames the pool would have failed to measure. The grade's level then falls
/// back to each frame's own midpoint.
fn roll_calibration(job: &Job, inputs: &[PathBuf]) -> RollCalibration {
    if job.film_base.is_some() {
        return RollCalibration::default();
    }
    roll_base(inputs, job.flips, job.base_sample)
}

/// Measures the roll's film base from a spread of frames.
///
/// Frames are sampled evenly across the folder and the per-channel median is
/// taken, so one odd frame's *measurement* cannot set the base. The base itself
/// is the same unexposed film on every frame; nothing inside the exposed frame
/// is pooled.
fn roll_base(inputs: &[PathBuf], flips: Flips, base_sample: Option<[f32; 4]>) -> RollCalibration {
    if inputs.len() <= 1 {
        // Nothing to pool, and one frame is its own best estimate.
        return RollCalibration::default();
    }

    let step = (inputs.len() / BASE_SAMPLE).max(1);
    let mut sampled: Vec<FilmBase> = Vec::new();
    for input in inputs.iter().step_by(step).take(BASE_SAMPLE) {
        let Ok(scan) = decode::decode(input) else {
            continue;
        };
        let oriented = scan.linear.flipped(flips);
        let frame = geometry::find(&oriented).unwrap_or_else(|| geometry::Frame::whole(&oriented));
        // A frame with nothing to measure contributes nothing; the conversion
        // refuses rather than guessing if none of them does.
        let Some(base) = roll_frame_base(&oriented, &frame, base_sample) else {
            continue;
        };
        sampled.push(base);
    }

    if sampled.is_empty() {
        return RollCalibration::default();
    }

    let mut transmittance = [0.0f32; 3];
    for (channel, slot) in transmittance.iter_mut().enumerate() {
        let mut values: Vec<f32> = sampled
            .iter()
            .map(|base| base.transmittance[channel])
            .collect();
        let middle = values.len() / 2;
        values.select_nth_unstable_by(middle, f32::total_cmp);
        *slot = values[middle];
    }
    sampled.clear();

    RollCalibration {
        base: Some(FilmBase {
            transmittance: transmittance.map(|value| value.max(f32::MIN_POSITIVE)),
        }),
    }
}

/// One sampled frame's base for the roll measurement.
///
/// The same source ordering as [`convert_frame`], minus the supplied-base
/// case: a manual rectangle, else the film the punch bands bound.
fn roll_frame_base(
    uncropped: &LinearImage,
    frame: &geometry::Frame,
    base_sample: Option<[f32; 4]>,
) -> Option<FilmBase> {
    if let Some(rect) = base_sample {
        return Some(FilmBase::detect_in_rect(
            uncropped,
            rect,
            film_base::DEFAULT_PERCENTILE,
        ));
    }
    measured_between_sprockets(uncropped, frame)
}

/// The base measured from the film between the sprocket holes, when the scan
/// shows any punch at all.
///
/// The punch bands are the one structure a camera scan states reliably, and the
/// film between their perforations is unexposed by construction. A frame with no
/// band has no base to measure, and the caller has to ask the operator.
fn measured_between_sprockets(image: &LinearImage, frame: &geometry::Frame) -> Option<FilmBase> {
    let bands: Vec<film_base::FilmRegion> = frame.holes.iter().flatten().copied().collect();
    if bands.is_empty() {
        return None;
    }
    let base = FilmBase::detect_between_sprockets(image, &bands);
    // The identity base means the sampler found nothing to read — a band with no
    // lit punch, or no gap between two holes. That is not a measurement, and
    // converting with it would render every frame wrong in silence.
    (base != FilmBase::IDENTITY).then_some(base)
}

/// The settings with this frame's own print exposure folded in.
///
/// The level is the frame's median luma density against the profile's
/// calibration key, bounded. Per frame: a dark neighbour cannot move this
/// frame's exposure, because nothing inside the exposed frame is pooled.
fn exposed_settings(
    settings: &Settings,
    image: &LinearImage,
    base: &FilmBase,
    frame: &geometry::Frame,
) -> Settings {
    let mut settings = *settings;
    let Some(key) = settings.key_density else {
        return settings;
    };
    let region = frame.sample_region().exposure_region(image, base);
    let Some(level) = pipeline::meter::level(
        image,
        base,
        region.rect_fractions(image),
        settings.crosstalk,
    ) else {
        return settings;
    };
    settings.exposure = Some((level - key).clamp(-MAX_EXPOSURE_DENSITY, MAX_EXPOSURE_DENSITY));
    settings
}

/// The profile's neutral axis: the per-channel density offset of a neutral.
///
/// The fitted neutral ramp's knots give, per channel, the density a gray
/// occupies. Their offsets from the three-channel mean are the film's own
/// neutral shape (the LAD imbalance), which is what a frame's neutrals are
/// compared with — never with equality, which would neutralise a film cast into
/// the scene's opposite.
#[expect(
    clippy::cast_precision_loss,
    reason = "the knot count is six, exactly representable in f32"
)]
fn neutral_axis(settings: &Settings) -> Option<[f32; 3]> {
    let curve = settings.tone_curve?;
    let knots = curve.density();
    let mean: [f32; 3] = std::array::from_fn(|channel| {
        knots[channel].iter().sum::<f32>() / pipeline::tone::KNOTS as f32
    });
    let centre = (mean[0] + mean[1] + mean[2]) / 3.0;
    Some(mean.map(|value| value - centre))
}

/// The frame's cast against `axis`, from its block medians, bounded.
///
/// Blocks are used, not pixels: a cast is large-area, while grain and dust are
/// not. The per-channel deviation of a block from the profile's neutral shape is
/// measured and the median taken, so a minority of coloured content cannot set
/// it. The correction fades out as the deviation grows: a large, consistent
/// deviation is scene colour, not a cast.
fn cast_correction(
    image: &LinearImage,
    base: &FilmBase,
    rect: [f32; 4],
    crosstalk: [[f32; 3]; 3],
    axis: [f32; 3],
) -> Option<[f32; 3]> {
    let blocks = pipeline::meter::blocks(image, base, rect);
    if blocks.len() < pipeline::meter::MIN_BLOCKS {
        return None;
    }
    let mut deviations: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for block in &blocks {
        let corrected = pipeline::mix(crosstalk, block.density);
        let mean = (corrected[0] + corrected[1] + corrected[2]) / 3.0;
        for (channel, values) in deviations.iter_mut().enumerate() {
            values.push(corrected[channel] - mean - axis[channel]);
        }
    }
    let median: [f32; 3] = std::array::from_fn(|channel| {
        let values = &mut deviations[channel];
        values.sort_unstable_by(f32::total_cmp);
        let middle = values.len() / 2;
        if values.len().is_multiple_of(2) {
            f32::midpoint(values[middle - 1], values[middle])
        } else {
            values[middle]
        }
    });
    let magnitude = median.iter().map(|value| value.abs()).fold(0.0, f32::max);
    let confidence = ((CAST_NONE - magnitude) / (CAST_NONE - CAST_FULL)).clamp(0.0, 1.0);
    Some(median.map(|value| (value * confidence).clamp(-MAX_CAST_DENSITY, MAX_CAST_DENSITY)))
}

/// The settings with the frame's metered printer point folded in, or unchanged
/// when the frame cannot be metered.
///
/// The meter's correction is a shift of the density axis, which is exactly a
/// moved black point: the render already reads a per-channel `density_floor`,
/// so the printer point is written there and the ceiling — and so the contrast —
/// is left alone. The analysis region is the frame's own exposure region, the
/// same region every picture-reading operation samples, so the integral never
/// counts the rebate, the holes, or the light table.
fn metered_settings(
    settings: &Settings,
    image: &LinearImage,
    base: &FilmBase,
    frame: &geometry::Frame,
) -> Settings {
    let region = frame.sample_region().exposure_region(image, base);
    let Some(metering) = pipeline::meter::meter(image, base, region.rect_fractions(image)) else {
        return *settings;
    };
    let floor = settings.density_floor.unwrap_or([0.0; 3]);
    Settings {
        density_floor: Some([0, 1, 2].map(|channel| floor[channel] - metering.correction[channel])),
        ..*settings
    }
}

/// The settings with the frame's automatic grade folded in, or unchanged when
/// the frame cannot be measured.
///
/// The grade records what the frame measures — its textured-cell density bounds
/// and its level — while the print's span and gray come from the settings, so
/// this only writes the per-frame operand. The analysis region is the same
/// exposure region the meter uses.
fn graded_settings(
    settings: &Settings,
    image: &LinearImage,
    base: &FilmBase,
    frame: &geometry::Frame,
) -> Settings {
    let region = frame.sample_region().exposure_region(image, base);
    let floor = settings.density_floor.unwrap_or([0.0; 3]);
    let Some(measurement) = grade::measure(
        image,
        base,
        region.rect_fractions(image),
        pipeline::IDENTITY,
        floor,
    ) else {
        return *settings;
    };
    if std::env::var_os("GRAINBASE_TRACE").is_some() {
        eprintln!(
            "trace: grade dense {:?} thin {:?} midpoint {:?}",
            measurement.dense, measurement.thin, measurement.midpoint
        );
    }
    // A one-frame roll has no pool, and one frame is its own best estimate —
    // the per-frame Auto Density a single frame can have.
    Settings {
        grade: Some(grade::Grade::new(&measurement, None)),
        ..*settings
    }
}

/// Where the diagnostic overlay for an output goes: beside it, marked.
///
/// The overlay is the annotated scan a conversion measured from — the frame it
/// found, the punch bands it kept clear of, and the film it read the base
/// from. It exists
/// so that a wrong result can be told apart from a wrong report, and so a bug
/// report can carry the pipeline's own view of the scan.
fn overlay_path(output: &Path) -> PathBuf {
    let mut path = output.to_path_buf();
    let stem = output.file_stem().map_or_else(
        || "overlay".to_owned(),
        |stem| format!("{}-overlay", stem.to_string_lossy()),
    );
    path.set_file_name(stem);
    path.set_extension("png");
    path
}

/// Where the positive for `file` goes: the input tree mirrored, extension `.png`.
fn output_path_for(input_root: &Path, output_root: &Path, file: &Path) -> Option<PathBuf> {
    let relative = file.strip_prefix(input_root).ok()?;
    let mut output = output_root.join(relative);
    output.set_extension("png");
    Some(output)
}

/// Whether an existing output can stand in for converting the input again.
///
/// A plain comparison rather than a recorded hash: an output at least as new as
/// its input is treated as current. Content-hash sidecars would survive a move
/// that changes timestamps, and are the refinement to make here.
fn is_up_to_date(inputs: &[PathBuf], output: &Path) -> bool {
    let Ok(output_meta) = output.metadata() else {
        return false;
    };
    if output_meta.len() == 0 {
        return false;
    }
    let Ok(output_time) = output_meta.modified() else {
        return false;
    };
    // The output is current only when it is at least as new as every capture
    // that feeds it.
    inputs.iter().all(|input| {
        input
            .metadata()
            .and_then(|meta| meta.modified())
            .is_ok_and(|input_time| output_time >= input_time)
    })
}

/// Decodes the captures of one frame and averages them in linear light.
///
/// The decoder is a parameter so the average can be tested without files:
/// production passes [`decode::decode`]. Every capture must have the same
/// dimensions and orientation; a mismatch is an error rather than a silent
/// smear.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the average of linear samples is stored as f32, the image's own precision"
)]
fn decode_stack<F>(inputs: &[PathBuf], mut decode: F) -> Result<decode::Scan, Error>
where
    F: FnMut(&Path) -> Result<decode::Scan, Error>,
{
    let (first, rest) = inputs
        .split_first()
        .ok_or_else(|| Error::StackMismatch("empty stack".to_owned()))?;
    let scan = decode(first)?;
    if rest.is_empty() {
        return Ok(scan);
    }
    let (width, height) = (scan.linear.width, scan.linear.height);
    let mut sums: Vec<f64> = scan
        .linear
        .data
        .iter()
        .map(|value| f64::from(*value))
        .collect();
    let mut count = 1u32;
    for path in rest {
        let other = decode(path)?;
        if other.linear.width != width
            || other.linear.height != height
            || other.meta.orientation != scan.meta.orientation
        {
            return Err(Error::StackMismatch(format!(
                "{} does not match {}",
                path.display(),
                first.display()
            )));
        }
        for (sum, value) in sums.iter_mut().zip(&other.linear.data) {
            *sum += f64::from(*value);
        }
        count += 1;
    }
    let divisor = f64::from(count);
    let data: Vec<f32> = sums.iter().map(|sum| (sum / divisor) as f32).collect();
    let linear = LinearImage::new(width, height, data)
        .map_err(|err| Error::StackMismatch(err.to_string()))?;
    Ok(decode::Scan {
        linear,
        meta: scan.meta,
    })
}

/// Whether a path looks like a camera RAW we can decode.
fn is_raw(path: &Path) -> bool {
    path.extension()
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|extension| {
            RAW_EXTENSIONS
                .iter()
                .any(|known| extension.eq_ignore_ascii_case(known))
        })
}

/// Collects RAW files under `root`, recursively.
fn collect_inputs(root: &Path, found: &mut Vec<PathBuf>) -> io::Result<()> {
    for entry in fs::read_dir(root)? {
        let path = entry?.path();
        if path.is_dir() {
            collect_inputs(&path, found)?;
        } else if is_raw(&path) {
            found.push(path);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let mut path = std::env::temp_dir();
        path.push(format!("grainbase-driver-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        path
    }

    #[test]
    fn output_mirrors_the_input_tree() {
        let root = Path::new("/scans");
        let out = Path::new("/out");

        assert_eq!(
            output_path_for(root, out, Path::new("/scans/roll1/DSC01.arw")),
            Some(PathBuf::from("/out/roll1/DSC01.png"))
        );
        assert_eq!(
            output_path_for(root, out, Path::new("/scans/DSC02.ARW")),
            Some(PathBuf::from("/out/DSC02.png"))
        );
    }

    #[test]
    fn a_file_outside_the_input_root_has_no_output() {
        assert_eq!(
            output_path_for(
                Path::new("/scans"),
                Path::new("/out"),
                Path::new("/other/a.arw")
            ),
            None
        );
    }

    #[test]
    fn raw_extensions_are_matched_case_insensitively() {
        assert!(is_raw(Path::new("a.arw")));
        assert!(is_raw(Path::new("a.ARW")));
        assert!(is_raw(Path::new("a.DNG")));
        assert!(!is_raw(Path::new("a.png")));
        assert!(!is_raw(Path::new("a.txt")));
        assert!(!is_raw(Path::new("noextension")));
    }

    #[test]
    fn a_missing_output_is_never_up_to_date() {
        let dir = temp_dir("missing-output");
        let input = dir.join("a.arw");
        fs::write(&input, b"x").expect("write input");

        assert!(!is_up_to_date(
            std::slice::from_ref(&input),
            &dir.join("a.png")
        ));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_empty_output_is_not_up_to_date() {
        let dir = temp_dir("empty-output");
        let input = dir.join("a.arw");
        let output = dir.join("a.png");
        fs::write(&input, b"x").expect("write input");
        fs::write(&output, b"").expect("write output");

        assert!(
            !is_up_to_date(std::slice::from_ref(&input), &output),
            "a truncated output is not a result"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_output_at_least_as_new_as_its_input_is_up_to_date() {
        let dir = temp_dir("fresh-output");
        let input = dir.join("a.arw");
        let output = dir.join("a.png");
        fs::write(&input, b"x").expect("write input");
        fs::write(&output, b"result").expect("write output");

        assert!(is_up_to_date(std::slice::from_ref(&input), &output));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_folder_with_no_raws_converts_nothing() {
        let dir = temp_dir("no-raws");
        fs::write(dir.join("readme.txt"), b"nothing here").expect("write");

        let report = run(&Job {
            input: dir.clone(),
            output: dir.join("out"),
            mode: FilmMode::ColorNegative,
            settings: Settings::default(),
            crop: true,
            flips: Flips::default(),
            overlay: false,
            meter: false,
            base_sample: None,
            film_base: None,
            slide_normalize: false,
            flat: None,
            autograde: false,
            max_dimension: 0,
            stack: 1,
        });

        assert!(report.outcomes.is_empty(), "got {:?}", report.outcomes);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn nested_raws_are_found() {
        let dir = temp_dir("nested");
        let nested = dir.join("roll1/inner");
        fs::create_dir_all(&nested).expect("create nested");
        fs::write(nested.join("a.arw"), b"x").expect("write");

        let mut found = Vec::new();
        collect_inputs(&dir, &mut found).expect("walk");

        assert_eq!(found, vec![nested.join("a.arw")]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_missing_input_folder_is_reported_not_panicked() {
        let report = run(&Job {
            input: PathBuf::from("/nonexistent/grainbase-roll"),
            output: PathBuf::from("/tmp/grainbase-out"),
            mode: FilmMode::ColorNegative,
            settings: Settings::default(),
            crop: true,
            flips: Flips::default(),
            overlay: false,
            meter: false,
            base_sample: None,
            film_base: None,
            slide_normalize: false,
            flat: None,
            autograde: false,
            max_dimension: 0,
            stack: 1,
        });

        assert_eq!(report.failures().len(), 1);
        assert_eq!(report.converted(), 0);
    }

    #[test]
    fn a_hand_supplied_base_disables_the_pooled_estimate() {
        // The failure this guards: the pool ran before the manual value was
        // consulted, so on a multi-frame folder the automatic base overrode
        // --film-base even though the field documents the manual value as
        // authoritative. Two inputs, so a pool *would* be attempted.
        let inputs = [PathBuf::from("/roll/a.arw"), PathBuf::from("/roll/b.arw")];
        let job = Job {
            input: PathBuf::from("/roll"),
            output: PathBuf::from("/out"),
            mode: FilmMode::ColorNegative,
            settings: Settings::default(),
            crop: false,
            flips: Flips::default(),
            overlay: false,
            meter: false,
            base_sample: None,
            film_base: Some([0.8, 0.5, 0.3]),
            slide_normalize: false,
            flat: None,
            autograde: false,
            max_dimension: 0,
            stack: 1,
        };

        let calibration = roll_calibration(&job, &inputs);
        assert_eq!(
            calibration.base, None,
            "a manual base must not be overridden by the pool"
        );
    }

    #[test]
    fn a_small_cast_is_measured_against_the_neutral_axis() {
        // A frame a touch warm: red lower density, blue higher. The axis is zero
        // (a neutral profile), so the correction is the deviation itself.
        let base = FilmBase {
            transmittance: [1.0; 3],
        };
        let density = [0.50f32, 0.52, 0.54];
        let value: Vec<f32> = (0..128 * 128)
            .flat_map(|_| density.map(|d| 10f32.powf(-d)))
            .collect();
        let image = LinearImage::new(128, 128, value).expect("well-formed");
        let cast = cast_correction(
            &image,
            &base,
            [0.0, 0.0, 1.0, 1.0],
            pipeline::IDENTITY,
            [0.0; 3],
        )
        .expect("blocks");
        assert!((cast[0] + 0.02).abs() < 1e-3, "got {cast:?}");
        assert!(cast[1].abs() < 1e-3, "got {cast:?}");
        assert!((cast[2] - 0.02).abs() < 1e-3, "got {cast:?}");
    }

    #[test]
    fn a_strong_colour_is_not_neutralised() {
        // A genuinely one-colour frame: the deviation is far past the ramp, so
        // the correction is zero rather than washing the scene to gray.
        let base = FilmBase {
            transmittance: [1.0; 3],
        };
        let density = [0.2f32, 0.5, 1.4];
        let value: Vec<f32> = (0..128 * 128)
            .flat_map(|_| density.map(|d| 10f32.powf(-d)))
            .collect();
        let image = LinearImage::new(128, 128, value).expect("well-formed");
        let cast = cast_correction(
            &image,
            &base,
            [0.0, 0.0, 1.0, 1.0],
            pipeline::IDENTITY,
            [0.0; 3],
        )
        .expect("blocks");
        assert!(cast.iter().all(|value| value.abs() < 1e-6), "got {cast:?}");
    }

    #[test]
    fn a_stack_averages_its_captures_in_linear_light() {
        let meta = decode::ScanMeta {
            make: "test".to_owned(),
            model: "test".to_owned(),
            orientation: Some(1),
        };
        let frame = |value: f32| decode::Scan {
            linear: LinearImage::new(1, 1, vec![value; 3]).expect("well-formed"),
            meta: meta.clone(),
        };
        let mut scans = vec![frame(0.2), frame(0.4)];
        let paths = [PathBuf::from("a.arw"), PathBuf::from("b.arw")];
        let scan = decode_stack(&paths, |_| Ok(scans.remove(0))).expect("averages");
        assert!(
            (scan.linear.data[0] - 0.3).abs() < 1e-6,
            "got {:?}",
            scan.linear.data
        );
    }

    #[test]
    fn a_stack_of_mismatched_captures_is_refused() {
        let meta = decode::ScanMeta {
            make: "test".to_owned(),
            model: "test".to_owned(),
            orientation: Some(1),
        };
        let mut scans = vec![
            decode::Scan {
                linear: LinearImage::new(1, 1, vec![0.5; 3]).expect("well-formed"),
                meta: meta.clone(),
            },
            decode::Scan {
                linear: LinearImage::new(2, 1, vec![0.5; 6]).expect("well-formed"),
                meta,
            },
        ];
        let paths = [PathBuf::from("a.arw"), PathBuf::from("b.arw")];
        assert!(matches!(
            decode_stack(&paths, |_| Ok(scans.remove(0))),
            Err(Error::StackMismatch(_))
        ));
    }

    #[test]
    fn a_stack_is_current_only_when_the_output_is_newer_than_every_capture() {
        let dir = temp_dir("stack-fresh");
        let first = dir.join("a.arw");
        let second = dir.join("b.arw");
        let output = dir.join("a.png");
        fs::write(&first, b"x").expect("write");
        fs::write(&second, b"x").expect("write");
        fs::write(&output, b"result").expect("write output");
        assert!(is_up_to_date(&[first.clone(), second.clone()], &output));

        // A newer capture than the output is not converted yet.
        std::thread::sleep(std::time::Duration::from_millis(10));
        fs::write(&second, b"y").expect("rewrite");
        assert!(!is_up_to_date(&[first, second], &output));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn base_is_needed_for_color_negative_and_black_and_white() {
        assert!(needs_measured_base(FilmMode::ColorNegative, false));
        assert!(needs_measured_base(FilmMode::BlackAndWhite, false));
    }

    #[test]
    fn base_is_needed_for_slide_only_when_normalizing() {
        assert!(!needs_measured_base(FilmMode::Slide, false));
        assert!(needs_measured_base(FilmMode::Slide, true));
    }
}
