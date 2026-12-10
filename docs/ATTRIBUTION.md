# Attribution

How grainbase uses external knowledge. The engine is original code and original
expression; where it is informed by published facts or by techniques observed in other
projects, this file records that.

The rule: **facts may be used with citation; nobody else's code, constants-of-convenience,
or undocumented numbers are used.** Every external constant carries its citation in the
doc comment where it lives; the summary lives here.

## Sources

| Source | License | What we took | How |
| --- | --- | --- | --- |
| Kodak, *Film Users' Guide and Digital Recorder Calibration and Aims* (H-387), including the Digital LAD tables | Kodak publication; used as published factual data | Status-M → printing-density relationships; reference black/white/grey printing density aims; the general fact of the Digital LAD system | Our own reading and derivation; values are cited at their point of use in `pipeline` |
| Kodak spectral dye-density publications for C-41 films (E-4050 and datasheet characteristic curves) | Kodak publication; used as published factual data | The existence and shape of the dye layers' density response; any per-layer D-max values the datasheets state | Our own reading and derivation |
| Gretag-Macbeth (later X-Rite/Calibrite) published 8-bit sRGB `ColorChecker` patch values; the sRGB transfer function (IEC 61966-2-1) | Manufacturer's published factual data; industry standard | Chart patch print targets + linearization for the calibration fitter (`pipeline/chart`) | Our own constants at the point of use, cross-checked against the Pascale survey and Poynton's `ColorChecker` page |
| Kodak Gray Scale Q-13/Q-14 (Kodak Publication No. Q-14) | Kodak publication; used as published factual data | The 20-step nominal reflection densities of the neutral wedge | Our own constants at the point of use in `pipeline/wedge` |
| Trumpy & Anderson, "From Negatives to Positives: Modeling the Photochemical Printing Process", IS&T Archiving Conference 2025 (DOI 10.2352/issn.2168-3204.2025.22.1.33) | Published paper; cited as fact and model reference | The photochemical print model's existence and its form; the H&D characteristic-curve shape (a straight middle between a soft toe and a soft shoulder) | Our own reading and derivation. A per-frame print stage was prototyped against this shape and **dropped** — see the rejected-technique note below |
| ISO 6846 / ISO-R photographic paper grade (the `R = 100·range/gamma` relation) | Published standard | The straight-line gamma as the negative's density range over the paper's exposure range | Recorded as the relation a print stage would use; nothing ships from it yet |
| Cineon digital film documentation (printing-density encoding: PD = 0.002·CV) | Industry-published specification | The printing-density scale convention | Our own implementation |
| NegPy (marcinz606) | GPL-3.0 | Observed as technique only, re-implemented in our own code: the density-domain preprocessing shape; row-normalized crosstalk blended with identity, and a pull toward identity in the chart fit; per-frame luma-tied percentile bounds (two clips, one shared reach); the same-pixel lowest-chroma dense-end reference; the per-frame print-exposure idea (Print Density, a key metered against the calibration frame); and chroma-only denoise after the print (Fuji US 5,739,922). Documented model constants are cited where used (anchor pull 0.2, shift bound 0.12 logD), not copied as code. The normalized-print variant built along these lines was measured to break the chart and is not shipped; the chroma-gated reference is in the library but not exposed |
| Kodak, *Printing from Color Negatives* (H-61) and *Set-Up an Electronic Color Analyzer and Printing Control* (H-61) | Kodak publication; used as published factual data | The printer-point method: a frame is metered from its **integral** (large-area) density against a reference, and the difference is the printer point. The analyzer is a visual matching instrument; the numeric anchor is the LAD patch | Our own reading; our own arithmetic |
| Kodak, *LAD for KODAK Color Negative Film* (H-61a) | Kodak publication; used as published factual data | The published LAD aims for a **camera** color negative: 0.80 R / 1.20 G / 1.60 B Status-M above base for a correctly exposed 16% `Munsell` N4.5 patch. Recorded as `pipeline::meter::LAD_CAMERA_NEGATIVE` | Cited as published. **Measured and not applied to scan density**: a camera is not a densitometer, and the scan's base-relative density sits on an unknown rig scale relative to Status-M. Kept as the reference a fitted profile works against |
| US 3,653,759 and US 4,159,174 (photofinishing exposure/color control) | Published patents | The *subject-failure* discipline: correction strength is coupled to the detected channel imbalance — full correction for a balanced negative, reduced or zero for a scene that is genuinely one color. The response is gated, not the measurement area | Our own reading; our own confidence weighting in `pipeline/meter.rs` |
| RapidRAW (CyberTimon) | AGPL-3.0 | Observed as technique only: percentile auto-bounds exist in the wild and how they behave on thin scans | Deliberately **not** implemented: content-derived white points compensate for exposure, which grainbase rejects. Nothing taken |
| darktable, `negadoctor` | GPL | Observed as technique only: per-channel density ceilings are a documented print-mapping idea; scanner-default concepts | No code or constants taken. Numbers come from Kodak documents, not from negadoctor sources |
| Filmomat, FilmLab, Negative Lab Pro | Proprietary | Behavior-level observations only (what their hosted tiers claim) | Nothing taken |
| VueScan (Hamrick) | Proprietary | Behavior-level observation only: the documented order of scan-to-positive processing (whole-image base estimate → per-line correction → linear black/white points → last-step color correction and gamma); positive film is opened as captured, with optional normalization | Nothing taken. Numbers and code are ours; the pipeline's sequencing follows the documented flow |
| Negative Lab Pro (marcinz606/nate) | Proprietary | Behavior-level observations only: border-sampling once per roll and syncing it; black/white clipping against the negative; two-rectangle discipline (output crop vs analysis region) | Nothing taken |
| SilverFast (Hamrick/LaserSoft) NegaFix, IFF+ engine | Proprietary | Observed as technique only: frame search is content-independent and tolerant of non-nominal film width; the analysis/crop boundary must contain nothing but exposed image | Nothing taken |
| Fuji Photo Film, "Film scanning method and apparatus" (US 5,739,922) | Published patent | The chroma-denoise mechanism: a Gaussian split on CIELAB a*/b*, with the detail band kept where the low band has a colour edge; L is untouched | Our own implementation in `pipeline::chroma_denoise`; the delivered strength is tuned by measurement on this capture, not taken from the patent |
| Fuji Film, "Film scanning method and apparatus" (US5579132A) | Published patent | The mask-neutralization→density→crosstalk→exposure sequence as the established reading order for color negatives; leader-reference calibration precedent | Our own reading; our own arithmetic, distinct from theirs |
| Kodak electronic color analyzers (LAD/LID, H-61 suite) | Kodak publication; used as published factual data | The gray-track discipline: a standard reference patches the analyzer; per-frame gains aim at equal readings | Our own reading |

## Rejected techniques

- **Per-frame print stage (unclamped stretch + H&D curve + per-frame cast).** Built
  and measured against the maintainer's four fixtures, with `fixtures/processed/`
  (NegPy's render) as the target. Every variant rendered *worse* than the fixed
  LAD-anchored cone: the frame's own dense end lands about half the cone's, so a
  full per-frame stretch lifts the whole frame, and the per-frame cast reference
  cannot tell a film cast from a scene that is genuinely one colour (on a dark
  frame the lowest-chroma blocks are the frame's own tinted shadows, so
  neutralising them washes the frame). Dropped; the fixed cone stays the generic
  default and the cast belongs to a fitted profile, where the maintainer's
  measured values live.
- **LAD aims applied to scan density.** The H-61a camera-negative aims
  (0.80/1.20/1.60 Status-M) do not transfer: a camera is not a densitometer, and a
  neutral scene integrates *flat* in base-relative scan density because the base
  division already removed the aims' per-channel shape. Measured worse as ceilings
  on three of four fixtures, and as a meter target it refused three of four
  frames. Kept only as the reference a fitted profile is anchored to.
- **Independent per-channel percentile bounds as a per-frame grade.** Measured
  2026-12-07: each channel stretched by its own 5–95% textured-cell bounds tinted
  the neutral ramp and, when the scene's blue range ran past the print's, crushed
  the chart's blue (chart chromatic MAE 29 vs 17.5). The reference's shared luma
  reach is what keeps a gray scale neutral; independent bounds are not.
- **A normalized print without the chroma-gated dense reference.** Fitting and
  rendering in per-frame normalized coordinates, with the dense end taken from a
  per-channel percentile, still crushed blue: the frame's blue-absorbing shadows
  set blue's dense reference (2.81 logD against a chart white of 1.43), so the
  chart's blue white mapped to mid-grey. The same-pixel low-chroma dense set is
  load-bearing, not an optimization; the port is in the library but not shipped.
- **Row-normalizing the crosstalk without the identity pull.** Every row summing
  to one removes the common-mode noise gain (row sum) but forces larger
  off-diagonals, which raises the independent-noise gain (Σw²): the blue row's
  Σw² went 1.23 → 1.40 and the visible cyan got no better. Row normalization and
  a measured pull toward identity are one mechanism, not two.
- **A per-channel toe from paper black to the measured black patch.** Fixed the
  grey haze but made near-black noise a tint: red's black patch sits at the base
  so red clamped while green and blue descended, and the blue-patch sd(R−G)
  doubled (6.3 → 12.0). One shared luma toe is the correct form.
- **Auto Grade contrast on the absolute chart print.** The reference's grade
  shape (blend the textured P10–P90 range 0.4 toward a nominal 0.9 logD, cap
  1.2×) was ported and applied as a contrast factor about the frame's level.
  Measured 2026-12-09: chart chromatic 16.8 → 19.4, neutral 4.1 → 15.4, and
  2115's p1/p5/p10 collapsed to 0 because shadow densities were pushed below the
  toe. The reference's grade is part of a *normalized* print; on our absolute,
  chart-fitted curve it distorts the calibration itself. Reverted. The remaining
  shadow contrast needs a normalized print or the paper model, not a density
  stretch.
- **Density (luminance) denoise as the colour-noise fix.** It filters film grain
  along with sensor noise, and the colour is made upstream — at the unmix and the
  per-channel print slopes. Delivered chroma denoise (Lab a*/b*, L untouched) is
  the filter that matches the defect.
- **Percentile auto-bounds** (RapidRAW-style): content-derived white points
  compensate for exposure, which grainbase rejects.
- **Per-frame black point from the picture border.** Measured the unexposed
  film beside the picture and used its density as the frame's floor, to put the
  border on the curve's toe and stop the red toe amplifying border noise. It did
  stop the dots (border σ 7.6 → 2.2 of 255, and neutral) but the border is a few
  hundredths of a density *darker* than the film at the picture centre, so the
  correction darkened the whole frame (2116 mean 35.6 → 22.4 against the lab's
  30.8). The offset is illumination falloff across the scan, not exposure: a
  global floor cannot correct a spatial falloff. Needs a flat field, not a floor.
  Reverted 2026-12-07.
- **Malvar-He-Cutler demosaic in place of rawler's PPG.** Implemented from the
  published 5×5 kernels and measured against PPG on the same CFA
  (`malvar_he_cutler` harness, 2026-12-07): identical patch means to four
  decimals, and MHC's per-channel and chroma standard deviations equal or
  *higher* on every region (chart N3.5 blue-minus-green σ 0.035 → 0.049; flat
  unexposed film 0.023 → 0.031). The flat-field chroma mottle is already in the
  capture, and the visible red dots come from the red channel's compressed
  density range being amplified by the placement toe, not from the demosaic.
  Not adopted; decoding keeps rawler's pipeline.

## Maintenance

When a constant gains an external fact behind it, two places update in the same
commit: this table, and the constant's doc comment (the `measured:`/cite: style used
throughout). When a technique is rejected rather than implemented — like the percentile
bounds above — it is recorded here too: knowing what we chose against is part of how
choices are audited later.
