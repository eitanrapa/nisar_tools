# Checking an RSLC before use

ISCE3 v0.25.16, which focused NISAR's provisional products, passes some defects of the raw data into the RSLC without
flagging them. Three checks find them in seconds; run them before an RSLC goes into an interferogram.

```python
from nisar_tools.l0b import timing_report
from nisar_tools.qa import band_offset, check_pair, check_rslc

check_rslc(rslc)["problems"]       # release, PRF, calibration delays, input-data exceptions, mask defects
check_pair(reference, secondary)   # [] when the two were focused alike
print(timing_report(rslc).summary())   # pulse timing, and a datatake start the mask leaves out
print(band_offset(rslc).summary())
```

## Pulse timing

An L0B tags every echo with its pulse's transmit time and carries the commanded pulse sequence (`PRISequence`, the
dither table). ISCE3 focuses with the tags as stored. `pulse_timing` fits the sequence to the tags and finds:

- **slips**: runs of echoes tagged with the previous (or next) pulse's time. That stretch of the image sits a pulse
  (about 3.5 m along track) early or late, and an interferogram across it gains about 3 rad of carrier phase;
- **time-scale errors**: a squeezed span of tags. ISCE3 takes the PRF from the first and last tag, so the whole
  datatake is focused with a wrong PRF, defocused and misplaced, even where its own tags are right.

`timing_report(rslc)` reads the L0Bs the RSLC names from ASF (a few MB of metadata each, with Earthdata credentials in
`~/.netrc`) and places each defect in the RSLC's zero-Doppler time. Its `verdict` is:

- `"ok"`;
- `"correctable"`: slipped spans cover parts of the frame whole, and `geocode_rslc(azimuth_shift=report)` moves them
  back;
- `"refocus"`: a wrong PRF, an inconsistent span, or the edge of a slip inside the frame, where one synthetic aperture
  mixes good and slipped echoes; nothing done to the RSLC undoes it. Use another date, or [refocus the
  L0B](refocusing.md).

The L0B's `radarTime` carries the same slips, so the record alone cannot say which side of a slip is right. The run
whose tags are latest is taken as right: every slip measured against corner reflectors put the image early.

The echoes keep a timing record of their own. While a pulse's echo is received the radar transmits later pulses, and
its calibration loops each one back into the receivers: the receive window of the transmitted polarization holds it,
several times brighter than the echo, while the other polarization's is blanked. Where it lands depends on the pulse
sequence alone, so `tx_leakage_phase` reads which phase of the commanded sequence the radar flew from the echoes,
without the tags. The L0B's sub-swath limits mark the same windows (`tx_gap_phase`, cheaper, with no echoes to read),
but they can be bookkeeping rather than a record: on one datatake they follow the sequence 44 pulses off, with no
transmission inside them. `pulse_timing` takes the phase from the echoes when it reads them (by default for local
files), and checks the tags against it, which finds two more defects:

- **relabelled tags**: tags that follow the sequence exactly, but a few pulses off the transmits, so every echo carries
  another pulse's time. The error varies from pulse to pulse with the dither, so the RSLC is defocused and only a
  refocus repairs it (`"refocus"`);
- **tags that follow nothing**: the tags fall ever further behind, and hardly one is right. Most are still the time of
  some earlier pulse, so the sequence is placed where they fall on its pulses, and every echo takes its time from it.
  On datatakes delivered again with corrected tags, this gives the corrected times to a nanosecond.

The tags place the sequence up to whole cycles of its table, about 600 m along track each, and the earliest that leaves
no tag ahead of its own pulse is taken. `PulseTiming.anchored` is False when no second of tags confirms the result,
because they are not times of pulses, or because the phase is the sub-swath limits' alone and none follow it. Read the
echoes then (`pulse_timing(l0b, echoes=True)`, about 40 MB of a remote file), and check the image's position along track
against another date.

## Datatake starts

The data window updates about every 10 s. ISCE3 v0.25.16 takes each window's valid region from its first pulse, and a
datatake's first L0B starts with a few hundred empty pulses, so the datatake's first window gets none:
`validSamplesSubSwath` marks the image fully focused only from half a synthetic aperture after the second window starts,
though the first is focused like the rest. A frame holding a datatake start can lose most of its lines to the mask, and
GSLCs and interferograms made from it drop them. On a map the false edge is a line of constant time, slanted at the
track's heading. ISCE3's development branch has fixed it.

`masked_segments` finds such windows in an L0B. `timing_report(rslc)` reads them with the pulse timing:
`masked_start` is the time the mask loses in the frame, `repair_mask` restores it in a band's valid samples, and
`geocode_rslc(azimuth_shift=report)` does so in the GSLC's mask (unless `isce3_compatible=True`). Only the mask
changes; the pixels were right.

The strip of band A at near range is different. Band B's pulse follows band A's by about 31 µs in one receive window,
both bands share a grid that starts at B's nearer range, and band A's first ~5 km of slant range hold echoes recorded
only in part. ISCE3 marks that strip correctly, and nothing recovers it.

## Band B's range

Band B of an RSLC can lie up to 21.9 m too far in slant range, by whole periods of the radar's 48 MHz clock (3.12 m
each): the same throughout each L0B it was made from, and often different between L0Bs and dates. The L0B processor
starts every band's slant-range axis where the file's earliest receive window opens, though band B's samples start
elsewhere, and ISCE3 takes the axis as it is. The receive window opens a little earlier or later every ~10 s, and the
error follows from its settings alone:

- each line's band-B samples start 35 clocks (of 240 MHz) before its window opens;
- an L0B with several windows has band B resampled onto one grid, that of the window whose opening falls furthest past
  the earliest one modulo a band-B sample (40 clocks), and its axis leaves that lag out.

So band B lies (35 - lag) clocks too far, k = 7 - lag / 5 clock periods: 7 in an L0B with a single window, 0 in most
long ones. On a pair it misplaces band B against band A, and against itself where the dates' k differ; a split-spectrum
screen then mistakes the deformation's range gradient for ionosphere (about 12 times the offset times the gradient).
`range_report` reads k from the L0Bs the RSLC names (remotely, about 50-150 MB each) and `geocode_rslc` corrects it:

```python
from nisar_tools.l0b import range_report

report = range_report(rslc)                       # band B's, by L0B; the RSLC's own L0Bs, read remotely
print(report.summary())
gslc = geocode_rslc(rslc, "data/", dem, range_shift={"B": report})
```

The correction also holds band B's measured calibration, 0.98 m against band A. Where k changes from one L0B to the
next, the image within half an aperture of the edge mixes echoes placed in two ways: band B's mask is 0 there. In
NISAR's 20 MHz modes band A's samples can be misplaced alike, by one clock period (3.1 m) at most:
`range_report(rslc, "A")` gives it, 0 in the 40 MHz modes. Radar modes the rule was not checked in are refused.

`band_offset` measures the offset on the RSLC itself, as a check or where its L0Bs cannot be read: per data window and
range bin, by cross-correlating the two bands' amplitudes in one polarization (HH where both bands have it, or
`polarization=`: granules list them in either order). `geocode_rslc(range_shift={"B": band_offset(rslc).shift})`
applies it.

The measured offset also holds the ionosphere: B, the higher band, is delayed 0.0217 m less per slant TECU, so dusk
passes (35-55 slant TECU) read about a metre below the clock-period levels. With a `tec_file`, which removes each band's
own delay, `geocode_rslc` takes that part out of the measured offset; `range_report`'s, which holds none, and any other
callable are applied as given. The amplitudes of two bands that do not overlap in frequency correlate only through the
scene's texture, so a whole frame can read between levels.
