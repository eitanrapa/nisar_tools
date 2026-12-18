# Refocusing an RSLC from its L0B

Most defects of a delivered RSLC are corrected where geocoding samples it (see [Checking an RSLC before
use](checking-rslcs.md)): band B's range offset, and whole-pulse slips that cover the area of interest. Three kinds
change how the echoes were added up, and only refocusing the L0B undoes them:

- a **wrong PRF**, from a squeezed span of pulse tags anywhere in the datatake: the whole frame is defocused and
  misplaced (`timing_report(rslc).verdict == "refocus"`);
- the **edge of a slip** inside the area of interest, where one synthetic aperture mixes good and slipped echoes;
- **echo removed by RFI mitigation**, which ISCE3 v0.25.16 does to clean echo beside swath edges and gaps.

Otherwise use the RSLC, or another date. A refocused RSLC has band B where it belongs, except its 0.98 m calibration:
`run_focus` hands ISCE3 each L0B's slant-range axes moved to where the bands' samples start
(`nisar_tools.l0b.range_offset`; the findings are in `range_offsets.txt`), and names them in the output so that
`range_report` does not correct them again.

```python
from nisar_tools.focus import focus_inputs, run_focus

run = focus_inputs(rslc, "work/", window={"start_time": "2025-01-01T10:10:52", "end_time": "2025-01-01T10:10:59",
                                          "start_range": 1008e3, "end_range": 1040e3})
refocused = run_focus(run, python="/path/to/isce3-env/bin/python", polarizations=["HH"])
gslc = geocode_rslc(refocused, "data/", dem, tec_file=tec)
```

`focus_inputs` gathers what production used, from the RSLC's own metadata: the L0B(s) it names (10-90 GB each, from
ASF), its calibration files, its orbit and attitude (written from the RSLC as NISAR XML, since the processing
system's ephemeris files are not distributed), the NISAR DEM v1.2, and production's run configuration with local
paths and CPU processing. It also writes `pulse_timing.txt`, what `nisar_tools.l0b.pulse_timing` finds in each L0B.
The output is an ordinary RSLC named `NISAR_L1_OD_RSLC_...`, so it cannot pass for a product of the processing
system.

## Which ISCE3

nisar_tools does not import ISCE3. `run_focus` runs its focusing workflow, on the CPU, with the interpreter of an
environment that has it (`python=`, or the `NISAR_TOOLS_ISCE3_PYTHON` variable). Any ISCE3 with the NISAR workflows
does; v0.25.16 is the release that focused the provisional products.

ISCE3 focuses an L0B's pulse tags as stored. `focus_inputs` repairs them instead (see [Checking an RSLC before
use](checking-rslcs.md)) and writes the repaired times beside the run configuration: every echo's time from the pulse
sequence fitted to its tags, since a tag the check counts as consistent can still be microseconds off. `run_focus`
hands them to ISCE3's L0B reader as it runs, so the repair needs no patched ISCE3.

It patches in, the same way, the focusing fixes ISCE3's development branch has made since v0.25.16, each only where
the ISCE3 it runs still has the old code:

- the transmit beamforming weights of the lines before an L0B's first calibration (BYPASS) line are normalised like
  the rest, so the antenna pattern divided out of the first seconds of each L0B is right;
- sub-swath pieces that overlap by a sample are joined (under NumPy 2 the larger piece won, and a line lost most of
  its swath in `validSamplesSubSwath`);
- a data-window segment whose first pulse has no echo keeps its valid region from its first pulse with echo. A
  datatake's first L0B starts with a few hundred empty pulses, so v0.25.16 masks the first ~10 s of every datatake,
  and fails outright on an L0B with one segment.

`run_focus(repair=False)` focuses as ISCE3 does, and with v0.25.16 reproduces production, defects included: that is how
a refocus is checked against production.

Some defects of ISCE3 v0.25.16's focusing remain whichever way it is run, unfixed on its development branch too. They
matter little for HH interferometry: tone-rank RFI mitigation can zero clean echo beside swath edges and gaps, and the
calibration phase reaches HV, VH and VV conjugated.

## Costs

ISCE3's CPU backprojection is slow; production focuses on GPUs. Measured on one NISAR 40 + 5 MHz datatake (HH, with
the defaults above):

- range compression and RFI mitigation of the whole raw swath: about 5 minutes per channel for 10 s of echoes;
- backprojection, band A (40 MHz): 18 minutes per 1024 lines x 10,247 samples on a 10-core Xeon W-2150B, and 30
  minutes on a 6-core i7-8700B, about 1-1.7 x 10^-4 s per output pixel. Band B adds about a sixth of that.

A 7 s x 32 km window takes about 3.5-5.5 hours per polarization; a full frame (about 40,000 x 52,600 band-A
pixels) would take 2.5-4 days. Refocus a window around the area of interest, and only the polarizations needed
(`polarizations=["HH"]`): each polarization costs as much as the first.
