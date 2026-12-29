# Zen 3 timing calibration
Times 104 previously judged FP32 matmul kernels (MIT, notices in each file) on Zen 3 runners and compares them with the recorded judge ratios in `judge.csv`. Jobs that land on another processor stop early. Run the `calibrate` workflow by hand.

`field.py` times the ten listed kernels against public top-ten kernels (`field/`, unmodified, MIT, notices kept in each file; ids refer to autoprize.org submissions). Three jobs, 8 minutes each at most, started by hand only.
