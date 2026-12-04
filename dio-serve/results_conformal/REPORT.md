# Conformal admission: replay + simulation

## Replay over committed runs (routed worker fixed by the log)

### dual-T4 matched -- 30 runs, 900 requests, ranker MAPE 117%

SLO = p50 of observed latency (1631 ms), per_run; oracle goodput 0.500

| gate | admitted | SLO miss among admitted | goodput | wrongly rejected |
|---|---:|---:|---:|---:|
| admit-all | 1.000 | 0.500 | 0.500 | 0.000 |
| absolute | 0.884 | 0.438 | 0.497 | 0.003 |
| observed-p95 | 0.297 | 0.281 | 0.213 | 0.287 |
| conformal a=0.2 | 0.546 | 0.270 | 0.387 | 0.113 |
| conformal a=0.1 | 0.523 | 0.249 | 0.381 | 0.119 |
| conformal a=0.05 | 0.520 | 0.249 | 0.376 | 0.124 |
| conformal-bound a=0.1 | 0.498 | 0.258 | 0.352 | 0.148 |

SLO = p50 of observed latency (1631 ms), chained; oracle goodput 0.500

| gate | admitted | SLO miss among admitted | goodput | wrongly rejected |
|---|---:|---:|---:|---:|
| admit-all | 1.000 | 0.500 | 0.500 | 0.000 |
| absolute | 0.884 | 0.438 | 0.497 | 0.003 |
| observed-p95 | 0.009 | 0.250 | 0.007 | 0.493 |
| conformal a=0.2 | 0.461 | 0.171 | 0.368 | 0.132 |
| conformal a=0.1 | 0.400 | 0.126 | 0.327 | 0.173 |
| conformal a=0.05 | 0.368 | 0.088 | 0.312 | 0.188 |
| conformal-bound a=0.1 | 0.290 | 0.059 | 0.243 | 0.257 |

SLO = p75 of observed latency (3086 ms), per_run; oracle goodput 0.750

| gate | admitted | SLO miss among admitted | goodput | wrongly rejected |
|---|---:|---:|---:|---:|
| admit-all | 1.000 | 0.250 | 0.750 | 0.000 |
| absolute | 1.000 | 0.250 | 0.750 | 0.000 |
| observed-p95 | 0.518 | 0.120 | 0.456 | 0.294 |
| conformal a=0.2 | 0.688 | 0.123 | 0.601 | 0.149 |
| conformal a=0.1 | 0.641 | 0.087 | 0.582 | 0.168 |
| conformal a=0.05 | 0.623 | 0.077 | 0.571 | 0.179 |
| conformal-bound a=0.1 | 0.637 | 0.089 | 0.577 | 0.173 |

SLO = p75 of observed latency (3086 ms), chained; oracle goodput 0.750

| gate | admitted | SLO miss among admitted | goodput | wrongly rejected |
|---|---:|---:|---:|---:|
| admit-all | 1.000 | 0.250 | 0.750 | 0.000 |
| absolute | 1.000 | 0.250 | 0.750 | 0.000 |
| observed-p95 | 0.020 | 0.111 | 0.018 | 0.732 |
| conformal a=0.2 | 0.789 | 0.158 | 0.664 | 0.086 |
| conformal a=0.1 | 0.649 | 0.089 | 0.583 | 0.167 |
| conformal a=0.05 | 0.580 | 0.056 | 0.539 | 0.211 |
| conformal-bound a=0.1 | 0.473 | 0.013 | 0.450 | 0.300 |

SLO = p90 of observed latency (3318 ms), per_run; oracle goodput 0.900

| gate | admitted | SLO miss among admitted | goodput | wrongly rejected |
|---|---:|---:|---:|---:|
| admit-all | 1.000 | 0.100 | 0.900 | 0.000 |
| absolute | 1.000 | 0.100 | 0.900 | 0.000 |
| observed-p95 | 0.733 | 0.067 | 0.684 | 0.216 |
| conformal a=0.2 | 0.797 | 0.067 | 0.742 | 0.158 |
| conformal a=0.1 | 0.699 | 0.044 | 0.667 | 0.233 |
| conformal a=0.05 | 0.663 | 0.039 | 0.630 | 0.270 |
| conformal-bound a=0.1 | 0.659 | 0.038 | 0.629 | 0.271 |

SLO = p90 of observed latency (3318 ms), chained; oracle goodput 0.900

| gate | admitted | SLO miss among admitted | goodput | wrongly rejected |
|---|---:|---:|---:|---:|
| admit-all | 1.000 | 0.100 | 0.900 | 0.000 |
| absolute | 1.000 | 0.100 | 0.900 | 0.000 |
| observed-p95 | 0.026 | 0.087 | 0.023 | 0.877 |
| conformal a=0.2 | 0.992 | 0.100 | 0.893 | 0.007 |
| conformal a=0.1 | 0.833 | 0.064 | 0.780 | 0.120 |
| conformal a=0.05 | 0.737 | 0.047 | 0.698 | 0.202 |
| conformal-bound a=0.1 | 0.488 | 0.005 | 0.476 | 0.424 |

### dual-T4 x2 delay -- 20 runs, 600 requests, ranker MAPE 114%

SLO = p50 of observed latency (1817 ms), per_run; oracle goodput 0.500

| gate | admitted | SLO miss among admitted | goodput | wrongly rejected |
|---|---:|---:|---:|---:|
| admit-all | 1.000 | 0.500 | 0.500 | 0.000 |
| absolute | 0.848 | 0.432 | 0.482 | 0.018 |
| observed-p95 | 0.270 | 0.420 | 0.157 | 0.343 |
| conformal a=0.2 | 0.515 | 0.267 | 0.378 | 0.122 |
| conformal a=0.1 | 0.503 | 0.261 | 0.370 | 0.130 |
| conformal a=0.05 | 0.497 | 0.262 | 0.362 | 0.138 |
| conformal-bound a=0.1 | 0.523 | 0.309 | 0.353 | 0.147 |

SLO = p50 of observed latency (1817 ms), chained; oracle goodput 0.500

| gate | admitted | SLO miss among admitted | goodput | wrongly rejected |
|---|---:|---:|---:|---:|
| admit-all | 1.000 | 0.500 | 0.500 | 0.000 |
| absolute | 0.848 | 0.432 | 0.482 | 0.018 |
| observed-p95 | 0.017 | 0.200 | 0.013 | 0.487 |
| conformal a=0.2 | 0.375 | 0.169 | 0.303 | 0.197 |
| conformal a=0.1 | 0.323 | 0.126 | 0.278 | 0.222 |
| conformal a=0.05 | 0.265 | 0.126 | 0.228 | 0.272 |
| conformal-bound a=0.1 | 0.233 | 0.129 | 0.200 | 0.300 |

SLO = p75 of observed latency (3320 ms), per_run; oracle goodput 0.750

| gate | admitted | SLO miss among admitted | goodput | wrongly rejected |
|---|---:|---:|---:|---:|
| admit-all | 1.000 | 0.250 | 0.750 | 0.000 |
| absolute | 0.950 | 0.211 | 0.750 | 0.000 |
| observed-p95 | 0.447 | 0.183 | 0.365 | 0.385 |
| conformal a=0.2 | 0.728 | 0.087 | 0.665 | 0.085 |
| conformal a=0.1 | 0.658 | 0.089 | 0.598 | 0.152 |
| conformal a=0.05 | 0.623 | 0.081 | 0.573 | 0.177 |
| conformal-bound a=0.1 | 0.698 | 0.117 | 0.617 | 0.133 |

SLO = p75 of observed latency (3320 ms), chained; oracle goodput 0.750

| gate | admitted | SLO miss among admitted | goodput | wrongly rejected |
|---|---:|---:|---:|---:|
| admit-all | 1.000 | 0.250 | 0.750 | 0.000 |
| absolute | 0.950 | 0.211 | 0.750 | 0.000 |
| observed-p95 | 0.065 | 0.077 | 0.060 | 0.690 |
| conformal a=0.2 | 0.783 | 0.096 | 0.708 | 0.042 |
| conformal a=0.1 | 0.708 | 0.064 | 0.663 | 0.087 |
| conformal a=0.05 | 0.678 | 0.049 | 0.645 | 0.105 |
| conformal-bound a=0.1 | 0.448 | 0.024 | 0.430 | 0.320 |

SLO = p90 of observed latency (6221 ms), per_run; oracle goodput 0.900

| gate | admitted | SLO miss among admitted | goodput | wrongly rejected |
|---|---:|---:|---:|---:|
| admit-all | 1.000 | 0.100 | 0.900 | 0.000 |
| absolute | 1.000 | 0.100 | 0.900 | 0.000 |
| observed-p95 | 0.655 | 0.038 | 0.630 | 0.270 |
| conformal a=0.2 | 0.793 | 0.008 | 0.787 | 0.113 |
| conformal a=0.1 | 0.718 | 0.009 | 0.712 | 0.188 |
| conformal a=0.05 | 0.670 | 0.010 | 0.663 | 0.237 |
| conformal-bound a=0.1 | 0.867 | 0.054 | 0.820 | 0.080 |

SLO = p90 of observed latency (6221 ms), chained; oracle goodput 0.900

| gate | admitted | SLO miss among admitted | goodput | wrongly rejected |
|---|---:|---:|---:|---:|
| admit-all | 1.000 | 0.100 | 0.900 | 0.000 |
| absolute | 1.000 | 0.100 | 0.900 | 0.000 |
| observed-p95 | 0.528 | 0.013 | 0.522 | 0.378 |
| conformal a=0.2 | 0.840 | 0.038 | 0.808 | 0.092 |
| conformal a=0.1 | 0.827 | 0.028 | 0.803 | 0.097 |
| conformal a=0.05 | 0.820 | 0.022 | 0.802 | 0.098 |
| conformal-bound a=0.1 | 0.690 | 0.000 | 0.690 | 0.210 |

### T4+A30 mixed length -- 15 runs, 600 requests, ranker MAPE 38%

SLO = p50 of observed latency (1825 ms), per_run; oracle goodput 0.500

| gate | admitted | SLO miss among admitted | goodput | wrongly rejected |
|---|---:|---:|---:|---:|
| admit-all | 1.000 | 0.500 | 0.500 | 0.000 |
| absolute | 0.705 | 0.326 | 0.475 | 0.025 |
| observed-p95 | 0.218 | 0.489 | 0.112 | 0.388 |
| conformal a=0.2 | 0.565 | 0.252 | 0.410 | 0.090 |
| conformal a=0.1 | 0.520 | 0.202 | 0.398 | 0.102 |
| conformal a=0.05 | 0.502 | 0.199 | 0.390 | 0.110 |
| conformal-bound a=0.1 | 0.485 | 0.167 | 0.392 | 0.108 |

SLO = p50 of observed latency (1825 ms), chained; oracle goodput 0.500

| gate | admitted | SLO miss among admitted | goodput | wrongly rejected |
|---|---:|---:|---:|---:|
| admit-all | 1.000 | 0.500 | 0.500 | 0.000 |
| absolute | 0.705 | 0.326 | 0.475 | 0.025 |
| observed-p95 | 0.013 | 0.500 | 0.007 | 0.493 |
| conformal a=0.2 | 0.503 | 0.218 | 0.373 | 0.127 |
| conformal a=0.1 | 0.453 | 0.126 | 0.375 | 0.125 |
| conformal a=0.05 | 0.402 | 0.090 | 0.343 | 0.157 |
| conformal-bound a=0.1 | 0.390 | 0.060 | 0.343 | 0.157 |

SLO = p75 of observed latency (3599 ms), per_run; oracle goodput 0.750

| gate | admitted | SLO miss among admitted | goodput | wrongly rejected |
|---|---:|---:|---:|---:|
| admit-all | 1.000 | 0.250 | 0.750 | 0.000 |
| absolute | 0.878 | 0.146 | 0.750 | 0.000 |
| observed-p95 | 0.313 | 0.170 | 0.260 | 0.490 |
| conformal a=0.2 | 0.722 | 0.058 | 0.678 | 0.072 |
| conformal a=0.1 | 0.678 | 0.055 | 0.638 | 0.112 |
| conformal a=0.05 | 0.663 | 0.046 | 0.630 | 0.120 |
| conformal-bound a=0.1 | 0.702 | 0.067 | 0.652 | 0.098 |

SLO = p75 of observed latency (3599 ms), chained; oracle goodput 0.750

| gate | admitted | SLO miss among admitted | goodput | wrongly rejected |
|---|---:|---:|---:|---:|
| admit-all | 1.000 | 0.250 | 0.750 | 0.000 |
| absolute | 0.878 | 0.146 | 0.750 | 0.000 |
| observed-p95 | 0.013 | 0.125 | 0.012 | 0.738 |
| conformal a=0.2 | 0.805 | 0.081 | 0.738 | 0.012 |
| conformal a=0.1 | 0.617 | 0.042 | 0.578 | 0.172 |
| conformal a=0.05 | 0.568 | 0.037 | 0.537 | 0.213 |
| conformal-bound a=0.1 | 0.548 | 0.016 | 0.528 | 0.222 |

SLO = p90 of observed latency (7745 ms), per_run; oracle goodput 0.900

| gate | admitted | SLO miss among admitted | goodput | wrongly rejected |
|---|---:|---:|---:|---:|
| admit-all | 1.000 | 0.100 | 0.900 | 0.000 |
| absolute | 1.000 | 0.100 | 0.900 | 0.000 |
| observed-p95 | 0.747 | 0.038 | 0.718 | 0.182 |
| conformal a=0.2 | 0.785 | 0.015 | 0.773 | 0.127 |
| conformal a=0.1 | 0.717 | 0.012 | 0.707 | 0.193 |
| conformal a=0.05 | 0.692 | 0.012 | 0.680 | 0.220 |
| conformal-bound a=0.1 | 0.878 | 0.015 | 0.865 | 0.035 |

SLO = p90 of observed latency (7745 ms), chained; oracle goodput 0.900

| gate | admitted | SLO miss among admitted | goodput | wrongly rejected |
|---|---:|---:|---:|---:|
| admit-all | 1.000 | 0.100 | 0.900 | 0.000 |
| absolute | 1.000 | 0.100 | 0.900 | 0.000 |
| observed-p95 | 0.660 | 0.010 | 0.653 | 0.247 |
| conformal a=0.2 | 0.975 | 0.077 | 0.900 | 0.000 |
| conformal a=0.1 | 0.933 | 0.043 | 0.893 | 0.007 |
| conformal a=0.05 | 0.855 | 0.021 | 0.837 | 0.063 |
| conformal-bound a=0.1 | 0.683 | 0.005 | 0.678 | 0.222 |

## Simulation (real Scheduler, virtual time; SLO 5000 ms, 20 seeds x 3000 arrivals)

### steady, 0.6 req/s

| gate | goodput | rejected | SLO miss among admitted | p95 ms |
|---|---:|---:|---:|---:|
| rank_only | 0.995 +/- 0.001 | 0.000 | 0.005 +/- 0.001 | 3707 |
| absolute | 0.994 +/- 0.001 | 0.001 | 0.005 +/- 0.001 | 3697 |
| empirical | 0.995 +/- 0.001 | 0.000 | 0.005 +/- 0.001 | 3707 |
| strict | 0.497 +/- 0.212 | 0.500 | 0.065 +/- 0.032 | 5779 |
| conformal a=0.2 | 0.994 +/- 0.001 | 0.000 | 0.005 +/- 0.001 | 3708 |
| conformal a=0.1 | 0.993 +/- 0.002 | 0.001 | 0.005 +/- 0.001 | 3701 |
| conformal a=0.05 | 0.992 +/- 0.003 | 0.003 | 0.006 +/- 0.001 | 3702 |
| conformal-bound a=0.1 | 0.854 +/- 0.016 | 0.143 | 0.003 +/- 0.001 | 3431 |

### steady, 1 req/s

| gate | goodput | rejected | SLO miss among admitted | p95 ms |
|---|---:|---:|---:|---:|
| rank_only | 0.983 +/- 0.001 | 0.000 | 0.017 +/- 0.001 | 4181 |
| absolute | 0.977 +/- 0.002 | 0.008 | 0.015 +/- 0.001 | 4113 |
| empirical | 0.983 +/- 0.001 | 0.000 | 0.017 +/- 0.001 | 4181 |
| strict | 0.164 +/- 0.123 | 0.833 | 0.090 +/- 0.042 | 6076 |
| conformal a=0.2 | 0.983 +/- 0.001 | 0.000 | 0.017 +/- 0.001 | 4181 |
| conformal a=0.1 | 0.982 +/- 0.001 | 0.001 | 0.017 +/- 0.001 | 4177 |
| conformal a=0.05 | 0.980 +/- 0.002 | 0.003 | 0.017 +/- 0.001 | 4165 |
| conformal-bound a=0.1 | 0.850 +/- 0.024 | 0.143 | 0.009 +/- 0.001 | 3809 |

### steady, 1.4 req/s

| gate | goodput | rejected | SLO miss among admitted | p95 ms |
|---|---:|---:|---:|---:|
| rank_only | 0.963 +/- 0.002 | 0.000 | 0.037 +/- 0.002 | 4716 |
| absolute | 0.949 +/- 0.004 | 0.023 | 0.028 +/- 0.002 | 4491 |
| empirical | 0.963 +/- 0.002 | 0.000 | 0.037 +/- 0.002 | 4716 |
| strict | 0.033 +/- 0.017 | 0.965 | 0.087 +/- 0.027 | 6373 |
| conformal a=0.2 | 0.962 +/- 0.002 | 0.000 | 0.037 +/- 0.002 | 4719 |
| conformal a=0.1 | 0.961 +/- 0.003 | 0.002 | 0.038 +/- 0.002 | 4722 |
| conformal a=0.05 | 0.954 +/- 0.006 | 0.011 | 0.036 +/- 0.002 | 4691 |
| conformal-bound a=0.1 | 0.794 +/- 0.017 | 0.194 | 0.016 +/- 0.001 | 4065 |

### steady, 1.8 req/s

| gate | goodput | rejected | SLO miss among admitted | p95 ms |
|---|---:|---:|---:|---:|
| rank_only | 0.934 +/- 0.003 | 0.000 | 0.066 +/- 0.003 | 5302 |
| absolute | 0.917 +/- 0.005 | 0.036 | 0.048 +/- 0.004 | 4950 |
| empirical | 0.934 +/- 0.003 | 0.000 | 0.066 +/- 0.003 | 5302 |
| strict | 0.018 +/- 0.010 | 0.981 | 0.101 +/- 0.022 | 6415 |
| conformal a=0.2 | 0.935 +/- 0.003 | 0.001 | 0.065 +/- 0.003 | 5287 |
| conformal a=0.1 | 0.931 +/- 0.004 | 0.005 | 0.064 +/- 0.003 | 5292 |
| conformal a=0.05 | 0.872 +/- 0.014 | 0.084 | 0.048 +/- 0.001 | 4949 |
| conformal-bound a=0.1 | 0.730 +/- 0.017 | 0.254 | 0.022 +/- 0.001 | 4253 |

### steady, 2.4 req/s

| gate | goodput | rejected | SLO miss among admitted | p95 ms |
|---|---:|---:|---:|---:|
| rank_only | 0.880 +/- 0.005 | 0.000 | 0.120 +/- 0.005 | 6385 |
| absolute | 0.855 +/- 0.009 | 0.076 | 0.075 +/- 0.004 | 5513 |
| empirical | 0.880 +/- 0.005 | 0.000 | 0.120 +/- 0.005 | 6385 |
| strict | 0.012 +/- 0.003 | 0.986 | 0.121 +/- 0.021 | 7125 |
| conformal a=0.2 | 0.874 +/- 0.012 | 0.006 | 0.120 +/- 0.005 | 6380 |
| conformal a=0.1 | 0.815 +/- 0.026 | 0.097 | 0.097 +/- 0.002 | 6010 |
| conformal a=0.05 | 0.728 +/- 0.027 | 0.233 | 0.051 +/- 0.001 | 5019 |
| conformal-bound a=0.1 | 0.632 +/- 0.025 | 0.346 | 0.033 +/- 0.002 | 4573 |

### throttle, 0.6 req/s

| gate | goodput | rejected | SLO miss among admitted | p95 ms |
|---|---:|---:|---:|---:|
| rank_only | 0.897 +/- 0.002 | 0.000 | 0.103 +/- 0.002 | 8322 |
| absolute | 0.838 +/- 0.003 | 0.121 | 0.047 +/- 0.002 | 4893 |
| empirical | 0.897 +/- 0.002 | 0.000 | 0.103 +/- 0.002 | 8322 |
| strict | 0.184 +/- 0.074 | 0.813 | 0.067 +/- 0.031 | 5819 |
| conformal a=0.2 | 0.847 +/- 0.004 | 0.100 | 0.059 +/- 0.001 | 5386 |
| conformal a=0.1 | 0.813 +/- 0.007 | 0.163 | 0.029 +/- 0.001 | 4337 |
| conformal a=0.05 | 0.770 +/- 0.011 | 0.216 | 0.016 +/- 0.001 | 4035 |
| conformal-bound a=0.1 | 0.656 +/- 0.014 | 0.338 | 0.008 +/- 0.001 | 3697 |

### throttle, 1 req/s

| gate | goodput | rejected | SLO miss among admitted | p95 ms |
|---|---:|---:|---:|---:|
| rank_only | 0.871 +/- 0.003 | 0.000 | 0.129 +/- 0.003 | 9482 |
| absolute | 0.819 +/- 0.004 | 0.135 | 0.053 +/- 0.002 | 5071 |
| empirical | 0.871 +/- 0.003 | 0.000 | 0.129 +/- 0.003 | 9482 |
| strict | 0.104 +/- 0.059 | 0.893 | 0.091 +/- 0.042 | 6066 |
| conformal a=0.2 | 0.822 +/- 0.005 | 0.120 | 0.066 +/- 0.001 | 5531 |
| conformal a=0.1 | 0.790 +/- 0.007 | 0.178 | 0.038 +/- 0.002 | 4664 |
| conformal a=0.05 | 0.700 +/- 0.042 | 0.278 | 0.030 +/- 0.003 | 4486 |
| conformal-bound a=0.1 | 0.648 +/- 0.022 | 0.342 | 0.014 +/- 0.002 | 3973 |

### throttle, 1.4 req/s

| gate | goodput | rejected | SLO miss among admitted | p95 ms |
|---|---:|---:|---:|---:|
| rank_only | 0.835 +/- 0.005 | 0.000 | 0.165 +/- 0.005 | 11426 |
| absolute | 0.797 +/- 0.004 | 0.148 | 0.064 +/- 0.003 | 5388 |
| empirical | 0.835 +/- 0.005 | 0.000 | 0.165 +/- 0.005 | 11426 |
| strict | 0.033 +/- 0.017 | 0.965 | 0.087 +/- 0.027 | 6373 |
| conformal a=0.2 | 0.789 +/- 0.020 | 0.140 | 0.082 +/- 0.005 | 5961 |
| conformal a=0.1 | 0.746 +/- 0.030 | 0.210 | 0.056 +/- 0.004 | 5160 |
| conformal a=0.05 | 0.656 +/- 0.048 | 0.314 | 0.043 +/- 0.002 | 4887 |
| conformal-bound a=0.1 | 0.598 +/- 0.027 | 0.389 | 0.020 +/- 0.002 | 4247 |

### throttle, 1.8 req/s

| gate | goodput | rejected | SLO miss among admitted | p95 ms |
|---|---:|---:|---:|---:|
| rank_only | 0.783 +/- 0.006 | 0.000 | 0.217 +/- 0.006 | 14352 |
| absolute | 0.771 +/- 0.005 | 0.163 | 0.080 +/- 0.004 | 5659 |
| empirical | 0.783 +/- 0.006 | 0.000 | 0.217 +/- 0.006 | 14352 |
| strict | 0.018 +/- 0.010 | 0.981 | 0.101 +/- 0.022 | 6415 |
| conformal a=0.2 | 0.718 +/- 0.032 | 0.199 | 0.104 +/- 0.007 | 6553 |
| conformal a=0.1 | 0.691 +/- 0.036 | 0.251 | 0.077 +/- 0.003 | 5661 |
| conformal a=0.05 | 0.632 +/- 0.038 | 0.334 | 0.049 +/- 0.001 | 5034 |
| conformal-bound a=0.1 | 0.586 +/- 0.021 | 0.397 | 0.026 +/- 0.002 | 4398 |

### throttle, 2.4 req/s

| gate | goodput | rejected | SLO miss among admitted | p95 ms |
|---|---:|---:|---:|---:|
| rank_only | 0.671 +/- 0.010 | 0.000 | 0.329 +/- 0.010 | 23636 |
| absolute | 0.720 +/- 0.005 | 0.201 | 0.099 +/- 0.004 | 6019 |
| empirical | 0.671 +/- 0.010 | 0.000 | 0.329 +/- 0.010 | 23636 |
| strict | 0.012 +/- 0.003 | 0.986 | 0.121 +/- 0.021 | 7125 |
| conformal a=0.2 | 0.630 +/- 0.035 | 0.260 | 0.147 +/- 0.006 | 7490 |
| conformal a=0.1 | 0.608 +/- 0.033 | 0.324 | 0.099 +/- 0.002 | 6180 |
| conformal a=0.05 | 0.568 +/- 0.029 | 0.401 | 0.051 +/- 0.001 | 5106 |
| conformal-bound a=0.1 | 0.521 +/- 0.023 | 0.459 | 0.036 +/- 0.003 | 4712 |

### Sensitivity (throttle, 1.4 req/s, alpha=0.1)

| setting | goodput | rejected | SLO miss among admitted | probes |
|---|---:|---:|---:|---:|
| gamma=0.05 | 0.781 | 0.169 | 0.060 | 0.000 |
| gamma=0.1 | 0.778 | 0.176 | 0.055 | 0.001 |
| gamma=0.2 | 0.746 | 0.210 | 0.056 | 0.002 |
| gamma=0.4 | 0.649 | 0.311 | 0.056 | 0.014 |
| probe_every=0 | 0.743 | 0.214 | 0.055 | 0.000 |
| probe_every=5 | 0.763 | 0.190 | 0.055 | 0.011 |
| probe_every=10 | 0.746 | 0.210 | 0.056 | 0.002 |
| probe_every=20 | 0.742 | 0.215 | 0.055 | 0.000 |
| probe_every=50 | 0.743 | 0.214 | 0.055 | 0.000 |
