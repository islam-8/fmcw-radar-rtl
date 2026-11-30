| Block | LUT | FF | DSP48E1 | RAMB36 | RAMB18 | LUTRAM (RAM32M/RAM64M) | CARRY4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| whole design (fmcw_rdp_top) | 5296 | 3342 | 64 | 48 | 2 | 72/12 | 790 |
| range stage (window + 512-pt FFT) | 2971 | 1293 | 34 | 0 | 2 | 37/12 | 414 |
| Doppler stage (mean, window, 64-pt FFT, power) | 1838 | 977 | 26 | 0 | 0 | 35/0 | 304 |
| CFAR scan engine | 507 | 1072 | 4 | 0 | 0 | 0/0 | 72 |
