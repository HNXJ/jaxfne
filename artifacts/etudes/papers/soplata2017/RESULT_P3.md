# Replication Result: Soplata et al. (2017)

- **Receipt:** `results/soplata2017_receipts.json` (`706.9 s` GPU, `N_TC=50, N_RE=50`, `dt=0.01 ms`).
- **Fig. 2 & Fig. 6 (`spm=1..8`):** Baseline (`spm=1`) is silent depolarized (`alpha_power = 1.23e-4 mV^2`); propofol (`spm=2..3`) induces sustained alpha (`10.4 -> 11.2 Hz`, `187.8–195.6 mV^2`), then slows monotonically for `spm=4..8` (`10.6 -> 9.8 -> 8.6 -> 7.8 -> 7.0 Hz`), closely matching published `[7, 11, 12, 11, 9, 8, 7.5, 7.0] Hz`.
- **Fig. 3–4 (`9 x 11` `(gH, Iapp)` planes):** `spm=1` has `0/99` sustained alpha points; `spm=2` emerges at `14/99` (`max gH = 0.0071`); `spm=3` expands to `23/99` (`max gH = 0.0266 mS/cm^2`, matching the published `~0.024` upper bound).
- **Fig. 5 (`Iapp=0.1`):** Baseline (`spm=1`) remains low-power (`16.84 mV^2` late) while propofol (`spm=3`) sustains strong oscillation (`127.22 mV^2`).
- **Fig. 7–8 (`11 s` triple-switch PAC):** During trough-max (`1–6 s`, `spm=2`), DOWN-state alpha amplitude (`8.07 mV`) exceeds UP-state (`3.83 mV`, `2.11x`, `MI=0.1069`); during peak-max (`6–11 s`, `spm=3`), UP-state alpha (`20.58 mV`) exceeds DOWN-state (`3.19 mV`, `6.45x`, `MI=0.1397`).
- **Figures:** `results/fig_soplata_fig2_6.pdf`, `results/fig_soplata_planes.pdf`, `results/fig_soplata_pac_fig7_8.pdf`.
