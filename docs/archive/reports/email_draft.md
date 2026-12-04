**Subject:** Weekly report — UTBM testbed and a first MARL experiment

Dear Professor Mahjoub and Yazan,

Please find attached this week's report. The short version:

1. **Literature.** I read the recent AV–cyclist and safe-MARL batch and kept the ten papers that shape the experiment. The gap I see is not another behaviour model; it is a learned controller evaluated on a real signalised network against a calibrated IDM baseline.
2. **Testbed.** I cropped the two western signalised intersections next to UTBM (400 m, 86 edges, 1.68 km of cycleway, a 57.8 m connector). The calibrated IDM baseline has 0 collisions in 300 runs, but at Hard the AV–cyclist minimum TTC is only 1.22 s and 4.6% of co-active time is below 3 s.
3. **Experiment.** I propose to train a shared IPPO/MAPPO policy on this site and test whether it can enlarge the cyclist margin without losing arterial throughput. The design, metrics, and risks are in Section 3.

I would be grateful for your comments on the five questions at the end, especially the scope (two intersections vs the full loop) and the primary metric.

Best regards,
Zhuangzhi
