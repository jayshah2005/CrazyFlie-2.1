# Sensitivity of the stability grades to the tilt-rms line

The locked rule (12-01) calls a flight clean below 6 deg tilt rms. Here only that line moves to 6.5 and 7 deg. The rest of the
rule is unchanged: clean also needs < 1% of the time above 20 deg; unstable = rms > 12, > 10% above 20 deg, any tilt > 45 deg,
or a crash. Counts are clean / unsteady / unstable (crashes included in unstable), recomputed from the logs.
**6 deg is the main result. 6.5 and 7 deg were chosen after seeing the data.**

## Official flights
| Method | Round | 6 deg (locked) | 6.5 deg | 7 deg | Moves to clean (tilt rms) |
|---|---|---|---|---|---|
| OS-NMF-PGA | 1 | 11 / 0 / 0 | 11 / 0 / 0 | 11 / 0 / 0 | - |
| Sum | 1 | 9 / 1 / 1 | 9 / 1 / 1 | 9 / 1 / 1 | - |
| SVD-PGA | 1 | 3 / 5 / 3 | 3 / 5 / 3 | 3 / 5 / 3 | - |
| Aligned-MTL | 1 | 1 / 3 / 7 | 2 / 2 / 7 | 2 / 2 / 7 | clover (6.4) |
| PCGrad | 1 | 0 / 5 / 6 | 0 / 5 / 6 | 0 / 5 / 6 | - |
| Variant E | 1 | 4 / 4 / 3 | 4 / 4 / 3 | 5 / 3 / 3 | spiro (6.8) |
| DualProj | 1 | 0 / 0 / 11 | 0 / 0 / 11 | 0 / 0 / 11 | - |
| CAGrad | 1 | 0 / 6 / 5 | 0 / 6 / 5 | 0 / 6 / 5 | - |
| UPGrad | 1 | 0 / 0 / 11 | 0 / 0 / 11 | 0 / 0 / 11 | - |
| OS-NMF-PGA | 2 | 10 / 1 / 0 | 10 / 1 / 0 | 10 / 1 / 0 | - |
| Sum | 2 | 6 / 4 / 1 | 6 / 4 / 1 | 6 / 4 / 1 | - |
| SVD-PGA | 2 | 5 / 4 / 2 | 5 / 4 / 2 | 5 / 4 / 2 | - |
| Aligned-MTL | 2 | 0 / 7 / 4 | 1 / 6 / 4 | 1 / 6 / 4 | cardioid (6.2) |
| Variant E | 2 | 2 / 4 / 5 | 2 / 4 / 5 | 4 / 2 / 5 | spiral (6.9), spiro (6.9) |
| PCGrad | 2 | 1 / 9 / 1 | 2 / 8 / 1 | 2 / 8 / 1 | clover (6.4) |
| CAGrad | 2 | 3 / 8 / 0 | 3 / 8 / 0 | 3 / 8 / 0 | - |
| DualProj | 2 | 0 / 0 / 11 | 0 / 0 / 11 | 0 / 0 / 11 | - |
| UPGrad | 2 | 1 / 0 / 10 | 1 / 0 / 10 | 1 / 0 / 10 | - |
| OS-NMF-PGA | 3 | 9 / 2 / 0 | 10 / 1 / 0 | 10 / 1 / 0 | lissa32 (6.1) |
| Sum | 3 | 7 / 3 / 1 | 7 / 3 / 1 | 7 / 3 / 1 | - |
| SVD-PGA | 3 | 7 / 2 / 2 | 8 / 1 / 2 | 8 / 1 / 2 | spiro (6.3) |
| Aligned-MTL | 3 | 3 / 6 / 2 | 4 / 5 / 2 | 6 / 3 / 2 | cardioid (6.6), spiro (6.3), vsine (6.7) |
| Variant E (10 flights) | 3 | 4 / 2 / 4 | 5 / 1 / 4 | 6 / 0 / 4 | spiro (6.0), vsine (6.7) |
| PCGrad | 3 | 0 / 9 / 2 | 1 / 8 / 2 | 1 / 8 / 2 | vcircle (6.4) |
| CAGrad | 3 | 0 / 9 / 2 | 0 / 9 / 2 | 0 / 9 / 2 | - |
| DualProj | 3 | 0 / 0 / 11 | 0 / 0 / 11 | 0 / 0 / 11 | - |
| UPGrad | 3 | 0 / 3 / 8 | 0 / 3 / 8 | 0 / 3 / 8 | - |

Variant E round 1 uses the trefoil re-fly (194233), as in the 12-01 results; the first trefoil (193936) was unstable.
Round 3 is the drone B set (OS-NMF, Sum, SVD-PGA, Aligned-MTL, one PCGrad flight) plus the remaining methods on drone A. Variant E has
no round 3 cardioid. The earlier drone A OS-NMF round 3 (4.9 cm without vcircle; 8 / 2 / 1) is kept in the register as `droneA-r3`.
PCGrad, CAGrad, DualProj and UPGrad flew round 2 on the replacement Lighthouse deck and the second re-estimated geometry; the other
five flew it earlier, on the old deck.

## First try of each pattern (before any re-fly)
Rounds 2 and 3, 6 deg line, crashes counted as unstable. The mean error leaves out vcircle and crashes.
| Method | Round 2 | Error (cm) | Round 3 | Error (cm) |
|---|---|---|---|---|
| OS-NMF-PGA | 6 / 4 / 1 | 5.0 | 9 / 2 / 0 (drone B) | 4.6 |
| OS-NMF-PGA, drone A round 3 | | | 4 / 5 / 2 | 5.7 |
| Sum | 7 / 3 / 1 | 5.7 | 7 / 3 / 1 | 7.3 |
| SVD-PGA | 5 / 4 / 2 | 6.5 | 7 / 2 / 2 | 7.8 |
| Aligned-MTL | 0 / 7 / 4 | 8.2 | 3 / 6 / 2 | 9.2 |
| Variant E | 2 / 5 / 4 | 8.4 | 4 / 2 / 4 (10 flights) | 7.4 |
| PCGrad | 1 / 9 / 1 | 7.9 | 0 / 9 / 2 | 7.9 |
| CAGrad | 3 / 8 / 0 | 8.0 | 0 / 9 / 2 | 8.3 |
| DualProj | 0 / 0 / 11 | 8.6 | 0 / 0 / 11 | 8.5 |
| UPGrad | 1 / 0 / 10 | 10.0 | 0 / 4 / 7 | 9.2 |

Sum's first round 2 lissa32 and UPGrad's first round 3 spiral were stopped early and are graded on the part flown.
Only OS-NMF was re-flown systematically. With first tries only, OS-NMF still has the lower error than Sum in 30 of 33 pairs
(29 of 33 with its drone A round 3), mean 1.6 cm (1.4 cm) lower. On steadiness the first-try counts over three rounds are
OS-NMF 26 / 6 / 1 (drone A round 3: 21 / 9 / 3) and Sum 23 / 7 / 3.

## Moving the unstable tilt-rms line (12 deg locked) instead; counts clean / unsteady / unstable / crash
Only these methods change; every other method keeps its counts at 12.5 and 13 deg.
| Method | Round | 12 deg (locked) | 12.5 deg | 13 deg |
|---|---|---|---|---|
| PCGrad | 1 | 0 / 5 / 6 / 0 | 0 / 6 / 5 / 0 | 0 / 6 / 5 / 0 |
| Aligned-MTL | 1 | 1 / 3 / 7 / 0 | 1 / 5 / 5 / 0 | 1 / 5 / 5 / 0 |
| DualProj | 1 | 0 / 0 / 11 / 0 | 0 / 0 / 11 / 0 | 0 / 1 / 10 / 0 |
| PCGrad | 2 | 1 / 9 / 1 / 0 | 1 / 10 / 0 / 0 | 1 / 10 / 0 / 0 |
| Aligned-MTL | 2 | 0 / 7 / 4 / 0 | 0 / 7 / 4 / 0 | 0 / 8 / 3 / 0 |
| DualProj | 3 | 0 / 0 / 10 / 1 | 0 / 0 / 10 / 1 | 0 / 1 / 9 / 1 |

## Tilt rms (deg) while the set of visible stations had not changed for at least 1 s (official flights of rounds 1 and 2, crashes left out; round 3 not computed)
| Method | Round 1, both stations | Round 2, both stations | Round 2, one station |
|---|---|---|---|
| OS-NMF-PGA | 4.0 | 3.8 | 3.1 |
| Sum | 4.1 | 3.8 | 2.8 |
| SVD-PGA | 6.9 | 5.0 | 4.2 |
| Variant E | 6.7 | 6.4 | - |
| CAGrad | 8.7 | 6.6 | 5.6 |
| PCGrad | 9.4 | 7.8 | - |
| Aligned-MTL | 8.3 | 8.2 | - |
| UPGrad | 15.8 | 13.9 | 6.0 |
| DualProj | 14.1 | 14.2 | 6.3 |

Every method is calmer with one station in view, so grades depend on reception as well as on the policy. Calm flying also keeps
the station set from changing, which biases both columns towards calm moments.
