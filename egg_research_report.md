# Replace the 10 N guess with 40 N

A fresh chicken egg squeezed slowly between two flat rigid plates breaks at about **35–57 N**, and is weakest across its width (the equator), at about **38–45 N** ([Krivanek et al. 2016](https://acta.mendelu.cz/pdfs/acu/2016/04/11.pdf)). That is the loading a Franka parallel-jaw pinch produces, so your made-up 10 N threshold is about 4× too low for a clean, broad contact. The shell is very stiff, about **134–211 N/mm**, so it squashes only about 0.2–0.3 mm before it cracks ([De Ketelaere et al. 2023](https://mdpi.com/2304-8158/12/6/1189)). Impacts are a separate risk. Dropping an egg pole-down only **8 mm** onto a hard surface cracked more than half the eggs, while side-on drops cracked fewer than 10% ([EurekAlert, MIT 2025](https://www.eurekalert.org/news-releases/1083021)). For a 60 g egg that drop is only about 5 mJ. Real robot grips that hold eggs safely are small, from 0.5 to 4 N ([Safe Grasping, arXiv 1909.06756](https://arxiv.org/pdf/1909.06756)). The simple rule: break when the force at one jaw goes above about 40 N (sampled per egg), or when an impact delivers more than about 5 mJ. Set contact stiffness near 1.5×10⁵ N/m. Each number below is marked **measured** (a sensor reading in a published test) or **inferred** (my calculation or judgment from measured numbers).

## Numbers at a glance

| Quantity | Value | Conditions | Type | Source |
|---|---|---|---|---|
| Break force, equator (width) | 38.0–45.0 N (SD 1.4–2.4) | Flat plates, 10 mm/min, 4 breeds, n = 10 each | Measured | [Krivanek 2016](https://acta.mendelu.cz/pdfs/acu/2016/04/11.pdf) |
| Break force, blunt pole | 41.6–53.4 N | Same | Measured | [Krivanek 2016](https://acta.mendelu.cz/pdfs/acu/2016/04/11.pdf) |
| Break force, sharp pole | 43.8–56.5 N | Same | Measured | [Krivanek 2016](https://acta.mendelu.cz/pdfs/acu/2016/04/11.pdf) |
| Break force, equator, by hen age | 46.9 N (30 wk) to 35.6 N (81 wk), CV 11–17% | Flat plates, 50 mm/min | Measured | [Sirri 2018](https://cris.unibo.it/retrieve/e1dcb331-398b-7715-e053-1705fe0a6cc9/PS_2018_eggshell.pdf) |
| Break force, full spread | 10–59 N (means about 35–36 N) | Hisex Brown, compression | Measured (secondary citation) | [Koprivica 2021](https://aseestant.ceon.rs/index.php/jpea/article/download/32280/19038) |
| Break force, both orientations | about 45 N | Compression, MIT 2025 | Measured | [EurekAlert](https://www.eurekalert.org/news-releases/1083021) |
| Break force, pointed probe | 26.3 N (older studies 14–30 N) | 2 mm probe on equator | Measured | [Koprivica 2021](https://aseestant.ceon.rs/index.php/jpea/article/download/32280/19038) |
| Drop height to crack | 8 mm: >50% crack pole-down, <10% side-on | Hard surface | Measured | [EurekAlert](https://www.eurekalert.org/news-releases/1083021) |
| Impact speed / energy at 8 mm | 0.40 m/s, 4.7 mJ (60 g egg) | From $v=\sqrt{2gh}$, $E=mgh$ | Inferred | — |
| Light tap that does NOT crack | about 20 N peak, 0.3 ms contact, 35 µm dent | 3 g steel ball at about 0.5 m/s | Measured | [De Ketelaere 2023](https://mdpi.com/2304-8158/12/6/1189) |
| Static shell stiffness | 134–211 N/mm | Flat plates, slope from 1 to 10 N, n = 120 | Measured | [De Ketelaere 2023](https://mdpi.com/2304-8158/12/6/1189) |
| Squash at failure | about 0.2–0.35 mm | $\delta = F/k$ = 40 N ÷ 150 N/mm | Inferred | — |
| Energy to break, slow squeeze | about 5 mJ | $\tfrac12 F\delta$ | Inferred | — |
| Safe robot grip | 0.5–4 N, no breaks | Force-controlled soft hand | Measured | [arXiv 1909.06756](https://arxiv.org/pdf/1909.06756) |
| Egg mass | 57–73 g | Several breeds/sizes | Measured | [Krivanek 2016](https://acta.mendelu.cz/pdfs/acu/2016/04/11.pdf), [DergiPark](https://dergipark.org.tr/tr/download/article-file/1675367) |
| Egg size | 57–60 × 42–46 mm, shell 0.34–0.48 mm | Same | Measured | [Krivanek 2016](https://acta.mendelu.cz/pdfs/acu/2016/04/11.pdf) |
| Static friction, single egg | rubber 0.12–0.14, PVC 0.08–0.11, steel 0.04–0.09 | Inclined plane | Measured | [DergiPark](https://dergipark.org.tr/tr/download/article-file/1675367) |
| Static friction, group of eggs | rubber 0.25–0.30 | Inclined plane | Measured | [DergiPark](https://dergipark.org.tr/tr/download/article-file/1675367) |
| Crack-start threshold (simulation benchmark) | 5.05 N per jaw (median) | Finite-element estimate, small contact patch | Model, not measured | [ManiPhysicsBench](https://arxiv.org/pdf/2610.02802) |

## Squeezing: equator weakest, contact shape matters

In every breed Krivanek tested, the egg was **strongest at the sharp end and weakest across the equator**, with the poles needing about 5–12 N more ([Krivanek 2016](https://acta.mendelu.cz/pdfs/acu/2016/04/11.pdf)). A Franka pinch across the width is the equator case, so use about 40 N as the center value. One older dataset found the long axis slightly weaker instead ([Koprivica 2021](https://aseestant.ceon.rs/index.php/jpea/article/download/32280/19038)), so the pole/equator difference is real but small. You can skip it in a first version.

Contact shape changes the answer more than direction does. A narrow 2 mm probe cracks the shell at about **14–30 N**, about half the flat-plate value ([Koprivica 2021](https://aseestant.ceon.rs/index.php/jpea/article/download/32280/19038)). If your fingertips are small or have sharp edges, use about 20–25 N. Rubber pads spread the load and should raise the break force, but no study gave a number for chicken eggs with padded loading.

Eggs also vary a lot. Older hens lay weaker eggs: equatorial strength falls from about 47 N to 36 N over the laying cycle ([Sirri 2018](https://cris.unibo.it/retrieve/e1dcb331-398b-7715-e053-1705fe0a6cc9/PS_2018_eggshell.pdf)). One flock dataset ranged from 10 to 59 N ([Koprivica 2021](https://aseestant.ceon.rs/index.php/jpea/article/download/32280/19038)). Within a single flock and test, the scatter is only about 1–2.5 N. Across real-world eggs, a standard deviation of about 6 N is a fair guess (**inferred**).

One point matters for your code. In a plate test, the measured force is the force each plate pushes with. In a two-jaw pinch, compare **one jaw's normal force** to 40 N. Do not add the two jaws together.

## Impacts: energy matters more than speed

The MIT drop study measured the same squeeze force (about 45 N) in both orientations, but side-on eggs survived drops much better. They bend more before cracking, so they absorb more energy ([EurekAlert](https://www.eurekalert.org/news-releases/1083021)). Speed alone does not predict cracking. A 3 g steel ball at about 0.5 m/s hits with about 20 N and does not crack the egg ([De Ketelaere 2023](https://mdpi.com/2304-8158/12/6/1189)), because it carries only about 0.4 mJ. A 60 g egg dropped 8 mm carries about 4.7 mJ and cracks half the time pole-down (**inferred** energy).

These numbers agree with each other. A linear spring with $k = 150$ N/mm stores $E = \tfrac12 F^2/k \approx 5$ mJ at $F = 40$ N, which is about the same as the 8 mm drop energy. Peak force for a given impact energy is about $F_{peak} = \sqrt{2kE} \approx 37$ N (**inferred**). So "about 40 N or about 5 mJ" describes one failure level, whether the load comes slowly or as an impact. Side-on impacts need more energy, but the exact figure was not available. A factor of about 2 is a guess.

Loading speed raises break force somewhat. Faster squeezing gave higher rupture force on every axis ([Trnka 2012](https://ccsenet.org/journal/index.php/jfr/article/view/19064)), but the size of the effect for chicken eggs was not available. Do not raise the threshold for fast contacts.

## Stiffness, mass, and friction for the MuJoCo model

**Stiffness.** Use about 150 N/mm, which is 1.5×10⁵ N/m (**measured** range 134–211 N/mm, [De Ketelaere 2023](https://mdpi.com/2304-8158/12/6/1189)). Use the static stiffness. Do not use the "dynamic stiffness" from acoustic tests, which is a quality index about 10× higher and not a contact stiffness ([IntechOpen review](https://www.intechopen.com/chapters/17255)). In MuJoCo, direct-mode `solref="-150000 -D"` sets the stiffness, with damping $D = 2\zeta\sqrt{k m}$. For $m = 0.06$ kg and $\zeta = 0.1$–$0.3$, $D \approx 19$–$57$ N·s/m (**inferred**). `solimp` also scales the effective stiffness. Check the result by pressing the egg in sim and plotting force against penetration: you should see about 6.7 µm per newton. With these values the contact rings at about 250 Hz, a period of about 4 ms. Use `timestep` ≤ about 0.4 ms, or contacts will be noisy (**inferred**).

**Mass and size.** Use 0.055–0.070 kg and an ellipsoid of about 58 × 44 mm ([Krivanek 2016](https://acta.mendelu.cz/pdfs/acu/2016/04/11.pdf)).

**Friction.** The single-egg values are very low: 0.12–0.14 on rubber and as low as 0.04 on steel ([DergiPark](https://dergipark.org.tr/tr/download/article-file/1675367)). Groups of eggs measured 0.25–0.30. Use μ ≈ 0.25 as the default and sweep 0.1–0.5 (**inferred**). No study measured eggshell friction on silicone or urethane pads. Friction sets the smallest grip that holds the egg: $F_{min} = mg/(2\mu)$, which is about 1.2 N at μ = 0.25 and about 2.5 N at μ = 0.12. Multiply by 1.5–2 for arm acceleration (**inferred**). This fits the 0.5–4 N grips that held real eggs without breaking ([arXiv 1909.06756](https://arxiv.org/pdf/1909.06756)). On a Franka with fin-ray fingers, smooth eggs tended to **roll or squeeze out** of the gripper rather than crush ([FORTE, arXiv 2506.18960](https://arxiv.org/html/2506.18960v3)). Model friction and shape carefully, not just the break force.

## Recommended break rule

All values in this rule are **inferred** from the measured data above.

```
per egg at reset:
    F_break ~ Normal(40, 6) N, clipped to [25, 55]
    if fingertip is narrow/sharp: F_break *= 0.6   # puncture data
    E_break = 5 mJ (pole-first contact), 10 mJ (side contact, guess)

each step, for each jaw (and the table):
    F_n = sum of normal contact forces between that body and the egg
    if F_n > F_break: egg breaks                         # slow squeeze
    at contact onset: E = 0.5 * m_egg * v_n^2            # v_n = closing normal speed
    if E > E_break: egg breaks                           # tap / drop
optional: log "crack warning" if F_n > 5 N               # ManiPhysicsBench
```

The impact check uses the closing speed at first contact rather than peak contact force. In MuJoCo, peak force during an impact depends heavily on timestep and solver settings, while the approach speed does not. For pole-down, $E = 5$ mJ corresponds to $v_n \approx 0.41$ m/s at 60 g. The optional 5 N warning comes from a finite-element model of crack start under a small contact patch ([ManiPhysicsBench](https://arxiv.org/pdf/2610.02802)). It is a conservative "hairline crack" level, not a measured break. Real eggs held at 4 N did not break.

## Conclusion

The data agree on one failure level: about 40 N, a 0.27 mm squash, and about 5 mJ. Your threshold, stiffness and impact rule can share one physical basis instead of three separate guesses. The biggest open question is contact shape. No study measured chicken-egg break force under small fingertip contacts or soft pads. That case covers most of a Franka grasp, so sweep the break force from about 20 N (narrow contact) to 45 N (broad flat pad). Also treat friction, not crush strength, as the more likely way a sim grasp will fail. A policy that learns to grip at 2–5 N stays far from breaking, so most of its failures will be slips.
