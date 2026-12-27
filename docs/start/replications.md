# Replications

Published models rerun with jaxfne. Each paper has a page on the
[replication dashboard](https://hnxj.github.io/jaxfne/dashboard/) with its question, preregistration, criteria,
verdicts, figures, and exported notebooks on the dashboard's Notebooks tab. Stages P0–P7 run from selection to insight; a replication counts
as done with jaxfne only when it runs through the library (P6).

[Open the replication dashboard](https://hnxj.github.io/jaxfne/dashboard/)

Main lesson is what the paper itself says its model shows. State says how far checks that could
have failed show it. It takes one of five values: shown, shown with conditions (the departures from the
paper are listed on its page), partly shown, or one of the two states that fall short (not shown and
not tested). Strict result is the verdict
from the signed criteria, unchanged. Replica is the share of the paper's result panels reproduced, out of 100
(pass 1, partial 0.5, fail or not run 0).

Each result panel also has a state beside its strict result (the verdict under the written criteria,
without any adjustment): conditional pass, recovery pass (minimal or considerable adjustment), recovery
open (a free paper and public code of the panel's model are recorded and no working recovery exists yet),
missing, or the strict result itself; a failed panel reads fail when no such record is listed here, though
the paper may still be open. The dashboard explains them; the replica score counts only the strict result.

## Promoted and verified replications

Replications whose strict class is reproduced (including conditional) or whose main lesson is shown (including with conditions).

| Paper | Main lesson | State | Conditions | Strict result |
|---|---|---|---|---|
| [Brunel 2000, Fig. 8 (SR, SI fast, AI and SI slow states of a sparse LIF network)](https://hnxj.github.io/jaxfne/dashboard/#model/brunel2000)<br>Brunel, J Comput Neurosci 2000 | A sparse random network of identical leaky integrate-and-fire cells has distinct collective states: synchronous regular, asynchronous with stationary global activity and irregular cells, and fast or… | shown with conditions | 11 (engine, numerics, scoring, setup) | reproduced (conditional); replica 75/100 |
| [Jansen and Rit 1995, Fig. 3 (regime sequence of the single-column model across the C sweep)](https://hnxj.github.io/jaxfne/dashboard/#model/jansenrit1995)<br>Jansen and Rit, Biol Cybern 73(4):357-366 (1995) | A lumped cortical-column model with anatomically acceptable parameters produces a wide variety of EEG-like rhythms. | partly shown | 4 (numerics, scale, scoring, seed) | reproduced (conditional) |

## Active, partial, and in-progress replications

| Paper | Main lesson | State | Conditions | Strict result |
|---|---|---|---|---|
| [CAMINOS reference model, Fig. 1](https://hnxj.github.io/jaxfne/dashboard/#model/caminos)<br>Tahvili, Vinck and di Volo, PLoS Comput Biol 2026 | A mean-field-tractable network of excitatory, PV and SOM cells makes about 35 Hz gamma with PV leading SOM. | partly shown | 12 (engine, numerics, parameter, scoring, setup) | mixed; replica 52/100; library P6 PASS |
| [CAMINOS figure claims, Figs. 1-6 (drive, silencing, randomization, connectivity, SOM/PV ratio)](https://hnxj.github.io/jaxfne/dashboard/#model/caminos-cellrep)<br>Tahvili, Vinck and di Volo, Cell Reports 44:116131 (2025) | PV cells set the oscillation frequency and network stability, and SOM cells set the oscillation amplitude. | partly shown | 10 (engine, numerics, scoring, seed, setup) | in progress; replica 71/100 |
| [Predictive coding light, Fig. 3 (simple and complex cell tuning)](https://hnxj.github.io/jaxfne/dashboard/#model/pcl-fig3)<br>N'dri, Barbier, Teulière and Triesch, Nat Commun 2025 | After unsupervised training with predictive inhibition, the network's cells behave like V1 cells: simple cells are tuned to orientation, spatial frequency and phase; complex cells are tuned to… | partly shown | 6 (engine, parameter, scale, scoring, setup) | pending; replica 67/100 |
| [Predictive coding light, Fig. 2 (inhibitory STDP removes predictable spikes)](https://hnxj.github.io/jaxfne/dashboard/#model/pcl-fig2)<br>N'dri, Barbier, Teulière and Triesch, Nat Commun 2025 | Inhibitory spike-timing-dependent plasticity grows stronger inhibition onto neurons whose spikes are more predictable, and that inhibition removes the predictable spikes. | partly shown | 5 (engine, numerics, parameter, scoring, setup) | in progress |
| [Q-learning on jaxfne network features](https://hnxj.github.io/jaxfne/dashboard/#model/qlearning)<br>Watkins and Dayan 1992 (learning rule) | main lesson not stated yet | not stated | — | in progress |
| [Izhikevich 2003, Figs. 2 and 3 (single-cell patterns and the 1000-cell network)](https://hnxj.github.io/jaxfne/dashboard/#model/izhikevich2003)<br>Izhikevich, IEEE Trans Neural Netw 2003 | One two-variable model with four parameters reproduces the spiking and bursting patterns of known cortical neurons, combining the plausibility of Hodgkin-Huxley-type models with the cost of… | partly shown | 7 (engine, numerics, scoring, setup) | pending; replica 69/100; library P6 PASS |
| [GSDR, Fig. 6 (a 50-neuron E, SST-like and PV-like circuit fitted to recorded spectra)](https://hnxj.github.io/jaxfne/dashboard/#model/gsdr2026)<br>Nejat, Sherfey and Bastos, PLOS One 2026 | GSDR, a genetic stochastic delta rule, trains spiking circuit models toward oscillatory targets without hand tuning: it escapes local minima where gradient descent and SGD stick (Fig. 2), meets… | not shown | 10 (engine, numerics, parameter, scale, setup) | pending; replica 0/100 |
| [Destexhe 2009, Fig. 6B (self-sustained asynchronous irregular state in an AdEx cortical network)](https://hnxj.github.io/jaxfne/dashboard/#model/destexhe2009)<br>Destexhe, J Comput Neurosci 2009 | Networks of adaptive exponential neurons can hold asynchronous irregular activity without any input, and intrinsic cell properties control it. | partly shown | 11 (numerics, parameter, scale, scoring, setup) | pending; replica 15/100 |
| [Potjans and Diesmann 2014 cortical microcircuit, Fig. 6 and Table 5](https://hnxj.github.io/jaxfne/dashboard/#model/potjans2014)<br>Potjans and Diesmann, Cereb Cortex 24(3):785-806 | When the cell-type specific connectivity of a cortical column is compiled into one map and simulated at full scale, simple identical neurons produce asynchronous irregular activity with layer- and… | partly shown | 8 (numerics, scale, scoring, setup) | pending; replica 2/100 |
| [Vogels et al. 2011, Fig. 4 (inhibitory STDP balancing a recurrent network) and Figs. 1-2 (single-cell detailed balance)](https://hnxj.github.io/jaxfne/dashboard/#model/vogels2011)<br>Vogels et al., Science 334(6062):1569-1573 | A simple Hebbian plasticity rule on inhibitory synapses, with a target rate, lets networks balance excitation and inhibition by themselves. | partly shown | 6 (numerics, parameter, scale, scoring, setup) | pending; replica 0/100 |
| [Mejias et al. 2016 laminar multi-area model, Figs. 2-3 and 6-7](https://hnxj.github.io/jaxfne/dashboard/#model/mejias2016)<br>Mejias, Murray, Kennedy and Wang, Sci Adv 2(11):e1601335 | In a laminar cortical network, superficial layers produce gamma and deep layers produce alpha and low beta rhythms, so feedforward influence travels in gamma and feedback in alpha. | partly shown | 9 (engine, numerics, parameter, scale, scoring, seed, setup) | in progress; replica 0/100 |
| [Mazzoni et al. 2015 RWS LFP proxy, Figs. 4–7](https://hnxj.github.io/jaxfne/dashboard/#model/mazzoni2015)<br>Mazzoni, Lindén, Cuntz, Lansner, Panzeri and Einevoll, PLoS Comput Biol 11(12):e1004584 | main lesson not stated yet | not stated | — | in progress; replica 0/100 |
| [Lee, Pennartz and Mejias 2025 predictive coding motifs, Figs. 4, 6 and 7](https://hnxj.github.io/jaxfne/dashboard/#model/lee2025)<br>Lee, Pennartz and Mejias, PLoS Comput Biol 21(9):e1013469 | A two-area hierarchy of E-PV-SST-VIP microcircuits with Hebbian learning performs predictive coding: it reconstructs its input by reducing prediction error. | partly shown | 10 (engine, scale, scoring, setup) | in progress; replica 0/100 |
| [Wacongne, Changeux & Dehaene 2012 (predictive coding MMN & omission, N=1,320)](https://hnxj.github.io/jaxfne/dashboard/#model/wacongne2012)<br>Wacongne, Changeux and Dehaene, J Neurosci 32(11):3665-3678 (2012) | A layered spiking predictive-coding column with a memory of recent input and NMDA-dependent plasticity learns to predict the next tone. | partly shown | 10 (numerics, parameter, scoring, setup) | mixed; replica 69/100; library P6 FAIL |
| [Soplata et al. 2017 (thalamocortical propofol alpha & PAC, 50 TC + 50 RE)](https://hnxj.github.io/jaxfne/dashboard/#model/soplata2017)<br>Soplata et al., PLoS Comput Biol 13(12):e1005879 (2017) | main lesson not stated yet | not stated | — | mixed; replica 57/100; library P6 FAIL |
| [Liang et al. 2015 (Schnider PK + Steyn-Ross cortical NMM, 9 volunteers)](https://hnxj.github.io/jaxfne/dashboard/#model/liang2015_pknmm)<br>Liang et al., PLoS ONE 10(12):e0145959 (2015) | main lesson not stated yet | not stated | — | mixed; replica 75/100; library P6 PASS |

## Core method checks

Checks of jaxfne's own code against closed forms and independent references. They have no paper lesson.

| Check | Release | Result |
|---|---|---|
| [Hodgkin–Huxley reference against a reduced jaxfne neuron (AT-01)](https://hnxj.github.io/jaxfne/dashboard/#model/hh-at01)<br>Hodgkin and Huxley 1952, through Jaxley | 0.5.5 | fail |
| [Analytic EEG/MEG forward checks of jaxfne.fields.head](https://hnxj.github.io/jaxfne/dashboard/#model/head-forward)<br>Sarvas 1987 (MEG); Frank 1952 (EEG) | 0.5.7 | pass |
| [Emitter closed-form checks of the jaxfne emitter kernels](https://hnxj.github.io/jaxfne/dashboard/#model/emitter-closed-form)<br>closed-form and hand-computed references in the pinned tests (no paper value) | 0.5.8 | pass |
| [Core checks of the field and probe invariants in jaxfne.fields](https://hnxj.github.io/jaxfne/dashboard/#model/field-invariants)<br>Nicholson and Freeman 1975 (CSD three-point stencil); Gauss's law in one dimension | 0.5.8 | pass |
| [Core checks of the spectral Granger causality in jaxfne.analysis](https://hnxj.github.io/jaxfne/dashboard/#model/granger-geweke)<br>Geweke 1982, JASA 77:304-313 (spectral Granger causality from a fitted VAR) | 0.5.10 | pass |
| [Hand-value plasticity checks of the jaxfne core](https://hnxj.github.io/jaxfne/dashboard/#model/plasticity-hand-values)<br>Vogels et al., Science 334(6062):1569-1573; docs/guides/state/hdp.md (barrier equilibrium); protocol D2a F1 relaxation | 0.5.8 | pass |
| [Objective and optimizer stages against closed forms and independent references](https://hnxj.github.io/jaxfne/dashboard/#model/objective-optimizer-references)<br>analytic references; no paper value | 0.5.8 | pass |
| [Core-method numerics checks: integrators and autodiff gradients](https://hnxj.github.io/jaxfne/dashboard/#model/numerics-references)<br>Closed-form exponential and Euler iterate; central finite differences (no paper values) | 0.5.8 | pass |
| [Core-vs-oracle parity checks of the AdEx, multi-compartment HH and MCDP routes](https://hnxj.github.io/jaxfne/dashboard/#model/port-oracle-parity)<br> | 0.5.8 | pass |

## Not started

| Release | Model | Needs |
|---|---|---|
| unscheduled | PCL Fig. 4: suppression effects | PCL suppression data and Fig. 4 prereg (PCL Fig. 3 R5-approximate scored FAIL in 0.5.10) |
| unscheduled | PCL Figs. 5–6 | the PCL suppression data (Fig. 4) and N-MNIST/DVS sets |
| unscheduled | Calcium-regulated synaptic homeostasis (bioRxiv 2025) | methods read; calcium state as an HDP coordinate |
| unscheduled | Spectrolaminar motif (Nat Neurosci 2023 and the 2025 reply) | the laminar networks |

## Reference audit (OCMA)

H1 mechanism realized in the core, H2 reproduction evidence, H3 dashboard readiness; each is scored -1 to +1 by a three-model council. Action is the first rule of the OCMA glossary that the scores meet.

| Reference | Section | H1 | H2 | H3 | Action |
|---|---|---|---|---|---|
| Hodgkin and Huxley (1952) | Neural dynamics | 0.44 | 0.40 | 0.78 | exists |
| Izhikevich (2003) | Neural dynamics | 0.81 | 0.55 | 0.90 | exists |
| Brette and Gerstner (2005) | Neural dynamics | 0.55 | 0.13 | 0.77 | study-list |
| Tahvili et al. (2026) | Neural dynamics | 0.93 | 0.55 | 0.78 | exists |
| Wang and Buzsáki (1996) | Neural dynamics | 0.00 | 0.10 | 0.47 | study-list |
| Billeh et al. (2020) | Neural dynamics | 0.09 | 0.33 | 0.82 | study-list |
| Frank (1952) | Sources and extracellular observation | 0.50 | 0.60 | 0.90 | exists |
| Hagen et al. (2016) | Sources and extracellular observation | 0.43 | 0.35 | 0.53 | study-list |
| Nicholson and Freeman (1975) | Sources and extracellular observation | 0.13 | 0.45 | 0.90 | exists |
| Sarvas (1987) | Sources and extracellular observation | 0.50 | 0.65 | 0.90 | exists |
| Lindén et al. (2014) | Sources and extracellular observation | 0.06 | 0.00 | 0.60 | study-list |
| Hagen et al. (2018) | Sources and extracellular observation | 0.06 | 0.03 | 0.60 | study-list |
| Herreras (2016) | Sources and extracellular observation | 0.60 | 0.00 | 0.33 | roadmap |
| Pettersen et al. (2012) | Sources and extracellular observation | 0.04 | 0.00 | 0.60 | study-list |
| Einevoll et al. (2013) | Sources and extracellular observation | 0.06 | 0.00 | 0.60 | study-list |
| Einevoll (2020) | Sources and extracellular observation | -0.40 | 0.07 | 0.53 | study-list |
| Vorwerk et al. (2014) | Sources and extracellular observation | -0.40 | 0.00 | 0.33 | study-list |
| FitzHugh (1961) | Background: reduced and population models | 0.15 | 0.00 | 0.67 | study-list |
| Nagumo et al. (1962) | Background: reduced and population models | 0.08 | 0.00 | 0.53 | study-list |
| Morris and Lecar (1981) | Background: reduced and population models | -0.04 | 0.00 | 0.67 | study-list |
| Wilson and Cowan (1972) | Background: reduced and population models | 0.50 | 0.00 | 0.60 | study-list |
| Montbrió et al. (2015) | Background: reduced and population models | 0.17 | 0.00 | 0.43 | study-list |
| Coombes (2005) | Background: reduced and population models | 0.10 | 0.00 | 0.40 | study-list |
| Cook et al. (2022) | Background: reduced and population models | 0.10 | 0.00 | 0.40 | study-list |
| Ermentrout and Kleinfeld (2001) | Background: reduced and population models | 0.17 | 0.03 | 0.43 | study-list |
| Muller et al. (2018) | Background: reduced and population models | 0.20 | 0.00 | 0.33 | study-list |
| Geweke (1982) | Background: reduced and population models | 1.00 | 0.46 | 0.74 | core-check (build) |
| Clopath et al. (2010) | Background: circuits, rhythms and plasticity | 0.06 | 0.00 | 0.20 | study-list |
| Arkhipov et al. (2018) | Background: circuits, rhythms and plasticity | 0.07 | 0.00 | 0.20 | study-list |
| Tahvili et al. (2026) | Research studies (study list) | 1.00 | 0.80 | 0.82 | exists |
| Tahvili et al. (2025) | Research studies (study list) | 0.71 | 0.63 | 0.55 | exists |
| N'dri et al. (2025) | Research studies (study list) | 0.55 | 0.65 | 0.80 | exists |
| Nejat et al. (2026) | Research studies (study list) | 0.50 | 0.28 | 0.55 | exists |
| Destexhe (2009) | Research studies (study list) | 0.77 | 0.47 | 0.95 | exists |
| Brunel (2000) | Research studies (study list) | 0.93 | 0.72 | 0.78 | exists |
| Potjans and Diesmann (2014) | Research studies (study list) | 1.00 | 0.57 | 0.65 | exists |
| Vogels et al. (2011) | Research studies (study list) | 0.80 | 0.50 | 0.72 | exists |
| Mejias et al. (2016) | Research studies (study list) | 0.40 | 0.07 | 0.55 | exists |
| Batuev and Sukhov (2026) | Research studies (study list) | 0.00 | 0.00 | 0.13 | study-list |
| Kopell et al. (2000) | Research studies (study list) | 0.17 | 0.00 | 0.13 | study-list |
| Börgers and Kopell (2003) | Research studies (study list) | 0.17 | 0.00 | 0.36 | study-list |
| Prinz et al. (2004) | Research studies (study list) | 0.17 | 0.00 | 0.24 | study-list |
| Bastos et al. (2012) | Research studies (study list) | 0.17 | 0.00 | 0.20 | study-list |
| Bastos et al. (2015) | Research studies (study list) | 0.10 | 0.00 | 0.36 | study-list |
| van Kerkoerle et al. (2014) | Research studies (study list) | 0.10 | 0.00 | 0.44 | study-list |
| Mendoza-Halliday et al. (2024) | Research studies (study list) | 0.60 | 0.15 | 0.30 | roadmap |
| Tiesinga and Sejnowski (2009) | Research studies (study list) | 0.23 | 0.00 | 0.28 | study-list |
| Brunel and Wang (2003) | Research studies (study list) | 0.30 | 0.00 | 0.28 | study-list |
| van Vreeswijk and Sompolinsky (1996) | Research studies (study list) | 0.10 | 0.03 | 0.17 | study-list |
| Renart et al. (2010) | Research studies (study list) | 0.17 | 0.03 | 0.28 | study-list |
| Litwin-Kumar and Doiron (2012) | Research studies (study list) | 0.13 | 0.00 | 0.20 | study-list |
| Ostojic (2014) | Research studies (study list) | 0.17 | 0.00 | 0.40 | study-list |
| Tsodyks et al. (1997) | Research studies (study list) | 0.17 | 0.00 | 0.40 | study-list |
| Ozeki et al. (2009) | Research studies (study list) | 0.17 | 0.00 | 0.40 | study-list |
| Litwin-Kumar et al. (2016) | Research studies (study list) | 0.17 | 0.00 | 0.40 | study-list |
| Hertäg and Sprekeler (2020) | Research studies (study list) | 0.17 | 0.00 | 0.00 | study-list |
| Mazzoni et al. (2015) | Research studies (study list) | 0.47 | 0.00 | 0.55 | study-list |
| Mazzoni et al. (2008) | Research studies (study list) | 0.17 | 0.00 | 0.00 | study-list |
| Lindén et al. (2011) | Research studies (study list) | 0.20 | 0.00 | 0.20 | study-list |
| Hagen et al. (2016) | Research studies (study list) | 0.33 | 0.04 | 0.55 | study-list |
| Lee et al. (2025) | Research studies (study list) | 0.10 | 0.00 | 0.47 | study-list |
| Ness et al. (2025) | Research studies (study list) | 0.23 | 0.00 | 0.45 | study-list |
| Páscoa dos Santos and Verschure (2025) | Research studies (study list) | 0.17 | 0.00 | 0.33 | study-list |
| Vogels and Abbott (2005) | Research studies (study list) | 0.27 | 0.00 | 0.53 | study-list |
| Zenke et al. (2015) | Research studies (study list) | 0.17 | 0.00 | 0.33 | study-list |
| Song et al. (2000) | Research studies (study list) | 0.14 | 0.00 | 0.67 | study-list |
| Billeh et al. (2020) | Research studies (study list) | 0.17 | 0.30 | 0.63 | study-list |
| Schmidt et al. (2018) | Research studies (study list) | 0.06 | 0.00 | 0.33 | study-list |
| Chaudhuri et al. (2015) | Research studies (study list) | 0.03 | 0.00 | 0.33 | study-list |
| Joglekar et al. (2018) | Research studies (study list) | 0.06 | 0.00 | 0.33 | study-list |
| Veit et al. (2017) | Research studies (study list) | 0.17 | 0.00 | 0.33 | study-list |
| Wilmes and Clopath (2019) | Research studies (study list) | 0.17 | 0.00 | 0.53 | study-list |
| Kumar et al. (2008) | Research studies (study list) | 0.17 | 0.00 | 0.33 | study-list |
| El Boustani and Destexhe (2009) | Research studies (study list) | 0.17 | 0.00 | 0.53 | exists |
| di Volo et al. (2019) | Research studies (study list) | 0.30 | 0.03 | 0.53 | study-list |
| Spreizer et al. (2019) | Research studies (study list) | 0.14 | 0.00 | 0.20 | study-list |
| Rosenbaum et al. (2017) | Research studies (study list) | 0.14 | 0.00 | 0.20 | study-list |
| Huang et al. (2019) | Research studies (study list) | 0.14 | 0.00 | 0.20 | study-list |
| Keane and Gong (2015) | Research studies (study list) | 0.14 | 0.00 | 0.20 | study-list |
| Mejias and Longtin (2012) | Research studies (study list) | 0.14 | 0.00 | 0.20 | study-list |
| Wang (2002) | Research studies (study list) | 0.06 | 0.00 | 0.33 | study-list |
| Hansel and van Vreeswijk (2012) | Research studies (study list) | 0.11 | 0.00 | 0.33 | study-list |
| Wacongne et al. (2012) | Research studies (study list) | 0.11 | 0.00 | 0.33 | study-list |
| Spratling (2008) | Research studies (study list) | 0.11 | 0.00 | 0.33 | study-list |
| Rao and Ballard (1999) | Research studies (study list) | 0.11 | 0.00 | 0.33 | study-list |
| Markram et al. (2015) | Research studies (study list) | 0.17 | 0.00 | 0.25 | study-list |
| van Vreeswijk and Farkhooi (2025) | Research studies (study list) | 0.07 | 0.00 | 0.15 | study-list |
| Jansen and Rit (1995) | Research studies (study list) | 0.66 | 0.60 | 0.72 | core-check |

Generated by `scripts/generate_replications_page.py` from `dashboard/sources.json`.
