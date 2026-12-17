# Background

This page gives more detail on the data, the labels and the tools of the package than the [README](../README.md).

## The data

Gaia is a space telescope of the European Space Agency that measures the positions on the sky of about two billion stars. The satellite spins every six hours, and its two telescopes, 106.5° apart, sweep the sky along great circles while the spin axis slowly precesses, so that every part of the sky is scanned many times in different directions. The fourth data release is based on 5.5 years of observations. A star with an unseen companion, a planet or a faint star, does not move in a straight line, it wobbles around the centre of mass it shares with the companion. When the wobble is significant, the Gaia pipeline fits a Keplerian orbit to it, the same two-body orbit that describes the planets around the Sun.

The outcome is a table with one row per star and a few dozen columns. Some columns are the fitted orbital parameters, the period, the eccentricity, the inclination and the angular size of the wobble. The rest are diagnostics of the fit, how significant the orbit is against a no-orbit model, how good the fit is, how large the residuals are, how well constrained the period is, and the amplitude of harmonics tied to the scanning pattern of the satellite. Nothing in the table says whether a row is a real orbit or not.

## Spurious fits

A spurious fit is an orbit that the pipeline found where there is none, or a wrong orbit where there is a real one. The two typical cases are the following.

- **A long orbit seen as a short one.** A binary star whose orbit is much longer than the 5.5 years of data is seen along a short arc. Together with the straight line of the proper motion, a shorter and smaller orbit can fit that arc, and that orbit does not exist.
- **An artefact of the scanning.** The satellite scans every star in a pattern that repeats, and a systematic error tied to the scan direction, for example from a close neighbour that the instrument partially resolves, can look periodic.

Both have signal and both pass many quality checks. The current practice is a set of threshold cuts on a handful of quality indicators, with a wide and a tight selection. Cuts are axis-aligned, they lose real companions that fall just below one threshold and keep spurious fits that pass every cut.

## The labels

Labels are scarce and one-sided, which is what makes this a machine-learning problem rather than a supervised classification exercise.

- **Positives**, a few hundred rows, are stars whose companion has also been seen with an independent technique, radial velocity, the periodic Doppler shift of the light of the star. Radial velocity knows nothing about the scanning pattern of Gaia, so when the period and the amplitude of the Gaia orbit agree with the radial-velocity orbit, the Gaia fit has recovered a real orbit. A companion merely listed in a catalogue is not enough, the fit must have recovered it. The period must agree within 15 %, not 10 %, since eccentric and partially covered orbits legitimately bias the recovered period by about 10 %.
- **Negatives**, a few tens of rows, are stars where radial velocity proves the Gaia orbit wrong, a slow drift that Gaia fitted as a short orbit, or a star with a flat radial-velocity curve and a fitted orbit anyway.
- **Everything else is unlabelled**, hundreds of thousands of rows, and it is *not* a clean negative set. It contains real orbits of companions that nobody has confirmed yet, in unknown proportion. Training a classifier with the unlabelled rows as negatives teaches it that real orbits are negative. This is the setting of positive-unlabelled (PU) learning.

## The trap

Radial-velocity surveys observe bright, nearby stars. Brightness and distance therefore separate the labelled rows from the bulk of the table, with no relation to whether the orbit is real. A model that sees these columns learns the survey, not the orbit. It scores the confirmed negatives high because they are also bright and nearby, and it looks excellent on every validation metric. Every model in this repository is built on *mechanism* features only, the significance of the orbit, the goodness of fit, the scan-angle harmonics and how well constrained the period is, and the brightness and distance columns are held out on purpose (`features.CONFOUNDERS`). The raw period, eccentricity and mass function are held out as well, since a classifier would learn the regime of the labelled systems instead of the reality of the orbit.

## The tools

**Exploration and clustering** (`explorer.py`, class `GaiaExplorer`). Holds the candidate table and the subsets that pass the cuts, cleans them, recommends and applies a per-feature normalisation, embeds the quality features with UMAP and clusters them (EVoC, HDBSCAN or KMeans). The cut membership is never a clustering feature, only a colour, so the clustering can disagree with the cuts in a useful way. Cut-passers inside a junk cluster are candidate false positives, and sources outside the cuts inside the dense cluster of companions are candidate recoveries. A residual variational autoencoder (`vae.py`) offers an alternative latent space, with the diagnostics that tell a useful one from a collapsed one.

**PU bagging with anchored negatives** (`pu.py`, `labels.py`, `features.py`). The main scorer. Out-of-bag PU bagging (Mordelet & Vert 2014) trains many classifiers of the positives against random draws of the unlabelled set and averages, for every source, the predictions of the models that never saw it. The confirmed negatives are anchored in every bag. Dumped into the unlabelled set they are diluted to nothing, tens among hundreds of thousands. Anchored, they compete with the few hundred random draws of each bag and teach the classifier the one spurious mode that no quality flag or image feature sees, the short-period alias. Each bag trains an ensemble of model families (LightGBM, XGBoost, histogram gradient boosting, extremely randomised trees) and averages them, with optional monotonic constraints as physics priors. A feature whose good value is central, like a reduced chi-square close to 1, is never constrained, since it is not monotonic. Validation uses held-out labels of *both* classes, hiding positives in turn and anchoring four fifths of the negatives to score the unseen fifth, so the generalisation to unseen spurious modes is measured, not assumed. A Platt calibration fitted on those held-out scores only maps the bagged score to `p_real`, and the operating threshold is read off the completeness-versus-contamination curve, never off feature scatters. SHAP values of a single model of the ensemble check that no confounder has crept back in.

**Calibrated supervised baseline** (`orbit_reality.py`). An interpretable per-source score trained on the full candidate table and applied to a selection, with an impute, quantile-normal, class-balanced logistic regression (or LDA) and isotonic calibration pipeline on the mechanism features plus the image-domain indicators. Two label sources share the backbone, the radial-velocity anchors above and Gaia-only *cross-domain self-labels*, the agreement of the astrometric third-harmonic signature and the image-domain power ratio, two independent measurements of the same partial-resolution cause, which gives a non-circular label without any external catalogue.
