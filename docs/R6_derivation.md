# Why survivor-trained probabilities differ from the target probability (R6)

Notation, for a patient still in the ICU at the landmark (the at-risk population, where the model is used):
X features at the landmark; Y the state at day 7 (0 = left the ICU alive, 1 = died in the ICU, 2 = still in the ICU);
Z = 1{Y = 2} (prolonged stay); S = 1 if the patient is alive at hospital discharge (the survivor-only selection).
Write pi_y(X) = P(Y = y | X) and s_y(X) = P(S = 1 | Y = y, X). An ICU death before day 7 is never a survivor: s_1(X) = 0.

**Target (what is needed at prediction time):** pi_2(X) = P(Z = 1 | X).

**What a survivor-only model estimates (Bayes' rule):**

    q(X) = P(Z = 1 | X, S = 1) = P(S = 1 | Z = 1, X) P(Z = 1 | X) / P(S = 1 | X)
         = s_2 pi_2 / (s_0 pi_0 + s_2 pi_2),                      because P(S = 1 | X) = s_0 pi_0 + 0 * pi_1 + s_2 pi_2.

On the logit scale:

    logit q(X)    = log(pi_2 / pi_0) + log(s_2 / s_0)
    logit pi_2(X) = log(pi_2 / (pi_0 + pi_1))
    logit q(X) - logit pi_2(X) = log(1 + pi_1 / pi_0)  +  log(s_2 / s_0)
                                 [removal of ICU deaths, >= 0]   [post-ICU deaths, usually <= 0]

Consequences:
1. q(X) = pi_2(X) for every X only if pi_1(X) = 0 (no deaths in the ICU before day 7) and s_2(X) = s_0(X)
   (post-ICU death is unrelated to being still in the ICU at day 7). Otherwise the survivor-only model is calibrated in
   survivors (its own population) but not in the at-risk population in which it is applied.
2. The first term over-predicts, and most for patients with a high ICU-death risk relative to their chance of leaving
   alive (pi_1/pi_0 large). When ICU-death risk and prolonged-stay risk are correlated, this distortion varies with X,
   so it is not a constant shift: an intercept update cannot remove it, and calibration slope and the ranking
   (AUROC) can change as well.
3. The second term (patients still in the ICU at day 7 are more likely to die later in hospital, s_2 < s_0) pulls the
   other way; the net error depends on both mechanisms, so its sign cannot be assumed in advance.
4. Summed over the at-risk population, sum_i q(X_i) also counts patients who die in the ICU (observed Z = 0), so the
   expected number of occupied beds at day 7 is biased (R3).
5. Excluding only ICU deaths (design D1p, R2) removes the selection on Y = 1 but keeps patients who die after ICU
   discharge: P(Z = 1 | X, Y != 1) = pi_2 / (pi_0 + pi_2), i.e. the first term remains and only the second disappears.
   Modelling all three states (D3) or the cause-specific hazards (D4) targets pi_2(X) directly.

The simulation in R6 (`res/reviewer_R6_simulation.csv`) generates data from exactly this structure (multinomial model
for Y with correlated linear predictors for ICU death and prolonged stay, post-ICU death depending on Y and X) and
reports, for D1, D1p, D2 and D3 fitted by logistic regression, the calibration (O/E, CITL, slope), Brier score and AUROC
on all at-risk patients, together with the oracle Brier score of pi_2(X) and the mean absolute difference between the
fitted D1 probabilities and the analytic q(X) above (`d1_vs_q_mae`, which should be close to 0).
