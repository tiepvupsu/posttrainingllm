---
layout: "section"
lang: "en"
title: "Staying Close to the Starting Model"
slug: "staying-close"
permalink: "/staying-close"
---

[The policy gradient](policy-gradient-intro) raises the expected reward, but nothing stops it from moving the model anywhere that pays. A model pushed only by a reward can lose its variety, drift into unnatural text, or exploit mistakes in the reward. How do we raise the reward without breaking the model?

The idea of this chapter is to charge the model for moving. The starting model, trained with SFT, already writes good text, so we subtract from the reward a penalty that grows as the model drifts away from it, measured by a [KL divergence](entropy-kl). The best trade-off between the two can be worked out exactly, which tells us where training should end. Adding the penalty to the policy gradient then gives a basic RL loop that works with any reward.
