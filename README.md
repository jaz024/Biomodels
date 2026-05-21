# Biomodels

## Mini ML Project: Enzyme-Substrate Match Predictor

This is a small personal bioinformatics/ML project inspired by the Jinich Lab at UC San Diego. The lab studies enzyme-substrate prediction, protein language models, and tuberculosis-related biochemistry. Instead of building a complex biological simulation, this project trains a simple classifier that predicts whether a toy enzyme and metabolite are likely to match.

The project is intentionally beginner-friendly:

- small CSV dataset
- no external Python packages
- readable feature engineering
- simple logistic regression model
- train/test evaluation
- short explanation of the biology and ML idea

## Project Idea

Real enzyme-substrate prediction is hard because proteins and molecules are complicated. Jinich Lab-style work can use protein language model embeddings and chemical features to predict which enzymes act on which substrates.

This mini version uses simplified features:

- enzyme family
- protein length
- charged amino acid fraction
- hydrophobic amino acid fraction
- whether the substrate is acidic
- whether the substrate contains an aromatic ring
- whether the substrate is steroid-like
- whether the substrate is an itaconate-like stress metabolite

The model learns patterns such as:

- itaconate-defense enzymes should match itaconate-like substrates
- steroid-binding enzymes should match steroid-like molecules
- aromatic-processing enzymes should match aromatic substrates

## Files

- `data/enzyme_substrate_toy.csv`: small hand-made training dataset
- `src/train_enzyme_substrate_model.py`: trains and evaluates the ML model

## How to Run

```bash
python3 src/train_enzyme_substrate_model.py
```

Expected output includes model accuracy, learned feature weights, and a prediction for a new enzyme-substrate pair.

## Why This Fits the Lab

This project connects to three Jinich Lab themes without becoming too complex:

1. Enzyme-substrate prediction
2. Protein language model-style thinking
3. Tuberculosis and itaconate defense biology

Source inspiration: [Jinich Lab website](https://jinichlab.ucsd.edu/).
