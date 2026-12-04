# Dataset Analysis

## Dataset Overview

- Total training samples: 152752
- Full model test AUC: 0.8051
- Length-only baseline test AUC: 0.4788

## Samples by Language

- cpp: 30928
- python: 30542
- java: 30072
- javascript: 22693
- csharp: 22303
- c: 16214

## Samples by Origin

- github: 115802
- cp: 36950

## Samples by Type

- human: 76365
- ai: 45561
- adversarial: 30826

## Data Cleaning

- Too short samples dropped: 367
- Duplicate samples dropped: 790
- Counts refer to the raw training split before cleaning.

## MACHINE_REFINED Analysis

- Total refined samples: 105842
- Supported samples: 99313
- Flagged as AI: 21872
- Flagged rate: 22.02%
- Analyzed separately because MACHINE_REFINED is excluded by the current data loader.

## Charts

![Code length distribution](img/code_length_distribution.png)

![Average code length](img/average_code_length.png)
