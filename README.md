# Swol Calculator

A transformer-based arithmetic calculator that learns to solve simple mathematical expressions using a custom transformer implementation with rotary positional embeddings.

## Description

This project implements a small transformer model trained to perform basic arithmetic operations (addition, multiplication, and subtraction) on single-digit numbers. The model is trained on a dataset of expressions like "1+1=2" and learns to predict the results autoregressively.

The implementation includes:
- Custom transformer architecture (`SwolCalculator`)
- Rotary positional embeddings
- Tokenization of arithmetic expressions
- Autoregressive generation for predictions

## Setup

1. Create the conda environment:
   ```bash
   conda env create -f environment.yml
   conda activate machine_translation
   ```

2. Run the training and evaluation:
   ```bash
   python transformer_dev.py
   ```

## Files

- `transformer_dev.py`: Main training and evaluation script
- `swol_calculator.py`: Transformer model implementation
- `dataset.py`: Dataset creation and tokenization
- `environment.yml`: Conda environment specification
- `run.log`: Output log from a training run

## Training Output

- [Click here for the log](run.log)

<!-- ```
Token count: 2400
step: 1, loss: 3.68295
step: 2, loss: 2.90638
step: 3, loss: 2.47216
step: 4, loss: 2.21090
step: 5, loss: 1.99453
step: 6, loss: 1.85318
step: 7, loss: 1.75541
step: 8, loss: 1.67204
step: 9, loss: 1.61976
step: 10, loss: 1.56459
step: 11, loss: 1.50406
step: 12, loss: 1.48558
step: 13, loss: 1.45039
step: 14, loss: 1.43699
step: 15, loss: 1.42935
step: 16, loss: 1.40762
step: 17, loss: 1.38131
step: 18, loss: 1.37693
step: 19, loss: 1.36878
step: 20, loss: 1.35606
step: 21, loss: 1.35755
step: 22, loss: 1.33134
step: 23, loss: 1.32273
step: 24, loss: 1.32946
step: 25, loss: 1.32135
step: 26, loss: 1.30098
step: 27, loss: 1.30938
step: 28, loss: 1.29638
step: 29, loss: 1.29360
step: 30, loss: 1.28542
step: 31, loss: 1.27681
step: 32, loss: 1.28383
step: 33, loss: 1.26810
step: 34, loss: 1.27253
step: 35, loss: 1.25706
step: 36, loss: 1.26461
step: 37, loss: 1.25184
step: 38, loss: 1.24747
step: 39, loss: 1.25188
step: 40, loss: 1.24978
step: 41, loss: 1.23919
step: 42, loss: 1.23896
step: 43, loss: 1.23027
step: 44, loss: 1.21748
step: 45, loss: 1.22515
step: 46, loss: 1.21781
step: 47, loss: 1.21746
step: 48, loss: 1.20555
step: 49, loss: 1.20237
step: 50, loss: 1.20551
step: 51, loss: 1.19456
step: 52, loss: 1.19663
step: 53, loss: 1.19106
step: 54, loss: 1.18385
step: 55, loss: 1.18480
step: 56, loss: 1.17432
step: 57, loss: 1.18106
step: 58, loss: 1.17950
step: 59, loss: 1.16965
step: 60, loss: 1.16665
step: 61, loss: 1.15457
step: 62, loss: 1.15614
step: 63, loss: 1.15531
step: 64, loss: 1.14523
step: 65, loss: 1.13983
step: 66, loss: 1.13443
step: 67, loss: 1.12911
step: 68, loss: 1.12949
step: 69, loss: 1.11793
step: 70, loss: 1.11364
step: 71, loss: 1.10789
step: 72, loss: 1.10177
step: 73, loss: 1.09671
step: 74, loss: 1.09825
step: 75, loss: 1.09000
step: 76, loss: 1.08886
step: 77, loss: 1.08558
step: 78, loss: 1.07283
step: 79, loss: 1.07281
step: 80, loss: 1.06341
step: 81, loss: 1.05970
step: 82, loss: 1.06473
step: 83, loss: 1.05036
step: 84, loss: 1.04923
step: 85, loss: 1.04231
step: 86, loss: 1.04764
step: 87, loss: 1.03948
step: 88, loss: 1.03119
step: 89, loss: 1.03059
step: 90, loss: 1.03269
step: 91, loss: 1.01364
step: 92, loss: 1.00007
step: 93, loss: 1.02073
step: 94, loss: 1.01529
step: 95, loss: 1.00713
step: 96, loss: 1.00471
step: 97, loss: 0.99385
step: 98, loss: 0.99379
step: 99, loss: 0.99173
step: 100, loss: 0.98669
---------------------------------------------------------------------- 
Swol Calculator predictions:
1+1=2
9+2=11
8+8=14
4+4+1=5
9*9=81
7-2=5
3-5=-2
``` -->

The model successfully learns to perform basic arithmetic operations, with the loss decreasing from ~3.68 to ~0.99 over 100 training steps. The predictions show correct results for most test expressions.

> [!Note] 
> The training set contains all single digit arithmetics for add, subtract and multiply. This is not a full implementation with proper train/val split.
