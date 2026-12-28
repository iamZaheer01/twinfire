# Twinfire

**Two small neural networks in PyTorch. One names the fruit, the other predicts the power.**

I built this right after learning neural networks, to practise the two basic kinds of problem with the same recipe: load the data, scale it, build a network, train it, test it.

Both models are **feedforward neural networks (FNN)**, the simplest type of artificial neural network (ANN): data goes in one side, passes through linear layers with ReLU, and comes out the other side.

| | Date fruit classifier | Power plant regressor |
|---|---|---|
| **Question** | Which of 7 date varieties is this? | How much electricity will the plant produce? |
| **Notebook** | [ANN_Classification.ipynb](ANN_Classification.ipynb) | [ANN_for_Regression.ipynb](ANN_for_Regression.ipynb) |
| **Data** | 898 fruits, 34 features | 9,568 hourly readings, 4 features |
| **Network** | 34 → 64 → 64 → 7 | 4 → 6 → 6 → 1 |
| **Trainable parameters** | 6,855 | 79 |
| **Loss** | Cross-entropy | Mean squared error |
| **Test result** | **94.4% accuracy** (170 of 180) | **R² 0.933**, typical error (RMSE) about 4.4 MW |

Both use Adam, batches of 32 and 100 epochs, and both keep 20% of the data aside as a test set.

The regressor also splits off a **validation set** (64% train, 16% validation, 20% test). It picks its best epoch on the validation set, so the test set is only used once, at the end. The classifier doesn't pick an epoch, so it doesn't need one.

The random seed is fixed at 42 in both notebooks, so running one again from the top gives the same scores.

## How they compare with simple models

I checked each network against a plain scikit-learn model on the same training and test rows:

| Task | FNN | Simple model |
|---|---|---|
| Date fruit accuracy | 94.4% | **96.1%** (logistic regression) |
| Power plant R² | **0.933** | 0.931 (linear regression) |

The simple models do just as well here. These datasets are small and tidy, so a neural network has little extra to find. The point of this project was learning how the networks work.

## Training the regressor

![Training and validation loss over 100 epochs](images/regression_loss.png)

## Run it

```bash
git clone https://github.com/iamZaheer01/twinfire.git
cd twinfire
pip install -r requirements.txt
jupyter notebook
```

Open either notebook and run all cells. The regression notebook saves its best weights to `best_model.pt`.

## Limits

- Scores can still differ slightly on another computer or PyTorch version, even with the seed fixed.
- The date fruit test set has only 180 fruits, so one fruit is worth about 0.6 points of accuracy.
- The power plant data has 41 duplicate rows, which were left in.

## Data

- **Date fruit:** Koklu et al. (2021), *Classification of Date Fruits into Genetic Varieties Using Image Analysis*. [Kaggle](https://www.kaggle.com/datasets/muratkokludataset/date-fruit-datasets)
- **Power plant:** Tüfekci, P. & Kaya, H. (2014), *Combined Cycle Power Plant*, UCI Machine Learning Repository, CC BY 4.0. [doi.org/10.24432/C5002N](https://doi.org/10.24432/C5002N)

The datasets belong to their authors. The code is under the [MIT License](LICENSE).
