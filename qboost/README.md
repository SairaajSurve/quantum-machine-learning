# Notes

## References

- https://youtu.be/5Y3slnSx0wI
- https://quantumcomputinginc.com/learn/module/understanding-qubos/qboost-formulation
- https://tutorial.openjij.org/en/tutorial/machine_learning/qboost.html

##  Dataset
Cat and Dog: https://www.kaggle.com/datasets/bhavikjikadara/dog-and-cat-classification-datasets

## Machine Learning

`cd ./qboost/src/ml`  
`python make_split.py`  
`python collect_predictions.py`  
`python model_accuracies.py`

## QBoost

`cd ./qboost/src/qc`  
`python ./train_eval_qboost.py`

## Weak Learner Individual Accuracies

### Train Accuracy

| Model        | Samples | Accuracy | Percentage |
| ------------ | ------: | -------: | ---------: |
| cnn          |   19999 |   0.7958 |     79.58% |
| mobilenet    |   19999 |   0.9678 |     96.78% |
| resnet       |   19999 |   0.9725 |     97.25% |
| efficientnet |   19999 |   0.9572 |     95.72% |
| svm          |   19999 |   0.7434 |     74.34% |

### Test Accuracy

| Model        | Samples | Accuracy | Percentage |
| ------------ | ------: | -------: | ---------: |
| cnn          |    4999 |   0.7980 |     79.80% |
| mobilenet    |    4999 |   0.9678 |     96.78% |
| resnet       |    4999 |   0.9676 |     96.76% |
| efficientnet |    4999 |   0.9530 |     95.30% |
| svm          |    4999 |   0.6943 |     69.43% |

## Ensemble

| reg_lambda | best_w  | selected_classifiers                      | best_cost | train_acc | test_acc |
| ---------- | ------- | ----------------------------------------- | --------- | --------- | -------- |
| 0.5        | `11111` | cnn, mobilenet, resnet, efficientnet, svm | -5.246007 | 97.24%    | 96.90%   |
| 0.6        | `11111` | cnn, mobilenet, resnet, efficientnet, svm | -4.746007 | 97.24%    | 96.90%   |
| 0.7        | `11111` | cnn, mobilenet, resnet, efficientnet, svm | -4.246007 | 97.24%    | 96.90%   |
| 0.8        | `11111` | cnn, mobilenet, resnet, efficientnet, svm | -3.746007 | 97.24%    | 96.90%   |
| 0.9        | `11111` | cnn, mobilenet, resnet, efficientnet, svm | -3.246007 | 97.24%    | 96.90%   |
| 1.0        | `11110` | cnn, mobilenet, resnet, efficientnet      | -2.772690 | 96.57%    | 96.30%   |
| 1.1        | `11110` | cnn, mobilenet, resnet, efficientnet      | -2.372690 | 96.57%    | 96.30%   |
| 1.2        | `01110` | mobilenet, resnet, efficientnet           | -1.989757 | 97.69%    | 97.62%   |
| 1.3        | `01110` | mobilenet, resnet, efficientnet           | -1.689757 | 97.69%    | 97.62%   |
| 1.4        | `01110` | mobilenet, resnet, efficientnet           | -1.389757 | 97.69%    | 97.62%   |
| 1.5        | `01110` | mobilenet, resnet, efficientnet           | -1.089757 | 97.69%    | 97.62%   |
| 1.7        | `01110` | mobilenet, resnet, efficientnet           | -0.489757 | 97.69%    | 97.62%   |
| 1.8        | `01110` | mobilenet, resnet, efficientnet           | -0.189757 | 97.69%    | 97.62%   |
| 1.9        | `00000` | none                                      | 0.000000  | 50.06%    | 49.75%   |
| 2.0        | `00000` | none                                      | 0.000000  | 50.06%    | 49.75%   |
