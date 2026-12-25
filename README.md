# Motor imagery classification from EEG

Deep learning notebooks that classify real and imagined hand and foot movements from
EEG recordings. I wrote them during my internship at the Karunya Institute of Technology
and Sciences (August to October 2023).

Each notebook covers one task of the public
[PhysioNet EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/)
and compares several neural networks on the same two-class problem.

## Tasks

| Task | What the subject does | Runs | Notebook |
| --- | --- | --- | --- |
| 1 | Opens and closes the left or right fist | 3, 7, 11 | [task_1_fist_movement.ipynb](notebooks/task_1_fist_movement.ipynb) |
| 2 | Imagines opening and closing the left or right fist | 4, 8, 12 | [task_2_fist_imagery.ipynb](notebooks/task_2_fist_imagery.ipynb) |
| 3 | Opens and closes both fists or both feet | 5, 9, 13 | [task_3_fists_feet_movement.ipynb](notebooks/task_3_fists_feet_movement.ipynb) |
| 4 | Imagines opening and closing both fists or both feet | 6, 10, 14 | [task_4_fists_feet_imagery.ipynb](notebooks/task_4_fists_feet_imagery.ipynb) |

## Results

Test accuracy in percent, taken from the outputs saved in the notebooks. The two classes
are balanced, so guessing gives about 50%.

| Model | Task 1 | Task 2 | Task 3 | Task 4 |
| --- | ---: | ---: | ---: | ---: |
| LSTM | **83.5** | **79.5** | 71.9 | 71.0 |
| Bi-LSTM | 82.1 | 79.4 | **72.9** | 70.9 |
| CNN + GRU | 83.0 | 78.8 | 70.1 | **71.2** |
| CNN + Bi-LSTM | 80.5 | – | 69.9 | – |
| CNN | 79.2 | 75.1 | 71.2 | 66.8 |
| Dense network | 49.9 | 47.1 | – | 57.6 |

- The best model on every task has recurrent layers. The top three on each task are within
  two percentage points of each other, and each value is a single run, so their order is
  not firm.
- The dense network learned nothing useful on tasks 1 and 2: it predicted one class for
  every sample.
- Task 4 also has a second, deeper LSTM (63.1%) and a small attention model (69.5%). The
  kappa, F1 and precision printed for the attention model are not valid, because the cell
  applies `argmax` to a single output.

The [internship report](https://ahmed-3m.github.io/Motor%20Imagery%20classification%20Based%20Brain%20Computer.pdf)
was written with D. Narain Ponraj and Subathra. Some values in its tables
differ from the ones here. For example, it gives 83.5% for the Bi-LSTM on task 1, while the
saved notebook output shows 82.1%.

## Method

1. Load up to 105 recordings per run and resample them from 160 Hz to 128 Hz. Task 1 also
   applies an average reference.
2. Cut one window per cue from all 64 channels: 0.1 to 1.5 s after the cue in task 1, and
   0.5 s before to 0.5 s after it in tasks 2 to 4. Task 4 also subtracts the mean of the
   0.5 s before the cue (baseline correction).
3. Drop a few windows so that both classes have the same size, which leaves about 4,500 to
   4,700 windows per task.
4. Scale every time point by its largest absolute value across the channels, then map the
   result to 0–1.
5. Split the windows at random into 80% training and 20% test data.
6. Train with Keras and report accuracy, Cohen's kappa, F1, precision, recall and the
   confusion matrix.

The notebooks also explore ICA, wavelet transforms and local pattern features. The models
listed above were trained on the scaled signals, not on those features.

## Limitations

- **The split is by window, not by person.** Windows from the same person are in both the
  training and the test data. The results therefore do not show how well the models work
  for a new person, where accuracy is usually lower.
- **The test data was also the validation data** during training, so there is no separate
  final test set.
- **The notebooks are kept as they were in 2023.** Some cells were run more than once and
  out of order, so a few training logs do not match the code or score next to them.
- In tasks 3 and 4, some models use a different random split from the others.
- The confusion matrices in tasks 3 and 4 still carry the labels "O/C Left" and
  "O/C Right". The classes there are both fists and both feet.

## Running the notebooks

```bash
git clone https://github.com/ahmed-3m/Motor-Imagery-classification.git
cd Motor-Imagery-classification
pip install -r requirements.txt
```

Download the dataset from
[PhysioNet](https://physionet.org/content/eegmmidb/1.0.0/) and put the subject folders in
`notebooks/data/`, for example `notebooks/data/S001/S001R03.edf`.

The code needs small changes before it runs on another computer:

- **Tasks 1 and 4** were run on Windows and split file paths at `\`. On Linux or macOS,
  replace `path.split('\\')[2]` with `os.path.basename(path)`.
- **Tasks 2 and 3** read the data from Google Drive in Colab. To run them locally, change
  `/content/drive/MyDrive/data` to `data`, and use `os.path.basename(path)` in place of
  `path.split('/')[-1]` on Windows. Task 3 also has a Colab cell that mounts the drive;
  skip it.
- **Tasks 1 and 4** import `LPT` from a module that is not in this repository. Nothing uses
  it, so delete that line.
- **Task 1** uses `Adam` before the cell that imports it. Add
  `from tensorflow.keras.optimizers import Adam` to the first code cell.
- **Task 4** has a cell that only shows `modified_data.shape`. That variable no longer
  exists, so skip the cell.

The original package versions were not recorded. Three of the notebooks list Python 3.8. They
have not been run again with newer versions.

## Data and references

- Schalk, G. (2009). *EEG Motor Movement/Imagery Dataset* (version 1.0.0). PhysioNet.
  <https://doi.org/10.13026/C28G6P>. The data is available under the
  [Open Data Commons Attribution License v1.0](https://opendatacommons.org/licenses/by/1-0/)
  and is not included here.
- Schalk, G., McFarland, D. J., Hinterberger, T., Birbaumer, N., & Wolpaw, J. R. (2004).
  BCI2000: A General-Purpose Brain-Computer Interface (BCI) System. *IEEE Transactions on
  Biomedical Engineering*, 51(6), 1034–1043.

## Licence

The code is available under the [MIT licence](LICENSE). The dataset has its own licence, linked
above.

## Author

Ahmed Mohammed · [ahmed-3m.github.io](https://ahmed-3m.github.io)
