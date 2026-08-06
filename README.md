# Self-Driving Car Simulation Using a CNN

DPS920 Computer Vision — Final Project
Course instructor: Ellie Azizi

**Group members**

| Member | Files |
|---|---|
| Festus Sabu | `utils.py`, `preprocess.py`, `augmentation.py`, `.gitignore` |
| Ram Grover | `model.py`, `train.py` |
| Jaishnav Prasad | `TestSimulation.py`, `README.md`, `requirements.txt` |

A convolutional neural network that steers a car in the Udacity / Nvidia
self-driving car simulator. The network is given a single image from the car's
front camera and predicts the steering angle that keeps the car on the road.
This is *end-to-end* learning: there is no lane detection, no path planning and
no hand written rules, the mapping from pixels to steering is learned entirely
from recorded human driving.

---

## 1. Project structure

```
final_project/
├── README.md                 this file
├── requirements.txt          exact package versions
├── .gitignore
├── Final_Project.pdf         the handout
├── data/                     recorded dataset (not in git, see data/README.md)
│   ├── driving_log.csv
│   └── IMG/
├── simulator/                Udacity simulator (not in git, see step 0)
├── models/
│   └── model.keras           trained network, produced by train.py
├── outputs/                  plots produced by preprocess.py and train.py
│   ├── histogram_raw.png
│   ├── histogram_balanced.png
│   ├── training_loss.png
│   └── training_mae.png
└── src/
    ├── utils.py              paths, constants, image loading, preprocessing
    ├── augmentation.py       flip, brightness, zoom, pan, rotation
    ├── preprocess.py         dataset review, balancing, train/validation split
    ├── model.py              the Nvidia CNN architecture
    ├── train.py              batching, training, curves, saving the model
    └── TestSimulation.py     inference server that drives the simulator
```

Each script can be run on its own, and each one only does one job. `train.py`
imports the balancing and splitting functions from `preprocess.py` so the two
stages can never disagree about how the data was prepared.

---

## 2. How it works

### The problem is regression, not classification

Every lab so far predicted a class (cat / dog, fire / no fire). Here the output
is a **continuous** steering angle in roughly `[-1, 1]`. That changes three
things, exactly as covered in the "Classification vs Regression" slide:

| | classification | this project |
|---|---|---|
| last layer | `Dense(n, softmax)` | `Dense(1)`, **no activation** |
| loss | cross entropy | **MSE** |
| metric | accuracy | **MAE** |

### Pipeline

```
simulator (Training Mode)
        │  driving_log.csv + IMG/
        ▼
preprocess.py ── histogram ──► balance the steering angles ──► train/val split
        ▼
train.py ── augment ──► preprocess ──► batches ──► Nvidia CNN ──► model.keras
        ▼
TestSimulation.py ── socket.io :4567 ──► simulator (Autonomous Mode)
```

### Balancing the dataset (`preprocess.py`)

On a track the car drives straight most of the time, so a steering angle of
`0.0` appears far more often than any turn. A model trained on that raw
histogram learns the shortcut "always predict 0" — it gets a low loss and
drives straight off the first corner.

The fix is to histogram the steering values into 31 bins and randomly throw
away everything above a cut off of 400 samples per bin. `outputs/histogram_raw.png`
and `outputs/histogram_balanced.png` show the before/after and are worth
including in the presentation.

### Preprocessing (`utils.preprocess_image`)

Applied identically during training and during inference — if these ever
diverge the car drives badly for no visible reason.

1. **Crop** rows 60–135. The sky, trees and the car's hood carry no steering
   information and only add noise.
2. **BGR/RGB → YUV**. The colour space used in the Nvidia paper; it separates
   brightness (Y) from colour (U, V), so shadows disturb the model less.
3. **Gaussian blur 3×3**. A neighbourhood operation that smooths JPEG artefacts.
4. **Resize to 200×66**, the Nvidia input size.
5. **Normalize** to `[0, 1]` so all inputs are on the same scale and the
   gradients stay well behaved.

### Data augmentation (`augmentation.py`)

Applied **only to the training set**, and each transformation fires
independently with probability 0.5, so no two epochs see the same images.
Everything is built from the OpenCV operations from the first half of the
course rather than an extra library:

| transformation | how | why |
|---|---|---|
| pan | `warpAffine` translation matrix | the car is not always centred |
| zoom | `getRotationMatrix2D` with scale 1.0–1.3 | distance to the road varies |
| rotation | `getRotationMatrix2D`, ±5° | the camera is never perfectly level |
| brightness | `convertScaleAbs`, a point operation | shadows and bright patches |
| **flip** | `cv2.flip(img, 1)` **and `steering × -1`** | balances left and right turns |

The flip is the important one: track 1 is a loop driven in one direction, so it
contains far more left turns than right turns. Mirroring the image without also
negating the label would teach the network the exact opposite of the truth.

### The network (`model.py`)

The Nvidia end-to-end architecture from Figure 7 of the handout, 252,219
parameters:

```
Input 66×200×3
Conv2D 24 @ 5×5, stride 2, ELU     ->  31×98
Conv2D 36 @ 5×5, stride 2, ELU     ->  14×47
Conv2D 48 @ 5×5, stride 2, ELU     ->   5×22
Conv2D 64 @ 3×3,           ELU     ->   3×20
Conv2D 64 @ 3×3,           ELU     ->   1×18
Flatten                            -> 1152
Dropout 0.5
Dense 100, ELU
Dense  50, ELU
Dense  10, ELU
Dense   1                          -> steering angle
```

Notes on the choices:

- The first three convolutions use **stride 2** instead of pooling. That is how
  the Nvidia model downsamples, and unlike max pooling a strided convolution
  keeps *where* something is, which matters when the answer is a direction.
- **ELU** rather than ReLU. ReLU outputs zero for all negative inputs; the
  target here is signed, so ELU's negative range suits the problem and avoids
  dead units.
- **Dropout 0.5** after the flatten, and **early stopping**, are the two
  defences against overfitting. The dataset is small and the network is happy
  to memorise it.
- Optimizer **Adam**, learning rate `1e-3`.
- Normalization is already done in `preprocess_image`, so there is no
  normalization layer inside the model.

### Batching (`train.py`)

`batch_generator()` divides the dataset into batches of 64 and yields them one
at a time. Only the images of the current batch are read from disk and
preprocessed, so the full dataset never has to sit in RAM. Training batches are
sampled randomly and augmented, so every epoch is a fresh pass of mini-batch
gradient descent over differently augmented data; validation batches are never
augmented.

---

## 3. Setup

Python 3.14 was used; anything from 3.10 up should work.

```bash
cd final_project
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

The two pinned versions in `requirements.txt` that must not be changed are
`python-socketio==4.6.1` and `python-engineio==3.13.2`. The Udacity simulator
speaks the old Socket.IO 1.x protocol; version 5 of those libraries dropped it
and the simulator will connect and then immediately hang.

Keras runs on the **torch** backend (set automatically at the top of each
script, same as Lab 3). To use TensorFlow instead:

```bash
export KERAS_BACKEND=tensorflow
```

No code changes are needed — Keras 3 is backend agnostic.

---

## 4. How to run

### Step 0 — Get the simulator

The handout links a Windows build. The Linux build of the same **Term 1**
simulator is here (119 MB):

```bash
mkdir -p simulator && cd simulator
curl -L -o term1-simulator-linux.zip \
  https://s3-us-west-1.amazonaws.com/udacity-selfdrivingcar/Term1-Sim/term1-simulator-linux.zip
unzip term1-simulator-linux.zip && rm term1-simulator-linux.zip
chmod +x beta_simulator_linux/beta_simulator.x86_64
```

macOS: same URL with `term1-simulator-mac.zip`.
Windows: `term1-simulator-windows.zip`, then run `beta_simulator.exe`.

Launch it with:

```bash
./simulator/beta_simulator_linux/beta_simulator.x86_64
```

It is a Unity 5 build from 2017 but runs unmodified on current Linux — no
compatibility libraries needed. `simulator/` is gitignored, it is far too large
to commit.

### Step 1 — Record the data

1. Start the simulator.
2. Set the resolution to **640×480**, graphics quality **Fastest**, tick
   **Windowed**, press **Play**. Use the same settings later for testing.
3. Choose **TRAINING MODE** and track 1.
4. Press **R**, and select `final_project/data` as the output folder.
5. Drive with the **mouse** for steering — the keyboard produces on/off angles
   that make terrible training labels, the mouse gives smooth continuous ones.
   Stay on the road, and drive close to the centre of the leftmost path.
6. Drive **about 5 laps forward and 5 laps in the reverse direction**. The
   reverse laps are what stop the model from being biased toward left turns.
7. Press **R** again to stop recording.

Afterwards `data/driving_log.csv` and `data/IMG/` should exist. Around
10,000–20,000 rows is a good target.

> Recording on Windows and training on Linux/macOS works — the CSV stores
> Windows paths, and `utils.load_data()` strips them and rebuilds the
> paths against `data/IMG`.

### Step 2 — Review and balance the data

```bash
.venv/bin/python src/preprocess.py
```

Prints how many samples were recorded, removed and kept, and writes
`outputs/histogram_raw.png` and `outputs/histogram_balanced.png`. **Look at
these plots before training.** The balanced histogram should be roughly flat
and look like Figure 5 in the handout. If almost nothing was removed, your
recording is too short or the cut off in `preprocess.py` (`SAMPLES_PER_BIN`)
needs lowering.

### Step 3 — Train

```bash
.venv/bin/python src/train.py
```

Defaults: 30 epochs, batch size 64, early stopping after 5 epochs without
improvement. Expect roughly 20–40 minutes on CPU and a few minutes on GPU.

Produces:
- `models/model.keras` — the weights of the **best** epoch, not the last one
- `outputs/training_loss.png`, `outputs/training_mae.png`

Read the curves. Training and validation loss should both fall and stay close
together. If the validation curve turns upward while the training curve keeps
falling, the model is overfitting — record more data, or raise the dropout.

### Step 4 — Drive the car

Two terminals.

Terminal 1:

```bash
.venv/bin/python src/TestSimulation.py
```

It prints `Listening on port 4567`.

Terminal 2: start the simulator with the same settings as in step 1 and choose
**AUTONOMOUS MODE**. The car starts moving, and terminal 1 prints the steering
angle, throttle and speed for every frame.

The throttle is not learned — it is a simple controller in `TestSimulation.py`:
accelerate below 5 mph, ease off as the car approaches 15 mph, and back off
further in sharp turns. If the car drives well but oscillates, lower
`MAX_SPEED`.

---

## 5. Challenges and how they were solved

| problem | solution |
|---|---|
| The steering histogram was dominated by `0.0`, and the first models just drove straight | Histogram into 31 bins and randomly drop everything above 400 samples per bin (`preprocess.py`) |
| Track 1 is a loop with far more left turns than right | Record laps in both directions, and randomly flip images with the steering angle negated |
| The model latched onto trees and sky instead of the road | Crop to rows 60–135 before anything else |
| Overfitting — validation loss rose while training loss fell | Dropout 0.5, early stopping with `restore_best_weights`, and augmentation so no epoch repeats an image |
| The simulator connected but nothing happened | The simulator needs the Socket.IO 1.x protocol: pin `python-socketio==4.6.1` and `python-engineio==3.13.2` |
| Training on Linux failed on a log recorded on Windows | `load_data()` normalises `\` separators and rebuilds paths from `data/IMG` |
| The car swerved on straights at speed | Reduce throttle proportionally to `abs(steering_angle)` in the speed controller |

---

## 6. Concepts from the course used here

Cropping and ROI slicing · colour space conversion · Gaussian blur as a
neighbourhood operation · resize · point operations for brightness · affine
transforms (`warpAffine`, `getRotationMatrix2D`) for pan, zoom and rotation ·
normalization · histograms with matplotlib · train/validation split ·
regression vs classification · MSE loss and MAE metric · gradient descent and
Adam · epochs, batch size, mini-batch gradient descent · learning rate ·
convolution, stride and padding · flatten and fully connected layers ·
activation functions (ELU/ReLU) · overfitting, dropout and early stopping ·
data augmentation.
