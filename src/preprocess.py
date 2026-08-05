"""Review, balance and split the recorded dataset.

Run it with:  .venv/bin/python src/preprocess.py

Author: Festus Sabu
"""
import matplotlib
import numpy as np
from sklearn.model_selection import train_test_split
from utils import BALANCED_LOG, OUTPUTS_DIR, RANDOM_STATE, load_data

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

N_BINS = 31
SAMPLES_PER_BIN = 800
VALIDATION_SIZE = 0.2
MIN_SAMPLES = 5000
BANG_BANG_RATIO = 0.6
SNAPPED_RATIO = 0.95
KEY_STEP = 0.05


def plot_histogram(steerings, title, filename, samples_per_bin=None):
    """Save a histogram of the steering angles in the outputs folder."""
    plt.figure(figsize=(7, 4))
    plt.hist(steerings, bins=N_BINS, color="tab:blue", edgecolor="white")
    if samples_per_bin is not None:
        plt.plot((-1, 1), (samples_per_bin, samples_per_bin), "r--",
                 label="cut off (%d)" % samples_per_bin)
        plt.legend()
    plt.title(title)
    plt.xlabel("steering angle")
    plt.ylabel("number of samples")
    plt.tight_layout()
    path = OUTPUTS_DIR + "/" + filename
    plt.savefig(path)
    plt.close()
    print("Saved plot: " + path)


def check_data(data):
    """Warn about recording mistakes that train without an error but drive badly."""
    problems = []
    steering = data["steering"].to_numpy()

    # holding an arrow key ramps the steering to full lock, so the angles pile
    # up on -1, 0 and +1 instead of being continuous like the mouse gives
    extremes = np.isclose(np.abs(steering), 1.0) | np.isclose(steering, 0.0)
    if extremes.mean() > BANG_BANG_RATIO:
        problems.append(
            "%.0f%% of the steering values are exactly -1, 0 or +1.\n"
            "     Re-record holding the LEFT MOUSE BUTTON and moving the mouse."
            % (extremes.mean() * 100))

    # the same mistake seen differently: the keyboard moves in fixed steps, so
    # every angle lands on a 0.05 grid
    turning = np.abs(steering[np.abs(steering) > 1e-6])
    if len(turning) > 0:
        remainder = np.remainder(turning, KEY_STEP)
        snapped = np.isclose(remainder, 0, atol=1e-6) | np.isclose(remainder, KEY_STEP, atol=1e-6)
        if snapped.mean() > SNAPPED_RATIO:
            problems.append(
                "%.0f%% of the turning angles are exact multiples of %.2f, "
                "which means the keyboard was used." % (snapped.mean() * 100, KEY_STEP))

    if len(data) < MIN_SAMPLES:
        problems.append(
            "only %d samples, aim for 10000-20000 (about 5 laps each way)." % len(data))

    if problems:
        print("")
        print("WARNING: the recorded data has problems")
        for i, problem in enumerate(problems, 1):
            print("  %d. %s" % (i, problem))
        print("")
    else:
        print("data quality looks fine")
    return problems


def balance_data(data, samples_per_bin=SAMPLES_PER_BIN, n_bins=N_BINS):
    """Drop part of the samples of the steering angles that appear too often.

    The car drives straight most of the time, so without this the network just
    learns to always predict 0 and never turns.
    """
    _, bin_edges = np.histogram(data["steering"], n_bins)
    remove = []
    for i in range(n_bins):
        in_bin = []
        for index in range(len(data["steering"])):
            angle = data["steering"].iloc[index]
            if bin_edges[i] <= angle <= bin_edges[i + 1]:
                in_bin.append(index)
        np.random.shuffle(in_bin)
        remove.extend(in_bin[samples_per_bin:])

    print("removed: %d" % len(remove))
    balanced = data.drop(data.index[remove]).reset_index(drop=True)
    print("remaining: %d" % len(balanced))
    return balanced


def split_data(data, validation_size=VALIDATION_SIZE):
    """Keep part of the data aside to check if the model generalizes."""
    x_train, x_val, y_train, y_val = train_test_split(
        data["center"].values, data["steering"].values,
        test_size=validation_size, random_state=RANDOM_STATE)
    print("training samples: %d, validation samples: %d" % (len(x_train), len(x_val)))
    return x_train, x_val, y_train, y_val


def main():
    np.random.seed(RANDOM_STATE)

    data = load_data()
    print("total samples recorded: %d" % len(data))
    check_data(data)
    plot_histogram(data["steering"], "Steering angles before balancing",
                   "histogram_raw.png", SAMPLES_PER_BIN)

    balanced = balance_data(data)
    plot_histogram(balanced["steering"], "Steering angles after balancing",
                   "histogram_balanced.png", SAMPLES_PER_BIN)

    split_data(balanced)

    balanced.to_csv(BALANCED_LOG, index=False)
    print("Saved balanced log: " + BALANCED_LOG)


if __name__ == "__main__":
    main()
