"""STB (Smooth Then Balance) training entrypoint for SD3.5 + DiffusionNFT."""

from absl import app

from train_core import main


def run(argv):
    return main(argv, training_mode="stb")


if __name__ == "__main__":
    app.run(run)
