import argparse

from neurorun.models.v2 import evaluate_source, train_source

parser = argparse.ArgumentParser()
parser.add_argument("action", choices=["train", "evaluate"])
parser.add_argument("source", choices=["physionet", "bnci"])
args = parser.parse_args()
if args.action == "train":
    train_source(args.source)
else:
    evaluate_source(args.source)
