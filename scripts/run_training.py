from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.train import run

if __name__ == "__main__":
    for result in run():
        print(f"{result['target']} H{result['horizon']}: {result['selected']} — test MAE {result['test']['MAE']:.2f}")
