Face recognition model for image-based attendance system.

Structure:

- src/: model, dataset, training script
- configs/: default training/data config
- requirements.txt: libraries to install

How to train (example):

1. Prepare dataset in `./data` with one subfolder per person.
2. Install dependencies (prefer a virtual env):
   pip install -r requirements.txt
3. Train:
   python -m src.train --config configs/default.yaml

Outputs:

- checkpoints/best.pth: saved model checkpoint (state_dict + config)

Notes:

- This repository only contains model-related code. Integrate the checkpoint into your application elsewhere for inference.
