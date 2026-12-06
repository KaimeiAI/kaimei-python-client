"""Other tools' APIs on Kaimei, so moving to Kaimei is a one-line change.

- :mod:`kaimei.compat.wandb`: ``import kaimei.compat.wandb as wandb`` runs a W&B script on Kaimei; its
  ``install()`` also catches libraries that import ``wandb`` themselves (the Hugging Face trainer with
  ``report_to="wandb"``). ``tee=True`` keeps writing to W&B as well.

Nothing here imports the other tool unless ``tee`` asks for it.
"""
