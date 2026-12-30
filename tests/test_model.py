import torch

from dai.model import model_from_yaml
from dai.utils import load_yaml


def test_model_parameter_count_and_forward():
    cfg = load_yaml("configs/model.yaml")
    model = model_from_yaml(cfg["model"])
    assert model.num_parameters() == 99_958_400
    x = torch.randint(0, cfg["model"]["vocab_size"], (1, 8), dtype=torch.long)
    logits = model(x)
    assert logits.shape == (1, 8, cfg["model"]["vocab_size"])
