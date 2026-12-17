import torch
from morphology import FlowerModel, score_candidates

x = torch.randn(4, 3, 112, 112)
for name in ('control','type','parts','ssl','teacher','pairs','rerank','combined','catalog'):
    model = FlowerModel(name, 6).eval()
    with torch.no_grad():
        logits, features, kind = model(x)
        assert logits.shape == (4,30) and features.shape == (4,256)
        if name in ('type','combined'):
            assert kind.shape == (4,6)
        if name in ('rerank','combined'):
            assert score_candidates(model, features, logits.topk(3).indices).shape == (4,3)
