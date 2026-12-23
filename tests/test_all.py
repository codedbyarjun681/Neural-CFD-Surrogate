import os
import torch
import numpy as np

def test_imports():
    from data.dataset import AeroDataset
    from data.sampling.surface_sampler import sample_surface
    from data.normalization import Normalizer
    from models.surrogate import AeroSurrogate
    from models.encoder import PointNetEncoder
    from models.trunk import SpatialTrunk
    from physics.losses import compute_physics_loss
    assert True

def test_encoder_forward():
    from models.encoder import PointNetEncoder
    model = PointNetEncoder()
    dummy_input = torch.randn(2, 2048, 3)
    out = model(dummy_input)
    assert out.shape == (2, 512)

def test_trunk_forward():
    from models.trunk import SpatialTrunk
    model = SpatialTrunk()
    dummy_input = torch.randn(2, 1000, 3)
    out = model(dummy_input)
    assert out.shape == (2, 1000, 512)

def test_surrogate_forward():
    from models.surrogate import AeroSurrogate
    model = AeroSurrogate()
    dummy_surf = torch.randn(2, 2048, 3)
    dummy_query = torch.randn(2, 1000, 3)
    out = model(dummy_surf, dummy_query)
    assert out.shape == (2, 1000, 6)

def test_physics_loss():
    from physics.losses import compute_physics_loss
    pred_fields = torch.randn(2, 1000, 6)
    normals = torch.randn(2, 1000, 3)
    normals = normals / torch.norm(normals, dim=-1, keepdim=True)
    mask = torch.ones(2, 6)
    loss = compute_physics_loss(pred_fields, normals, mask)
    assert isinstance(loss.item(), float)
    
if __name__ == "__main__":
    print("Running basic unit tests...")
    test_imports()
    test_encoder_forward()
    test_trunk_forward()
    test_surrogate_forward()
    test_physics_loss()
    print("All tests passed.")
