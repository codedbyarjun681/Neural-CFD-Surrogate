import torch
import torch.nn as nn

def compute_physics_loss(pred_fields: torch.Tensor, surface_normals: torch.Tensor, field_mask: torch.Tensor) -> torch.Tensor:
    """
    Computes a physically defensible constraint based on available fields.
    Since we predict pressure and wall shear stress, and these act on the surface,
    we can enforce that the pressure gradient along the normal should balance the 
    normal component of the viscous stress in the fluid (simplified wall constraint).
    For now, as a basic constraint given only surface fields, we penalize 
    unphysical wall shear stress directions (WSS should be orthogonal to the surface normal).
    
    Fields: 0: pMean, 1: Cp, 2: yPlus, 3: wss_x, 4: wss_y, 5: wss_z
    """
    # Normalize normals to unit length for consistent dot product
    surface_normals = torch.nn.functional.normalize(surface_normals, dim=-1, eps=1e-8)
    
    # Extract predicted WSS
    pred_wss_x = pred_fields[..., 3]
    pred_wss_y = pred_fields[..., 4]
    pred_wss_z = pred_fields[..., 5]
    
    pred_wss = torch.stack([pred_wss_x, pred_wss_y, pred_wss_z], dim=-1)
    
    # Check if WSS is available for this batch (mask 3, 4, 5)
    # If not, return 0 loss
    has_wss = field_mask[:, 3] * field_mask[:, 4] * field_mask[:, 5]
    
    if has_wss.sum() == 0:
        return torch.zeros((), device=pred_fields.device, requires_grad=True)
    
    # WSS should be tangent to the surface, so dot product with normal should be 0
    dot_product = (pred_wss * surface_normals).sum(dim=-1)
    
    # Mean squared error of the dot product (weighted by mask)
    loss = (dot_product ** 2) * has_wss.unsqueeze(1)
    
    return loss.sum() / (has_wss.sum() * pred_wss.shape[1] + 1e-8)
