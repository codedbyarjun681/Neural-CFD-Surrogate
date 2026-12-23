import os
import json
import torch
import onnx
import onnxruntime
import numpy as np
from models.surrogate import AeroSurrogate

def export_onnx(model_path: str, output_dir: str = "models/sentis"):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device('cpu')

    model = AeroSurrogate()
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    encoder_path = os.path.join(output_dir, "encoder.onnx")
    dummy_surface_pts = torch.randn(1, 2048, 3, device=device)

    torch.onnx.export(
        model.encoder,
        dummy_surface_pts,
        encoder_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=['surface_pts'],
        output_names=['geometry_embedding'],
        dynamic_axes={'surface_pts': {1: 'num_points'}},
        dynamo=False
    )

    print(f"Exported encoder to {encoder_path}")

    class TrunkWrapper(torch.nn.Module):
        def __init__(self, pos_enc, trunk, fusion, head):
            super().__init__()
            self.pos_enc = pos_enc
            self.trunk = trunk
            self.fusion = fusion
            self.head = head

        def forward(self, geom_emb, query_coords):
            encoded_coords = self.pos_enc(query_coords)
            spatial_emb = self.trunk(encoded_coords)
            combined = self.fusion(geom_emb, spatial_emb)
            out = self.head(combined)
            return out

    trunk_wrapper = TrunkWrapper(model.pos_enc, model.trunk, model.fusion, model.head).to(device)
    trunk_wrapper.eval()

    trunk_path = os.path.join(output_dir, "trunk_deeponet.onnx")
    dummy_geom_emb = torch.randn(1, 1, 512, device=device)
    dummy_query_coords = torch.randn(1, 1000, 3, device=device)

    torch.onnx.export(
        trunk_wrapper,
        (dummy_geom_emb, dummy_query_coords),
        trunk_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=['geometry_embedding', 'query_coords'],
        output_names=['predicted_fields'],
        dynamic_axes={'query_coords': {1: 'num_queries'}, 'predicted_fields': {1: 'num_queries'}},
        dynamo=False
    )
    print(f"Exported trunk to {trunk_path}")

    verify_onnx(model, trunk_wrapper, encoder_path, trunk_path)

def verify_onnx(pytorch_model, pytorch_trunk, encoder_path, trunk_path, output_json="validation/onnx_verification.json"):
    dummy_surface_pts = torch.randn(1, 2048, 3)
    dummy_query_coords = torch.randn(1, 2048, 3)

    with torch.no_grad():
        pt_emb = pytorch_model.encoder(dummy_surface_pts)
        pt_emb_formatted = pt_emb.unsqueeze(1)
        pt_fields = pytorch_trunk(pt_emb_formatted, dummy_query_coords)

    ort_encoder = onnxruntime.InferenceSession(encoder_path)
    ort_trunk = onnxruntime.InferenceSession(trunk_path)

    onnx_emb = ort_encoder.run(
        None,
        {'surface_pts': dummy_surface_pts.numpy()}
    )[0]

    onnx_emb_formatted = np.expand_dims(onnx_emb, axis=1)

    onnx_fields = ort_trunk.run(
        None,
        {
            'geometry_embedding': onnx_emb_formatted,
            'query_coords': dummy_query_coords.numpy()
        }
    )[0]

    emb_diff = np.abs(pt_emb.numpy() - onnx_emb)
    field_diff = np.abs(pt_fields.numpy() - onnx_fields)

    results = {
        'encoder_max_err': float(np.max(emb_diff)),
        'encoder_mean_err': float(np.mean(emb_diff)),
        'trunk_max_err': float(np.max(field_diff)),
        'trunk_mean_err': float(np.mean(field_diff))
    }

    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    with open(output_json, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"ONNX Verification: Max Error={results['trunk_max_err']:.6e}")
    print(f"Verification results saved to {output_json}")

if __name__ == '__main__':
    export_onnx("models/checkpoints/pinn_deploy_20260910_165407.pth")