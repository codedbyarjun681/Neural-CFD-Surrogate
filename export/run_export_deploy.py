import os, sys, json, torch, onnx, onnxruntime, numpy as np
sys.path.insert(0, '/home/arjun/AR projects/pinn_1')

from models.surrogate import AeroSurrogate

base = '/home/arjun/AR projects/pinn_1'
model_path = os.path.join(base, 'models', 'checkpoints', 'pinn_deploy_20260910_165407.pth')
output_dir = os.path.join(base, 'models', 'sentis')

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
    model.encoder, dummy_surface_pts, encoder_path,
    export_params=True, opset_version=14, do_constant_folding=True,
    input_names=['surface_pts'], output_names=['geometry_embedding'],
    dynamic_axes={'surface_pts': {1: 'num_points'}},
)
print("Exported encoder", flush=True)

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
        return self.head(combined)

trunk_wrapper = TrunkWrapper(model.pos_enc, model.trunk, model.fusion, model.head).to(device)
trunk_wrapper.eval()

trunk_path = os.path.join(output_dir, "trunk_deeponet.onnx")
dummy_geom_emb = torch.randn(1, 1, 512, device=device)
dummy_query_coords = torch.randn(1, 1000, 3, device=device)
torch.onnx.export(
    trunk_wrapper, (dummy_geom_emb, dummy_query_coords), trunk_path,
    export_params=True, opset_version=14, do_constant_folding=True,
    input_names=['geometry_embedding', 'query_coords'],
    output_names=['predicted_fields'],
    dynamic_axes={'query_coords': {1: 'num_queries'}, 'predicted_fields': {1: 'num_queries'}},
)
print("Exported trunk", flush=True)

# Verify parity against pytorch
ort_encoder = onnxruntime.InferenceSession(encoder_path)
ort_trunk = onnxruntime.InferenceSession(trunk_path)
ds = torch.randn(1, 2048, 3)
dq = torch.randn(1, 1000, 3)
with torch.no_grad():
    pt_emb = model.encoder(ds).unsqueeze(1)
    pt_fields = trunk_wrapper(pt_emb, dq)
onnx_emb = ort_encoder.run(None, {'surface_pts': ds.numpy()})[0]
onnx_emb_b = np.expand_dims(onnx_emb, axis=1)
onnx_fields = ort_trunk.run(None, {'geometry_embedding': onnx_emb_b, 'query_coords': dq.numpy()})[0]
print("encoder max err:", float(np.abs(pt_emb.numpy() - onnx_emb).max()), flush=True)
print("trunk   max err:", float(np.abs(pt_fields.numpy() - onnx_fields).max()), flush=True)
print("DONE: encoder.onnx + trunk_deeponet.onnx written to", output_dir, flush=True)