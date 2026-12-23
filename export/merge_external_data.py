import os, onnx
from onnx.external_data_helper import load_external_data_for_model, convert_model_to_external_data

base = '/home/arjun/AR projects/pinn_1/models/sentis'
for name in ['encoder.onnx', 'trunk_deeponet.onnx']:
    p = os.path.join(base, name)
    m = onnx.load(p, load_external_data=True)
    # Now save WITHOUT external data: weights are already loaded into the proto
    # (load_external_data=True populated the tensors), so a plain save embeds inline.
    out = os.path.join(base, name)
    onnx.save(m, out, save_as_external_data=False)
    print(f'merged {name} -> self-contained, size={os.path.getsize(out)} bytes', flush=True)

# Remove the now-unneeded external .data files
for suffix in ['encoder.onnx.data', 'trunk_deeponet.onnx.data']:
    p = os.path.join(base, suffix)
    if os.path.exists(p):
        os.remove(p)
        print('removed', suffix, flush=True)