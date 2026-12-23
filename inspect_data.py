import pyvista as pv
import sys
ahmed_vtp = "/home/arjun/AR projects/pinn_1/data/ahmed/run_1/boundary_1.vtp"
windsor_vtu = "/home/arjun/AR projects/pinn_1/data/raw/windsor/run_1/boundary_1.vtu"
drivaer_vtp = "/home/arjun/AR projects/pinn_1/data/raw/drivaer/run_1/boundary_1.vtp"
print("=== AHMEDML ===")
mesh = pv.read(ahmed_vtp)
print("n_points:", mesh.n_points)
print("n_cells:", mesh.n_cells)
print("bounds:", mesh.bounds)
print("cell_data keys:", list(mesh.cell_data.keys()))
print("point_data keys:", list(mesh.point_data.keys()))
for k in mesh.cell_data.keys():
    arr = mesh.cell_data[k]
    print(f"  cell[{k}]: shape={arr.shape} dtype={arr.dtype} min={arr.min():.4f} max={arr.max():.4f}")
del mesh
print("=== WINDSORML ===")
mesh = pv.read(windsor_vtu)
print("n_points:", mesh.n_points)
print("n_cells:", mesh.n_cells)
print("bounds:", mesh.bounds)
print("cell_data keys:", list(mesh.cell_data.keys()))
print("point_data keys:", list(mesh.point_data.keys()))
for k in mesh.cell_data.keys():
    arr = mesh.cell_data[k]
    if arr.ndim == 1:
        print(f"  cell[{k}]: shape={arr.shape} dtype={arr.dtype} min={arr.min():.4f} max={arr.max():.4f}")
    else:
        print(f"  cell[{k}]: shape={arr.shape} dtype={arr.dtype}")
del mesh
print("=== DRIVAERML ===")
mesh = pv.read(drivaer_vtp)
print("n_points:", mesh.n_points)
print("n_cells:", mesh.n_cells)
print("bounds:", mesh.bounds)
print("cell_data keys:", list(mesh.cell_data.keys()))
print("point_data keys:", list(mesh.point_data.keys()))
for k in mesh.cell_data.keys():
    arr = mesh.cell_data[k]
    if arr.ndim == 1:
        print(f"  cell[{k}]: shape={arr.shape} dtype={arr.dtype} min={arr.min():.4f} max={arr.max():.4f}")
    else:
        print(f"  cell[{k}]: shape={arr.shape} dtype={arr.dtype}")
del mesh
