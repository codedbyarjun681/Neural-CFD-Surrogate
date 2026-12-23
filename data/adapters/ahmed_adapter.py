import os
import numpy as np
import pandas as pd
import pyvista as pv


FIELD_NAMES = ['pMean', 'Cp', 'yPlus', 'wss_x', 'wss_y', 'wss_z']


def load_run(run_dir: str) -> dict:
    run_id = os.path.basename(run_dir.rstrip('/'))
    idx = run_id.split('_')[-1]

    mesh_path = os.path.join(run_dir, f"boundary_{idx}.vtp")
    stl_path = os.path.join(run_dir, f"ahmed_{idx}.stl")
    force_path = os.path.join(run_dir, f"force_mom_{idx}.csv")
    geo_path = os.path.join(run_dir, f"geo_parameters_{idx}.csv")

    mesh = pv.read(mesh_path)
    mesh = mesh.compute_normals(cell_normals=True, point_normals=False, consistent_normals=False)
    cell_centers = mesh.cell_centers().points.astype(np.float32)
    normals = mesh.cell_data['Normals'].astype(np.float32)
    areas = mesh.compute_cell_sizes().cell_data['Area'].astype(np.float32)
    full_surface_area = float(areas.sum())

    p = mesh.cell_data['pMean'].astype(np.float32)
    cp = mesh.cell_data['static(p)_coeffMean'].astype(np.float32)
    yplus = mesh.cell_data['yPlusMean'].astype(np.float32)
    wss = mesh.cell_data['wallShearStressMean'].astype(np.float32)

    fields = np.column_stack([p, cp, yplus, wss[:, 0], wss[:, 1], wss[:, 2]])

    surface_mesh = pv.read(stl_path) if os.path.exists(stl_path) else mesh
    surface_pts = surface_mesh.points.astype(np.float32)

    df_force = pd.read_csv(force_path)
    forces = {
        'cd': float(df_force['cd'].iloc[0]) if 'cd' in df_force.columns else float('nan'),
        'cl': float(df_force['cl'].iloc[0]) if 'cl' in df_force.columns else float('nan'),
        'cs': float(df_force['cs'].iloc[0]) if 'cs' in df_force.columns else float('nan'),
    }

    df_geo = pd.read_csv(geo_path)
    geo_meta = {col: float(df_geo[col].iloc[0]) for col in df_geo.columns}

    return {
        'run_id': run_id,
        'dataset': 'ahmed',
        'surface_pts': surface_pts,
        'query_pts': cell_centers,
        'surface_normals': normals,
        'cell_areas': areas,
        'full_surface_area': full_surface_area,
        'fields': fields,
        'field_names': FIELD_NAMES,
        'fields_available': [True, True, True, True, True, True],
        'forces': forces,
        'geo_meta': geo_meta,
    }
