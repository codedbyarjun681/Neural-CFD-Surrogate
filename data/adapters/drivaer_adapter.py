import os
import numpy as np
import pandas as pd
import pyvista as pv


FIELD_NAMES = ['pMean', 'Cp', 'yPlus', 'wss_x', 'wss_y', 'wss_z']


def load_run(run_dir: str) -> dict:
    run_id = os.path.basename(run_dir.rstrip('/'))
    idx = run_id.split('_')[-1]

    mesh_path = os.path.join(run_dir, f"boundary_{idx}.vtp")
    force_path = os.path.join(run_dir, f"force_mom_{idx}.csv")
    geo_path = os.path.join(run_dir, f"geo_parameters_{idx}.csv")

    mesh = pv.read(mesh_path)
    mesh = mesh.compute_normals(cell_normals=True, point_normals=False, consistent_normals=False)
    normals = mesh.cell_data['Normals'].astype(np.float32)
    areas = mesh.compute_cell_sizes().cell_data['Area'].astype(np.float32)
    cell_centers = mesh.cell_centers().points.astype(np.float32)

    p = mesh.cell_data['pMeanTrim'].astype(np.float32)
    cp = mesh.cell_data['CpMeanTrim'].astype(np.float32)
    wss = mesh.cell_data['wallShearStressMeanTrim'].astype(np.float32)
    yplus = np.zeros_like(p)

    fields = np.column_stack([p, cp, yplus, wss[:, 0], wss[:, 1], wss[:, 2]])

    # Prefer actual mesh points for encoder; fallback to cell centres
    surface_pts = mesh.points.astype(np.float32) if mesh.n_points > 0 else cell_centers

    df_force = pd.read_csv(force_path)
    forces = {
        'cd': float(df_force['Cd'].iloc[0]) if 'Cd' in df_force.columns else float('nan'),
        'cl': float(df_force['Cl'].iloc[0]) if 'Cl' in df_force.columns else float('nan'),
        'cs': float(df_force['Cs'].iloc[0]) if 'Cs' in df_force.columns else float('nan'),
    }

    df_geo = pd.read_csv(geo_path)
    geo_meta = {col: float(df_geo[col].iloc[0]) for col in df_geo.columns}

    return {
        'run_id': run_id,
        'dataset': 'drivaer',
        'surface_pts': surface_pts,
        'query_pts': cell_centers,
        'surface_normals': normals,
        'cell_areas': areas,
        'fields': fields,
        'field_names': FIELD_NAMES,
        'fields_available': [True, True, False, True, True, True],
        'forces': forces,
        'geo_meta': geo_meta,
    }
