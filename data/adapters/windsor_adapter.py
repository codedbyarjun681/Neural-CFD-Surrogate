import os
import numpy as np
import pandas as pd
import pyvista as pv


FIELD_NAMES = ['pMean', 'Cp', 'yPlus', 'wss_x', 'wss_y', 'wss_z']


def load_run(run_dir: str) -> dict:
    run_id = os.path.basename(run_dir.rstrip('/'))
    idx = run_id.split('_')[-1]

    mesh_path = os.path.join(run_dir, f"boundary_{idx}.vtu")
    force_path = os.path.join(run_dir, f"force_mom_{idx}.csv")
    geo_path = os.path.join(run_dir, f"geo_parameters_{idx}.csv")

    mesh = pv.read(mesh_path)
    # Convert point data to cell data for consistency
    if hasattr(mesh, 'point_data_to_cell_data'):
        mesh = mesh.point_data_to_cell_data(pass_point_data=True)
    # Ensure normals exist
    if 'Normals' not in mesh.cell_data:
        mesh = mesh.compute_normals(cell_normals=True, point_normals=False, consistent_normals=False)
    normals = mesh.cell_data['Normals'].astype(np.float32)
    areas = mesh.compute_cell_sizes().cell_data['Area'].astype(np.float32)
    cell_centers = mesh.cell_centers().points.astype(np.float32)

    # Use actual surface points for encoder when available
    surface_pts = mesh.points.astype(np.float32)

    cp = mesh.cell_data.get('cpavg', np.zeros(cell_centers.shape[0])).astype(np.float32)
    yplus = mesh.cell_data.get('yplusavg', np.zeros(cell_centers.shape[0])).astype(np.float32)
    p = np.zeros_like(cp)
    wss_x = np.zeros_like(cp)
    wss_y = np.zeros_like(cp)
    wss_z = np.zeros_like(cp)

    fields = np.column_stack([p, cp, yplus, wss_x, wss_y, wss_z])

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
        'dataset': 'windsor',
        'surface_pts': surface_pts,
        'query_pts': cell_centers,
        'surface_normals': normals,
        'cell_areas': areas,
        'fields': fields,
        'field_names': FIELD_NAMES,
        'fields_available': [False, True, True, False, False, False],
        'forces': forces,
        'geo_meta': geo_meta,
    }
