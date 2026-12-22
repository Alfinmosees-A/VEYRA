from pathlib import Path
import numpy as np
import open3d as o3d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

class PreviewRenderer:
    def __init__(self, width=800, height=800):
        self.width = width
        self.height = height

    def render_turntable(self, mesh, output_dir: Path):
        output_dir.mkdir(parents=True, exist_ok=True)
        try:
            renderer = o3d.visualization.rendering.OffscreenRenderer(self.width, self.height)
            material = o3d.visualization.rendering.MaterialRecord()
            material.shader = "defaultLit"
            renderer.scene.add_geometry("model", mesh, material)
            bbox = mesh.get_axis_aligned_bounding_box()
            center = bbox.get_center()
            extent = max(float(bbox.get_extent().max()), 1e-3)
            radius = extent * 2.6
            for deg in [0, 60, 120, 180, 240, 300]:
                a = np.deg2rad(deg)
                eye = center + np.array([radius * np.cos(a), radius * np.sin(a), radius * 0.35])
                renderer.setup_camera(50.0, center, eye, [0, 0, 1])
                img = renderer.render_to_image()
                o3d.io.write_image(str(output_dir / f"preview_{deg:03d}.png"), img)
            print("[Previews] Generated with Open3D OffscreenRenderer")
        except Exception as e:
            (output_dir / "preview_error.txt").write_text(f"{type(e).__name__}: {e}", encoding="utf-8")
            self._render_matplotlib(mesh, output_dir)

    def _render_matplotlib(self, mesh, output_dir: Path):
        try:
            vertices = np.asarray(mesh.vertices)
            triangles = np.asarray(mesh.triangles)
            if len(vertices) == 0 or len(triangles) == 0:
                return

            colors = np.asarray(mesh.vertex_colors) if len(mesh.vertex_colors) > 0 else None

            # Downsample triangles for fast rendering
            max_tri = 35000
            if len(triangles) > max_tri:
                step = len(triangles) // max_tri
                triangles = triangles[::step][:max_tri]

            # Map Y (vertical UP) to matplotlib 3D Z axis: [x, z, y]
            plot_v = np.column_stack([vertices[:, 0], vertices[:, 2], vertices[:, 1]])
            tri_verts = plot_v[triangles]
            if colors is not None and len(colors) > 0:
                raw_colors = colors[triangles].mean(axis=1)
                face_colors = np.clip(np.power(np.clip(raw_colors, 0, 1), 0.68) * 1.50, 0, 1)
            else:
                face_colors = np.full((len(triangles), 3), 0.85)
            face_colors_rgba = np.column_stack([face_colors, np.ones(len(face_colors))])

            center = plot_v.mean(axis=0)
            extent = (plot_v.max(axis=0) - plot_v.min(axis=0)).max() / 2.0 * 1.15
            xlim = (center[0] - extent, center[0] + extent)
            ylim = (center[1] - extent, center[1] + extent)
            zlim = (center[2] - extent, center[2] + extent)

            deg_list = [0, 60, 120, 180, 240, 300]
            # Render individual views
            for deg in deg_list:
                fig = plt.figure(figsize=(7, 7), dpi=100)
                ax = fig.add_subplot(111, projection='3d')
                poly = Poly3DCollection(tri_verts, facecolors=face_colors_rgba, edgecolors='k', linewidths=0.1, shade=True)
                ax.add_collection3d(poly)
                ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_zlim(*zlim)
                ax.view_init(elev=18, azim=deg)
                ax.axis('off')
                plt.tight_layout()
                fig.savefig(str(output_dir / f"preview_{deg:03d}.png"), bbox_inches='tight', pad_inches=0.1)
                plt.close(fig)

            # Render 2x3 grid
            fig, axes = plt.subplots(2, 3, figsize=(15, 10), subplot_kw={'projection': '3d'}, dpi=120)
            for idx, (ax, deg) in enumerate(zip(axes.flatten(), deg_list)):
                poly = Poly3DCollection(tri_verts, facecolors=face_colors_rgba, edgecolors='k', linewidths=0.1, shade=True)
                ax.add_collection3d(poly)
                ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_zlim(*zlim)
                ax.view_init(elev=18, azim=deg)
                ax.set_title(f"{deg} deg", fontsize=11, pad=-10)
                ax.axis('off')
            plt.suptitle("SAGE-4D Reconstructed 3D Scene (Turntable Views)", fontsize=14, y=0.96)
            plt.subplots_adjust(wspace=0.02, hspace=0.02)
            fig.savefig(str(output_dir / "preview_grid.png"), bbox_inches='tight', pad_inches=0.1)
            plt.close(fig)
            print(f"[Previews] Generated 6 views and preview_grid.png using matplotlib fallback in {output_dir}")
        except Exception as e:
            print(f"[Previews] Matplotlib rendering failed: {e}")

