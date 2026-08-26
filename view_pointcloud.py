"""Open a generated PLY point cloud with Open3D."""

import argparse
from pathlib import Path

import open3d as o3d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cloud", type=Path)
    args = parser.parse_args()
    if not args.cloud.is_file():
        raise FileNotFoundError(args.cloud)
    cloud = o3d.io.read_point_cloud(str(args.cloud))
    if cloud.is_empty():
        raise ValueError(f"Point cloud has no vertices: {args.cloud}")
    print(f"points: {len(cloud.points)}")
    print("coordinate system: +X right, +Y down, +Z forward; close the window to exit")
    axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2)
    o3d.visualization.draw_geometries(
        [cloud, axes],
        window_name="Gemini 335L RAFT-Stereo point cloud",
        width=1280,
        height=720,
    )


if __name__ == "__main__":
    main()
