import argparse
from pathlib import Path
from sage.config import Config
from sage.pipeline import ReconstructionPipeline

def main():
    print("""
========================================
              VEYRA
       Reality, Reconstructed.
========================================
AI Spatial Reconstruction Engine
""")
    parser = argparse.ArgumentParser(description="VEYRA: Reality, Reconstructed. — AI Spatial Reconstruction Engine")
    parser.add_argument("--video", required=True, help="Path to input video file")
    parser.add_argument("--mode", default="environment", choices=["environment", "object"],
                        help="Reconstruction mode: 'environment' (total 3D scene) or 'object' (isolated target)")
    parser.add_argument("--target", default=None, help="Object class to isolate (e.g. car, bottle, chair). Automatically switches to object mode.")
    parser.add_argument("--output", default="output", help="Directory for output models and diagnostics")
    parser.add_argument("--max-frames", type=int, default=60, help="Maximum keyframes to sample from video")
    parser.add_argument("--max-side", type=int, default=1280, help="Max image dimension for processing")
    parser.add_argument("--near-depth", type=float, default=0.3, help="Minimum environment depth in meters")
    parser.add_argument("--far-depth", type=float, default=15.0, help="Maximum environment depth in meters")
    parser.add_argument("--voxel-size", type=float, default=0.02, help="Spatial downsampling voxel size in meters")
    parser.add_argument("--yolo-model", default="yolo11x-seg.pt", help="YOLO model path (object mode only)")
    parser.add_argument("--depth-model", default="depth-anything/Depth-Anything-V2-Small-hf")
    parser.add_argument("--no-previews", action="store_true", help="Skip turntable preview render generation")
    parser.add_argument("--no-viewer", action="store_true", help="Skip interactive HTML 3D viewer export")
    args = parser.parse_args()

    mode = args.mode
    if args.target is not None and args.mode == "environment":
        mode = "object"

    cfg = Config(
        mode=mode,
        output_dir=Path(args.output),
        max_frames=args.max_frames,
        max_side=args.max_side,
        target=args.target,
        near_depth=args.near_depth,
        far_depth=args.far_depth,
        voxel_size=args.voxel_size,
        yolo_model=args.yolo_model,
        depth_model=args.depth_model,
        render_previews=not args.no_previews,
        export_web_viewer=not args.no_viewer,
    )
    result = ReconstructionPipeline(cfg).run(Path(args.video))
    print("\n=== VEYRA RECONSTRUCTION ARTIFACTS READY ===")
    for k, v in result.items():
        print(f"  • {k.upper()}: {v}")

if __name__ == "__main__":
    main()

