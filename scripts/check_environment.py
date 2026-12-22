import sys
print("Python:",sys.version)
mods=["torch","open3d","cv2","ultralytics","transformers"]
for name in mods:
    try:
        m=__import__(name); print(f"{name}:",getattr(m,"__version__","ok"))
    except Exception as e: print(f"{name} ERROR:",repr(e))
try:
    import torch
    print("CUDA available:",torch.cuda.is_available())
    print("Torch CUDA build:",torch.version.cuda)
    if torch.cuda.is_available(): print("GPU:",torch.cuda.get_device_name(0))
except Exception: pass
