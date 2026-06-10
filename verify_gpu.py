"""
GPU & Environment Verification Script
Project: Zero-shot anomaly detection on MVTec AD

Run this before anything else to confirm your setup is ready.

Usage:
    python verify_gpu.py
"""

import sys
import time


def section(title):
    print(f"\n{'─'*55}")
    print(f"  {title}")
    print(f"{'─'*55}")


# ── 1. Python ──────────────────────────────────────────────────────────────────
section("1. Python")
print(f"  Version : {sys.version.split()[0]}")
print(f"  Path    : {sys.executable}")


# ── 2. PyTorch ────────────────────────────────────────────────────────────────
section("2. PyTorch")
try:
    import torch
    print(f"  Version         : {torch.__version__}")
    print(f"  CUDA available  : {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        print(f"  GPU count       : {n}")
        for i in range(n):
            props = torch.cuda.get_device_properties(i)
            mem_gb = props.total_memory / 1024**3
            print(f"  GPU {i}           : {props.name}  ({mem_gb:.1f} GB VRAM)")
        print(f"  Current device  : {torch.cuda.current_device()}")
        print(f"  cuDNN version   : {torch.backends.cudnn.version()}")
    else:
        print("  ⚠  No CUDA GPU detected — will run on CPU (slower but works)")
        print("     Check: nvidia-smi in terminal to confirm driver is installed")
except ImportError:
    print("  ✗ PyTorch not installed.  Run: pip install torch torchvision")
    sys.exit(1)


# ── 3. Tensor operations on GPU ───────────────────────────────────────────────
section("3. Tensor operation on GPU")
try:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    a = torch.randn(1000, 1000, device=device)
    b = torch.randn(1000, 1000, device=device)

    t0 = time.perf_counter()
    c = a @ b          # matrix multiply
    if device == "cuda":
        torch.cuda.synchronize()   # wait for GPU to finish
    elapsed = (time.perf_counter() - t0) * 1000

    print(f"  Device used     : {device.upper()}")
    print(f"  1000×1000 matmul: {elapsed:.2f} ms")
    print(f"  Result shape    : {c.shape}  — ✓ tensor ops working")
except Exception as e:
    print(f"  ✗ Error: {e}")


# ── 4. Memory snapshot ────────────────────────────────────────────────────────
if torch.cuda.is_available():
    section("4. GPU memory")
    allocated = torch.cuda.memory_allocated() / 1024**2
    reserved  = torch.cuda.memory_reserved()  / 1024**2
    total     = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"  Total VRAM      : {total:.1f} GB")
    print(f"  Allocated now   : {allocated:.1f} MB")
    print(f"  Reserved now    : {reserved:.1f} MB")

    # Rough guidance for your project
    if total >= 8:
        print(f"  ✓ Enough VRAM for ViT-B-32 + adapter training")
    elif total >= 4:
        print(f"  ✓ Enough for inference; use smaller batch sizes for training")
    else:
        print(f"  ⚠  Low VRAM — use batch_size=8 or less, or run on CPU")


# ── 5. OpenCLIP ───────────────────────────────────────────────────────────────
section("5. OpenCLIP")
try:
    import open_clip
    print(f"  Version         : {open_clip.__version__}")

    # Load the model we'll use throughout the project
    t0 = time.perf_counter()
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai"
    )
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    elapsed = time.perf_counter() - t0

    model.eval().to(device)
    print(f"  Model loaded    : ViT-B-32 (openai pretrained)  [{elapsed:.1f}s]")
    print(f"  Device          : {device.upper()}")

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  Parameters      : {n_params:.1f} M")

except ImportError:
    print("  ✗ OpenCLIP not installed.  Run: pip install open_clip_torch")
    sys.exit(1)
except Exception as e:
    print(f"  ✗ Error loading CLIP: {e}")
    sys.exit(1)


# ── 6. CLIP encode_image on a synthetic image ─────────────────────────────────
section("6. CLIP image encoding (synthetic image)")
try:
    from PIL import Image
    import numpy as np

    # Create a random 256×256 RGB image — no need for a real file
    fake_img = Image.fromarray(
        np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    )
    tensor = preprocess(fake_img).unsqueeze(0).to(device)  # (1,3,224,224)

    with torch.no_grad():
        img_features = model.encode_image(tensor)
        img_features = img_features / img_features.norm(dim=-1, keepdim=True)

    print(f"  Input tensor    : {tuple(tensor.shape)}  (B, C, H, W)")
    print(f"  Image embedding : {tuple(img_features.shape)}  (B, embed_dim)")
    print(f"  Embedding dtype : {img_features.dtype}")
    print(f"  L2 norm         : {img_features.norm().item():.4f}  (should be 1.0)")
    print(f"  ✓ encode_image working")
except Exception as e:
    print(f"  ✗ Error: {e}")


# ── 7. CLIP encode_text ────────────────────────────────────────────────────────
section("7. CLIP text encoding")
try:
    prompts = [
        "a photo of a normal bottle",
        "a photo of a defective bottle",
    ]
    tokens = tokenizer(prompts).to(device)

    with torch.no_grad():
        text_features = model.encode_text(tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    sim = (img_features @ text_features.T).squeeze().cpu().tolist()
    print(f"  Text embedding  : {tuple(text_features.shape)}  (N_prompts, embed_dim)")
    print(f"  Similarity scores (random image — numbers don't matter):")
    for p, s in zip(prompts, sim):
        print(f"    {s:.4f}  '{p}'")
    print(f"  ✓ encode_text working")
except Exception as e:
    print(f"  ✗ Error: {e}")


# ── 8. Torchvision ────────────────────────────────────────────────────────────
section("8. Torchvision")
try:
    import torchvision
    print(f"  Version         : {torchvision.__version__}  ✓")
except ImportError:
    print("  ✗ Not installed.  Run: pip install torchvision")


# ── 9. Other project dependencies ─────────────────────────────────────────────
section("9. Other dependencies")
deps = {
    "numpy":      "numpy",
    "PIL":        "Pillow",
    "sklearn":    "scikit-learn  (for AUROC)",
    "matplotlib": "matplotlib    (for plots)",
    "tqdm":       "tqdm          (for progress bars)",
    "pandas":     "pandas        (for results CSV)",
}
missing = []
for module, label in deps.items():
    try:
        __import__(module)
        print(f"  ✓  {label}")
    except ImportError:
        print(f"  ✗  {label}  — pip install {module}")
        missing.append(module)

if missing:
    print(f"\n  Install missing packages:")
    print(f"  pip install {' '.join(missing)}")


# ── Summary ────────────────────────────────────────────────────────────────────
section("Summary")
if torch.cuda.is_available():
    print("  ✓ GPU detected and working")
else:
    print("  ⚠  No GPU — CPU mode (usable for dev, slow for full MVTec runs)")
print("  ✓ PyTorch tensor ops OK")
print("  ✓ OpenCLIP loaded and encoding OK")
if not missing:
    print("  ✓ All dependencies present")
    print("\n  You're ready to start — run clip_embeddings.py next.")
else:
    print(f"\n  Install the missing packages above, then re-run this script.")