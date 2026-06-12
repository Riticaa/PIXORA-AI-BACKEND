from gfpgan import GFPGANer
import os
import urllib.request

MODEL_DIR = "enhancement/weights"
MODEL_PATH = os.path.join(MODEL_DIR, "GFPGANv1.4.pth")

os.makedirs(MODEL_DIR, exist_ok=True)

if not os.path.exists(MODEL_PATH):
    print("Downloading GFPGAN model...")
    urllib.request.urlretrieve(
        "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
        MODEL_PATH,
    )
    print("GFPGAN model downloaded!")

restorer = GFPGANer(
    model_path=MODEL_PATH,
    upscale=2,
    arch="clean",
    channel_multiplier=2,
    bg_upsampler=None,
)

def enhance_face(image):
    _, _, output = restorer.enhance(
        image,
        has_aligned=False,
        only_center_face=False,
        paste_back=True,
    )
    return output