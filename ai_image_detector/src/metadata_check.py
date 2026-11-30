"""
STEP 0 - METADATA ANALYSIS (BASELINE)            Syllabus 4.1: "metadata analysis"
=====================================
Before any signal processing, a forensic analyst first reads the file's metadata:

  * EXIF (JPEG/TIFF): a real camera writes Make, Model, ExposureTime, FNumber, ISO ...
  * PNG text chunks : Stable Diffusion tools (e.g. AUTOMATIC1111, ComfyUI) often save the
                      prompt and settings in chunks named "parameters", "prompt", "workflow".
  * Software tag    : may name the AI tool (e.g. "DALL-E", "Midjourney", "Firefly").
  * C2PA / Content Credentials: a signed provenance record that some AI tools and
                      cameras embed (we only check whether one is present).

WHY THIS IS NOT ENOUGH (and why the project needs FFT/DCT):
  Metadata is trivial to remove or fake - uploading to WhatsApp/Instagram or one
  "Save As" usually strips it. So metadata gives an answer only sometimes; the
  frequency method looks at the pixels themselves and still works when metadata is gone.
"""
from PIL import Image
from PIL.ExifTags import TAGS

AI_KEYWORDS = ("stable diffusion", "midjourney", "dall-e", "dall·e", "firefly", "comfyui",
               "novelai", "automatic1111", "sdxl", "flux", "imagen", "generative")
CAMERA_TAGS = ("Make", "Model", "ExposureTime", "FNumber", "ISOSpeedRatings",
               "FocalLength", "DateTimeOriginal", "LensModel")


def read_metadata(path):
    """Return a dict with EXIF tags, PNG text chunks and a C2PA flag."""
    img = Image.open(path)
    exif = {}
    try:
        raw = img.getexif()
        for tag_id, value in raw.items():
            exif[TAGS.get(tag_id, str(tag_id))] = value
        for tag_id, value in raw.get_ifd(0x8769).items():     # Exif sub-IFD (camera settings)
            exif[TAGS.get(tag_id, str(tag_id))] = value
    except Exception:
        pass
    text_chunks = {k: str(v) for k, v in img.info.items() if isinstance(v, (str, bytes))}
    with open(path, "rb") as fh:
        data = fh.read()
    has_c2pa = b"c2pa" in data or b"jumb" in data
    return {"format": img.format, "exif": exif, "text": text_chunks, "c2pa": has_c2pa}


def metadata_verdict(path):
    """Simple rule-based verdict: 'AI signature found' / 'camera metadata found' / 'inconclusive'."""
    md = read_metadata(path)
    blob = " ".join([str(v) for v in md["exif"].values()] +
                    list(md["text"].keys()) + list(md["text"].values())).lower()
    camera = [t for t in CAMERA_TAGS if t in md["exif"]]

    if any(k in blob for k in AI_KEYWORDS) or "parameters" in md["text"] or "prompt" in md["text"]:
        verdict = "AI-GENERATED (generator signature in metadata)"
    elif len(camera) >= 2:
        verdict = "LIKELY REAL (camera metadata present: " + ", ".join(camera) + ")"
    else:
        verdict = "INCONCLUSIVE (no useful metadata -> need pixel/frequency analysis)"
    note = "  [C2PA content credentials present]" if md["c2pa"] else ""
    return verdict + note, md
