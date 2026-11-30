# Allow direct execution as python scripts/<name>.py from the repository root.
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

# CaptionGen.py
# ----------------------------------------
# Utilizes a Vision-Language Model to generate captions based on cropped images and annotations.
# ----------------------------------------

import json
import os
import torch
import argparse
import tarfile
from pathlib import Path
from io import BytesIO
from typing import Optional

from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, AutoModelForImageTextToText

from utils.caption_utils import caption_generate
from utils.img_utils import resize_with_aspect_ratio
from utils.metadata_utils import sync_jsonl_fields_to_metadata

class UniversalCaptioner:
    """A smart captioner that infers data_root and tar_path from the JSONL location."""
    def __init__(self, model_id: str, PROMPT: str, SYSTEM: str, device: str = "auto",
                 *, revision: Optional[str] = None, disable_thinking: bool = False):
        print(f"[INFO] Loading model: {model_id}")
        self.processor = AutoProcessor.from_pretrained(model_id, revision=revision, trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, 
            revision=revision,
            dtype=torch.bfloat16, 
            device_map=device,
            trust_remote_code=True
        ).eval()
        self.prompt = PROMPT
        self.system = SYSTEM
        self.model_id = model_id
        self.revision = revision
        self.disable_thinking = disable_thinking
        self.tar_handle: Optional[tarfile.TarFile] = None

    def load_image(self, rel_path: str, data_root: Path) -> Image.Image:
        """Attempts to load from an auto-detected TAR first, then falls back to disk."""
        if self.tar_handle:
            try:
                member = self.tar_handle.getmember(rel_path)
                return Image.open(BytesIO(self.tar_handle.extractfile(member).read())).convert("RGB")
            except (KeyError, AttributeError):
                pass
        
        # Fallback to local file system: data_root / image_path
        img_path = data_root / rel_path
        return Image.open(img_path).convert("RGB")

    def clean_caption(self, text: str) -> str:
        """Extracts the first factual sentence from model output."""
        if "assistant" in text.lower():
            text = text.split("assistant")[-1]
        return text.strip().split("\n")[0].strip()

    def process(
        self,
        jsonl_path_str: str,
        metadata_json_path: str = None,
        regenerate: bool = False,
        use_label: bool = True,
        asset_root: Optional[Path] = None
    ):
        # 1. Automatic Path Inference
        jsonl_path = Path(jsonl_path_str).resolve()
        data_root = asset_root.resolve() if asset_root is not None else jsonl_path.parent
        print(f"[INFO] Target JSONL: {jsonl_path}")
        print(f"[INFO] Inferred Data Root: {data_root}")

        # 2. Automatic TAR Detection (looks for any .tar file in the same folder)
        tar_files = list(data_root.glob("*.tar"))
        if tar_files:
            # Prioritize a tar file that contains 'image' in the name if multiple exist
            selected_tar = next((t for t in tar_files if "image" in t.name.lower()), tar_files[0])
            print(f"[INFO] TAR archive detected: {selected_tar.name}")
            self.tar_handle = tarfile.open(selected_tar, "r")

        # 3. Checkpoint Setup
        tmp_path = jsonl_path.with_suffix(".jsonl.tmp")
        processed_count = 0
        if regenerate and tmp_path.exists():
            tmp_path.unlink()
        if tmp_path.exists():
            with open(tmp_path, "r", encoding="utf-8") as f:
                processed_count = sum(1 for _ in f)
            print(f"[INFO] Resuming from record {processed_count}")

        with open(jsonl_path, "r", encoding="utf-8") as f:
            all_lines = f.readlines()

        # 4. Main Processing Loop
        with open(tmp_path, "a", encoding="utf-8") as out_f:
            for i, line in enumerate(tqdm(all_lines[processed_count:], desc="Captioning"), start=processed_count):
                record = json.loads(line)
                
                # Skip if already captioned
                if record.get("caption") and not regenerate:
                    out_f.write(json.dumps(record) + "\n")
                    continue

                try:
                    img = self.load_image(record["image_path"], data_root)
                    resized_img = resize_with_aspect_ratio(img, 256)
                    
                    context = (
                        f"Target object category: {record.get('label', 'object')}."
                        if use_label else ""
                    )
                    raw_out = caption_generate(
                        context, self.prompt, self.system, resized_img, self.processor,
                        self.model, disable_thinking=self.disable_thinking)
                    record["caption"] = self.clean_caption(raw_out)
                    
                except Exception as e:
                    print(f"\n[ERROR] Failed at {record.get('image_path')}: {e}")
                    record["caption"] = "" 

                out_f.write(json.dumps(record) + "\n")
                if i % 20 == 0: out_f.flush()

        # 5. Finalize
        if self.tar_handle: self.tar_handle.close()
        os.replace(tmp_path, jsonl_path)
        print(f"[SUCCESS] Updated {jsonl_path.name}")

        if metadata_json_path:
            sync_jsonl_fields_to_metadata(
                metadata_json_path,
                jsonl_path,
                fields=("caption",),
                top_level_updates={
                    "caption_generation": {
                        "model": self.model_id,
                        "revision": self.revision,
                        "prompt": self.prompt,
                        "system": self.system,
                        "use_label": use_label
                    }
                },
                clear_unmatched_fields=regenerate
            )
            print(f"[SUCCESS] Updated metadata: {metadata_json_path}")

def main():
    PROMPT = (
        "Describe only the target object in one factual sentence. "
        "Describe its visible shape, approximate scale, orientation, and "
        "distinctive structure. Mention color only when it is clearly visible. "
        "Do not mention the image, photo, scene, background, camera, or crop. "
        "Do not infer motion, speed, intent, or hidden attributes. "
        "If an attribute is uncertain, omit it."
    )
    SYSTEM = (
        "You generate one concise factual sentence about the specified road "
        "object. Follow every constraint exactly and do not add scene context."
    )

    parser = argparse.ArgumentParser(description="Smart VLM Captioner")
    parser.add_argument("--jsonl_path", required=True, help="Path to the JSONL file")
    parser.add_argument("--asset-root", type=Path, help="Root for manifest image paths")
    parser.add_argument("--metadata_json", type=str,
                        help="Optional complete metadata JSON to update with captions")
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct", help="Pretrained model ID")
    models.add_argument("--paper-27b", action="store_true",
                        help="Use the pinned Fig. 15 model and category-agnostic prompt")
    parser.add_argument("--regenerate", action="store_true",
                        help="Regenerate captions even when they already exist")
    parser.add_argument("--no-label", action="store_true",
                        help="Generate captions from images without a category label hint")
    args = parser.parse_args()

    model_id, revision = args.model, None
    if args.paper_27b:
        model_id = "Qwen/Qwen3.8-27B"
        revision = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
        PROMPT = PROMPT.replace("one factual sentence", "one factual English sentence", 1)
    worker = UniversalCaptioner(model_id=model_id, PROMPT=PROMPT, SYSTEM=SYSTEM,
                                revision=revision, disable_thinking=args.paper_27b)
    worker.process(args.jsonl_path, args.metadata_json, args.regenerate,
                   use_label=not (args.no_label or args.paper_27b), asset_root=args.asset_root)

if __name__ == "__main__":
    main()
