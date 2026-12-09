# Converts a checkpoint written during training (<output_dir>/eval/training_<it>/{teacher,student}_checkpoint.pth)
# into a plain state_dict of codi.models.vision_transformer.vit_{small,base,large} (heads dropped, blocks un-chunked).
#
#   python scripts/export_backbone.py OUTPUT_DIR/eval/training_999999/teacher_checkpoint.pth codi_vitl14.pth

import argparse
import re

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", help="teacher_checkpoint.pth or student_checkpoint.pth")
    parser.add_argument("output", help="where to write the backbone state_dict")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    (key,) = [k for k in ("teacher", "student") if k in ckpt]
    state_dict = {}
    for k, v in ckpt[key].items():
        if not k.startswith("backbone."):
            continue
        k = k[len("backbone."):]
        # blocks.<chunk>.<block>.* -> blocks.<block>.* (block indices are global within chunks)
        k = re.sub(r"^blocks\.\d+\.(\d+)\.", r"blocks.\1.", k)
        state_dict[k] = v
    torch.save(state_dict, args.output)
    print(f"saved {len(state_dict)} {key} backbone tensors to {args.output}")


if __name__ == "__main__":
    main()
