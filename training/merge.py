"""Merge a LoRA adapter into the base model so vLLM can load it.

    python -m training.merge runs/grpo/main/final runs/grpo/main/merged
"""

import sys

from eval.baseline import MODEL, REVISION


def main(adapter: str, out: str) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16)
    PeftModel.from_pretrained(base, adapter).merge_and_unload().save_pretrained(out)
    AutoTokenizer.from_pretrained(MODEL, revision=REVISION).save_pretrained(out)
    print(f"merged model written to {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
