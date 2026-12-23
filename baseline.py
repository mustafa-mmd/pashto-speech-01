"""Score any Whisper model on FLEURS Pashto test. Usage: python baseline.py <model name or folder>"""
import sys
import jiwer, torch
from datasets import load_dataset          # needs: pip install "datasets<4"
from transformers import pipeline
from pashto_norm import normalize

ds = load_dataset("google/fleurs", "ps_af", split="test", trust_remote_code=True)
asr = pipeline("automatic-speech-recognition", model=sys.argv[1], device=0, torch_dtype=torch.float16)
refs, hyps = [], []
for row in ds:
    out = asr(dict(row["audio"]), generate_kwargs={"language": "pashto", "task": "transcribe"})
    refs.append(normalize(row["transcription"]))
    hyps.append(normalize(out["text"]))
print(f"WER {jiwer.wer(refs, hyps):.3f}  CER {jiwer.cer(refs, hyps):.3f}")
print("REF:", refs[0])
print("HYP:", hyps[0])
