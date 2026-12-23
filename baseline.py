"""Score any Whisper model on FLEURS Pashto test. Usage: python baseline.py <model name or folder>"""
import sys
import jiwer, torch
from datasets import load_dataset
from transformers import pipeline
from pashto_norm import LETTERS, VERSION, normalize


def pashto_script_rate(raw_texts):
    allowed = set(LETTERS)
    chars = [c for t in raw_texts for c in t if c.isalpha()]
    return sum(c in allowed for c in chars) / max(len(chars), 1)


ds = load_dataset("google/fleurs", "ps_af", split="test")
asr = pipeline(
    "automatic-speech-recognition",
    model=sys.argv[1],
    device=0,
    torch_dtype=torch.float16,
    chunk_length_s=30,
)
raw_hyps, refs, hyps = [], [], []
for row in ds:
    audio = {"array": row["audio"]["array"], "sampling_rate": row["audio"]["sampling_rate"]}
    out = asr(audio, generate_kwargs={"language": "pashto", "task": "transcribe"})
    raw_hyps.append(out["text"])
    refs.append(normalize(row["transcription"]))
    hyps.append(normalize(out["text"]))

print(
    f"norm v{VERSION} | WER {jiwer.wer(refs, hyps):.3f} | CER {jiwer.cer(refs, hyps):.3f} | "
    f"raw_ps_script {pashto_script_rate(raw_hyps):.3f}"
)
print("REF:", refs[0])
print("HYP:", hyps[0])