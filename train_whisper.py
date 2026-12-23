"""Resumable Whisper Pashto fine-tune. Run: accelerate launch --multi_gpu --num_processes 2 train_whisper.py"""
import json, os, random, time
import librosa, numpy as np, torch, jiwer
from accelerate import PartialState
from huggingface_hub import HfApi, snapshot_download
from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments, TrainerCallback,
                          WhisperForConditionalGeneration, WhisperProcessor, set_seed)
from pashto_norm import normalize

BASE = "openai/whisper-large-v3-turbo"
HUB_ID = os.environ["HUB_ID"]                 # e.g. yourname/whisper-turbo-pashto
OUT, SR = "/kaggle/tmp/run", 16000
BUDGET_H = float(os.getenv("BUDGET_H", "10.5"))   # stop cleanly before the 12 h cap
set_seed(13)

processor = WhisperProcessor.from_pretrained(BASE, language="pashto", task="transcribe")
model = WhisperForConditionalGeneration.from_pretrained(BASE)
model.generation_config.language = "pashto"
model.generation_config.task = "transcribe"
model.generation_config.forced_decoder_ids = None
model.config.use_cache = False
# SpecAugment
model.config.apply_spec_augment = True
model.config.mask_time_prob, model.config.mask_time_length = 0.05, 10
model.config.mask_feature_prob, model.config.mask_feature_length = 0.05, 10


class ManifestSet(torch.utils.data.Dataset):
    def __init__(self, path, augment=False):
        with open(path, encoding="utf-8") as f:
            items = [json.loads(l) for l in f]
        # decoder limit is 448 tokens, and Pashto tokenizes inefficiently
        self.items = [x for x in items if len(processor.tokenizer(x["text"]).input_ids) <= 440]
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        item = self.items[i]
        silence = np.zeros(int(0.2 * SR), dtype=np.float32)
        parts = []
        for p in item["audio"]:
            if parts:
                parts.append(silence)
            parts.append(librosa.load(p, sr=SR)[0])
        wav = np.concatenate(parts)
        if self.augment:
            if random.random() < 0.3:          # speed perturbation
                wav = librosa.resample(wav, orig_sr=SR, target_sr=int(SR / random.choice([0.9, 1.1])))
                wav = wav[: 30 * SR]
            if random.random() < 0.4:          # noise at 10-30 dB SNR
                rms = np.sqrt(np.mean(wav ** 2) + 1e-9)
                noise_rms = rms / 10 ** (random.uniform(10, 30) / 20)
                wav = wav + np.random.randn(len(wav)).astype(np.float32) * noise_rms
            wav = np.clip(wav * random.uniform(0.6, 1.3), -1, 1)
        return {"wav": wav, "text": item["text"]}


def collate(batch):
    feats = processor.feature_extractor([b["wav"] for b in batch], sampling_rate=SR,
                                        return_tensors="pt").input_features
    enc = processor.tokenizer([b["text"] for b in batch], padding=True, return_tensors="pt")
    labels = enc.input_ids.masked_fill(enc.attention_mask.ne(1), -100)
    if (labels[:, 0] == model.config.decoder_start_token_id).all():
        labels = labels[:, 1:]
    return {"input_features": feats, "labels": labels}


def metrics(pred):
    ids = pred.predictions[0] if isinstance(pred.predictions, tuple) else pred.predictions
    ids = np.where(ids != -100, ids, processor.tokenizer.pad_token_id)
    labels = pred.label_ids.copy()
    labels[labels == -100] = processor.tokenizer.pad_token_id
    hyp = [normalize(s) for s in processor.batch_decode(ids, skip_special_tokens=True)]
    ref = [normalize(s) for s in processor.batch_decode(labels, skip_special_tokens=True)]
    return {"wer": jiwer.wer(ref, hyp), "cer": jiwer.cer(ref, hyp)}


class SessionGuard(TrainerCallback):
    """Time budget + keep the best model in the repo under best/."""
    def __init__(self):
        self.t0, self.best = time.time(), float("inf")

    def on_train_begin(self, args, state, control, **kw):
        if state.best_metric is not None:
            self.best = state.best_metric

    def on_step_end(self, args, state, control, **kw):
        if state.global_step % 50:
            return
        flag = torch.tensor([float(time.time() - self.t0 > BUDGET_H * 3600)], device=args.device)
        if torch.distributed.is_initialized():   # all GPUs must agree or DDP hangs
            torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
        if flag.item():
            control.should_save = control.should_training_stop = True

    def on_evaluate(self, args, state, control, metrics, model=None, **kw):
        wer = metrics.get("eval_wer", float("inf"))
        if wer < self.best:
            self.best = state.best_metric = wer   # stored in trainer_state.json
            if state.is_world_process_zero:
                path = os.path.join(OUT, "best")
                m = getattr(model, "module", model)
                m.save_pretrained(path)
                processor.save_pretrained(path)
                HfApi().upload_folder(repo_id=HUB_ID, folder_path=path, path_in_repo="best")


args = Seq2SeqTrainingArguments(
    output_dir=OUT,
    per_device_train_batch_size=8, per_device_eval_batch_size=8,
    learning_rate=1e-5, lr_scheduler_type="cosine", warmup_steps=300, weight_decay=0.01,
    num_train_epochs=4, fp16=True,
    gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
    eval_strategy="steps", eval_steps=250, save_steps=250, save_total_limit=2,
    predict_with_generate=True, generation_max_length=440,
    dataloader_num_workers=2, remove_unused_columns=False, label_names=["labels"],
    logging_steps=25, report_to="none",
    push_to_hub=True, hub_model_id=HUB_ID, hub_private_repo=True,
    hub_strategy="checkpoint",                    # pushes last-checkpoint/ incl. optimizer
)

with PartialState().main_process_first():
    HfApi().create_repo(HUB_ID, private=True, exist_ok=True)
    snapshot_download(HUB_ID, local_dir=OUT, allow_patterns=["last-checkpoint/*"])
ckpt = os.path.join(OUT, "last-checkpoint")
resume = ckpt if os.path.exists(os.path.join(ckpt, "trainer_state.json")) else None

trainer = Seq2SeqTrainer(
    model=model, args=args,
    train_dataset=ManifestSet("train.jsonl", augment=True),
    eval_dataset=ManifestSet("dev.jsonl"),
    data_collator=collate, compute_metrics=metrics,
    processing_class=processor.feature_extractor,
    callbacks=[SessionGuard()],
)
trainer.train(resume_from_checkpoint=resume)