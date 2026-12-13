"""Gemma 4 completion-only supervision and transcription evaluation."""
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from transformers import Trainer

from training_common import load_catalog_waveform


IGNORE_INDEX = -100


class GemmaAudioCollator:
    def __init__(self, processor, prompt):
        self.processor = processor
        self.messages = [{
            "role": "user",
            "content": [{"type": "audio"}, {"type": "text", "text": prompt}],
        }]
        self.prompt_text = processor.apply_chat_template(
            self.messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        self.turn_end_id = processor.tokenizer.convert_tokens_to_ids("<turn|>")
        if self.prompt_text.count(processor.audio_token) != 1:
            raise ValueError("Expected a single audio placeholder in the Gemma 4 prompt")
        if self.turn_end_id not in processor.tokenizer.all_special_ids:
            raise ValueError("The Gemma 4 tokenizer is missing its end-of-turn token")

    def prepare_rows(self, rows, max_new_tokens):
        """Render and check completion boundaries without opening the audio."""
        tokenizer = self.processor.tokenizer
        prompt_ids = tokenizer(self.prompt_text, add_special_tokens=False).input_ids
        special_ids = set(tokenizer.all_special_ids)
        accepted, rejected = [], []
        for offset in range(0, len(rows), 512):
            chunk = rows[offset:offset + 512]
            conversations = [
                [*self.messages, {
                    "role": "assistant",
                    "content": [{"type": "text", "text": row["text"].strip()}],
                }]
                for row in chunk
            ]
            rendered = self.processor.apply_chat_template(
                conversations, tokenize=False, add_generation_prompt=False, enable_thinking=False,
            )
            texts = [text.rstrip() for text in rendered]
            sequences = tokenizer(texts, add_special_tokens=False).input_ids
            for row, text, ids in zip(chunk, texts, sequences):
                if not text.startswith(self.prompt_text) or ids[:len(prompt_ids)] != prompt_ids:
                    raise ValueError(f"Gemma prompt/target boundary changed for {row['sample_id']}")
                target_ids = ids[len(prompt_ids):]
                if (len(target_ids) < 2 or target_ids[-1] != self.turn_end_id
                        or special_ids.intersection(target_ids[:-1])):
                    reason = "invalid_completion"
                elif len(target_ids) > max_new_tokens:
                    reason = "completion_too_long"
                else:
                    accepted.append({**row, "model_text": text, "target_ids": target_ids})
                    continue
                rejected.append({
                    "sample_id": row["sample_id"], "source": row["source"],
                    "target_tokens": len(target_ids), "reason": reason,
                })
        if not accepted:
            raise ValueError("No reference transcripts fit the Gemma 4 completion settings")
        return accepted, rejected

    def __call__(self, examples):
        supervised = "target_ids" in examples[0]
        batch = self.processor(
            text=[example["model_text"] for example in examples] if supervised
            else [self.prompt_text] * len(examples),
            audio=[example["audio"] for example in examples],
            sampling_rate=16000,
            padding=True,
            padding_side="left",
            add_special_tokens=False,
            return_tensors="pt",
        )
        has_audio = batch["input_ids"].eq(self.processor.audio_token_id).any(dim=1)
        if not has_audio.all():
            missing = [example["sample_id"] for example, valid in zip(examples, has_audio) if not valid]
            raise ValueError(f"No audio tokens produced for {missing}")
        if supervised:
            labels = torch.full_like(batch["input_ids"], IGNORE_INDEX)
            for index, example in enumerate(examples):
                target = labels.new_tensor(example["target_ids"])
                input_tail = batch["input_ids"][index, -target.numel():]
                if not torch.equal(input_tail, target):
                    raise ValueError(f"Audio processing changed the target for {example['sample_id']}")
                labels[index, -target.numel():] = target
            batch["labels"] = labels
        return batch


class GemmaAudioDataset(Dataset):
    def __init__(self, rows, catalog_root, *, include_labels=True):
        self.rows = rows
        self.catalog_root = Path(catalog_root)
        self.include_labels = include_labels

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        example = {
            "sample_id": row["sample_id"],
            "audio": load_catalog_waveform(row, self.catalog_root),
        }
        if self.include_labels:
            example.update(model_text=row["model_text"], target_ids=row["target_ids"])
        return example


def generation_inputs(batch, pad_id):
    """Remove reference tokens and left-pad the remaining prompt for generation."""
    inputs = dict(batch)
    labels = inputs.pop("labels", None)
    if labels is None:
        return inputs, None

    prompt_mask = inputs["attention_mask"].bool() & labels.eq(IGNORE_INDEX)
    for name, padding_value in (("input_ids", pad_id), ("attention_mask", 0), ("mm_token_type_ids", 0)):
        if name in inputs:
            inputs[name] = pad_sequence(
                [row[mask] for row, mask in zip(inputs[name], prompt_mask)],
                batch_first=True, padding_value=padding_value, padding_side="left",
            )
    targets = pad_sequence(
        [row[row.ne(IGNORE_INDEX)] for row in labels],
        batch_first=True, padding_value=IGNORE_INDEX,
    )
    return inputs, targets


class GemmaAudioTrainer(Trainer):
    """Score greedy, prompt-only transcriptions while retaining supervised eval loss."""
    def __init__(self, *args, generation_kwargs, **kwargs):
        super().__init__(*args, **kwargs)
        self.generation_kwargs = generation_kwargs

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"]
        # Left padding and completion-only labels put every target in the suffix.
        # Retain the preceding position so the first target still gets a logit.
        keep = int(labels.ne(IGNORE_INDEX).sum(dim=1).max().item()) + 1
        loss_inputs = {**inputs, "labels": labels[:, -keep:], "logits_to_keep": keep}
        return super().compute_loss(model, loss_inputs, return_outputs, num_items_in_batch)

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        loss = None
        if "labels" in inputs:
            loss, _, _ = super().prediction_step(model, inputs, True, ignore_keys)
        if prediction_loss_only:
            return loss, None, None

        inputs = self._prepare_inputs(inputs)
        inputs, targets = generation_inputs(inputs, self.generation_kwargs["pad_token_id"])
        prompt_width = inputs["input_ids"].shape[1]
        with torch.no_grad(), self.accelerator.autocast():
            generator = self.accelerator.unwrap_model(model)
            sequences = generator.generate(**inputs, **self.generation_kwargs)
        return loss, sequences[:, prompt_width:].contiguous(), targets
