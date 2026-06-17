"""
GSM8K Competition Agent — DeepSeek-R1-Distill for math reasoning.
"""

import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


_NUMBER_RE = re.compile(r"-?\d+(?:[.,]\d+)*")


def _parse_answer(text):
    """Parse number after #### marker, with fallback to last number."""
    # Primary: find #### marker
    if "####" in text:
        tail = text.rsplit("####", 1)[-1].strip()
        matches = _NUMBER_RE.findall(tail)
        if matches:
            try:
                return float(matches[0].replace(",", ""))
            except ValueError:
                pass

    # Fallback: extract the last number from the entire response
    matches = _NUMBER_RE.findall(text)
    if matches:
        try:
            return float(matches[-1].replace(",", ""))
        except ValueError:
            pass

    return float("nan")


MODEL_NAME = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"

SYSTEM_PROMPT = """You are a math problem solver. Solve each problem step by step, showing your work clearly.

After your solution, you MUST write your final numeric answer on a new line in this exact format:
#### <number>

Examples:

Problem: Sarah has 5 apples. She buys 3 more and then gives 2 away. How many apples does she have?
Solution: Sarah starts with 5 apples. She buys 3 more: 5 + 3 = 8. She gives 2 away: 8 - 2 = 6.
#### 6

Problem: A store has 4 shelves with 8 books each. They sell 10 books. How many books remain?
Solution: Total books: 4 × 8 = 32. After selling 10: 32 - 10 = 22.
#### 22

Now solve the following problem. Think step by step and end with #### followed by the numeric answer."""


class Agent:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME, clean_up_tokenization_spaces=False
        )
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        self.model.eval()

        # CUDA warm-up
        if torch.cuda.is_available():
            dummy = self.tokenizer("warm-up", return_tensors="pt").to(self.model.device)
            with torch.no_grad():
                self.model.generate(
                    **dummy, max_new_tokens=1,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            torch.cuda.synchronize()

    def answer(self, questions: list[str]) -> tuple[list[float], list[str]]:
        prompts = []
        for q in questions:
            messages = [
                {"role": "user", "content": SYSTEM_PROMPT + "\n\n" + q},
            ]
            prompts.append(self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            ))

        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(self.model.device)

        prompt_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=768,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        floats = []
        traces = []
        for i in range(output_ids.shape[0]):
            generated_ids = output_ids[i, prompt_len:]
            reply = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            traces.append(reply)
            floats.append(_parse_answer(reply))

        return floats, traces
