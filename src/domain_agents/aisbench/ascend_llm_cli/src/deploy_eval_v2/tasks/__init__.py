from .gpqa_gen_0_shot_cot_chat_prompt import TASK as GPQA_COT_CHAT_TASK
from .gpqa_gen_0_shot_str import TASK as GPQA_STR_TASK
from .gsm8k_gen_0_shot_cot_str import TASK as GSM8K_TASK

SUPPORTED_TASKS = {
    'gpqa_gen_0_shot_str': GPQA_STR_TASK,
    'gpqa_gen_0_shot_cot_chat_prompt': GPQA_COT_CHAT_TASK,
    'gsm8k_gen_0_shot_cot_str': GSM8K_TASK,
}

__all__ = ('SUPPORTED_TASKS',)
