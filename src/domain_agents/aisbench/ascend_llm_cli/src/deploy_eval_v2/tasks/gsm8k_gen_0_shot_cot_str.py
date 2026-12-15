from ._shared import DATASETS_MODULE

GSM8K_PROMPT = "Question: {question}\nLet's think step by step\nAnswer:"

TASK = dict(
    layout='split_jsonl',
    split_files=dict(train='train.jsonl', test='test.jsonl'),
    evaluated_split='test',
    dataset_class='GSM8KDataset',
    evaluator='Gsm8kEvaluator',
    imports=((DATASETS_MODULE, ('GSM8KDataset', 'gsm8k_postprocess',
                                'gsm8k_dataset_postprocess', 'Gsm8kEvaluator')),),
    dataset_abbr='gsm8k',
    dataset_name='gsm8k',
    label='GSM8K',
    reader_columns=('question',),
    output_column='answer',
    prompt=GSM8K_PROMPT,
    pred_role='BOT',
    pred_postprocessor='dict(type=gsm8k_postprocess)',
    dataset_postprocessor='dict(type=gsm8k_dataset_postprocess)',
)

__all__ = ('GSM8K_PROMPT', 'TASK')
