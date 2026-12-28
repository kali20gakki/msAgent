from ._shared import DATASETS_MODULE, POSTPROCESS_MODULE

GPQA_PROMPT = ('What is the correct answer to this question: {question}\nChoices:\n'
               '(A){A}\n(B){B}\n(C){C}\n(D){D}\n'
               'Format your response as follows: "The correct answer is (insert answer here)"')

TASK = dict(
    layout='single_csv',
    file='gpqa_diamond.csv',
    dataset_class='GPQADataset',
    evaluator='GPQAEvaluator',
    imports=((DATASETS_MODULE, ('GPQADataset', 'GPQAEvaluator')),
             (POSTPROCESS_MODULE, ('first_option_postprocess',))),
    dataset_abbr='gpqa_diamond_0_shot_str',
    dataset_name='gpqa_diamond',
    label='GPQA-Diamond',
    reader_columns=('question', 'A', 'B', 'C', 'D'),
    output_column='answer',
    prompt=GPQA_PROMPT,
    pred_postprocessor="dict(type=first_option_postprocess, options='ABCD')",
)

__all__ = ('GPQA_PROMPT', 'TASK')
