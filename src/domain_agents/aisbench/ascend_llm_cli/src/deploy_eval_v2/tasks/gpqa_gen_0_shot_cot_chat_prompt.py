from ._shared import DATASETS_MODULE

GPQA_COT_CHAT_PROMPT = """
Answer the following multiple choice question. The last line of your response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.

{question}

A) {A}
B) {B}
C) {C}
D) {D}
""".strip()

TASK = dict(
    layout='single_csv',
    file='gpqa_diamond.csv',
    dataset_class='GPQADataset',
    evaluator='GPQAEvaluator',
    imports=((DATASETS_MODULE, ('GPQADataset', 'GPQA_Simple_Eval_postprocess',
                                'GPQAEvaluator')),),
    dataset_abbr='gpqa_diamond_0_shot_cot_chat_prompt',
    dataset_name='gpqa_diamond',
    label='GPQA-Diamond',
    reader_columns=('question', 'A', 'B', 'C', 'D'),
    output_column='answer',
    prompt=GPQA_COT_CHAT_PROMPT,
    prompt_template=dict(round=[dict(role='HUMAN', prompt=GPQA_COT_CHAT_PROMPT)]),
    pred_postprocessor='dict(type=GPQA_Simple_Eval_postprocess)',
    default_generation_kwargs={'temperature': 1.0, 'top_p': 0.95, 'ignore_eos': False},
    model_pred_postprocessor='dict(type=extract_non_reasoning_content)',
    model_imports=(('ais_bench.benchmark.utils.postprocess.model_postprocessors',
                    ('extract_non_reasoning_content',)),),
    retry=2,
)

__all__ = ('GPQA_COT_CHAT_PROMPT', 'TASK')
