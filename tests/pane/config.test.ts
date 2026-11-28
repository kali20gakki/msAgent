import { describe, expect, test } from 'claude-code/testing'

import { modelOfConfig } from '../../hooks/config'

describe('the model an e2e config serves', () => {
  test('the name it says it serves', () => {
    expect(modelOfConfig('model_path: /models/Qwen3-0.6B\nserved_model_name: Qwen3-0.6B\nport: 8007\n')).toBe(
      'Qwen3-0.6B',
    )
  })

  test('a quoted name is the name, without the quotes', () => {
    expect(modelOfConfig('served_model_name: "Qwen3-30B-A3B"\n')).toBe('Qwen3-30B-A3B')
    expect(modelOfConfig("served_model_name: 'Qwen3-30B-A3B'\n")).toBe('Qwen3-30B-A3B')
  })

  test('a trailing comment is no part of the name', () => {
    expect(modelOfConfig('served_model_name: Qwen3-0.6B  # 服务名\n')).toBe('Qwen3-0.6B')
  })

  test('with no served name, the last part of the weights directory is the name', () => {
    expect(modelOfConfig('model_path: /models/Qwen3-0.6B/\nport: 8007\n')).toBe('Qwen3-0.6B')
  })

  test('a key indented under a section is that section\'s, not the run\'s name', () => {
    expect(modelOfConfig('aisbench:\n  model_path: /workspace/some/Other-Model\n  port: 8007\n')).toBe('')
  })

  test('a config that names no model answers nothing', () => {
    expect(modelOfConfig('port: 8007\nnpu_devices: "6,7"\n')).toBe('')
    expect(modelOfConfig('')).toBe('')
    expect(modelOfConfig('   \n# 只有注释\n')).toBe('')
  })
})
