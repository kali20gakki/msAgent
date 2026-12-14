# AISBench 参数与本项目覆盖规则

按[评测场景与模型参考](bench/guide.md)选择输入输出长度。向导使用以下约束。

1. accuracy_max_out_len默认8192且不得低于8192；已登记模型需更长输出时提高，禁止以小服务上下文反向压低精度预算。当前Tuner上限32768，超出则报告不支持，不把原生case值硬塞YAML。
2. 用相同 tokenizer 和完整 GPQA 对话模板测量 198 题的最大提示词长度 P，或提供有来源的保守上界。每个模型实例的上下文至少为 `max(accuracy_max_out_len + max(P, 1024) + 1024, input_len + output_len + 1024)`。缺少依据或超过已核实的模型容量时保留草稿并说明缺口。
3. formal_requests/num_prompts最低15C，warmups通常C。历史GLM640/64、QwenPD352/32只记录旧结果；新生成分别至少960、480，不复用旧稳态秒数。
4. 通用C=clamp(2×max_num_seqs,4,16)，long-CoT C=clamp(max_num_seqs,2,8)只是无专项经验时的起点；有用户并发或匹配模型实测配方时优先使用。不得用这个通用上限16覆盖已验证64并发配方。C>max_num_seqs说明排队；C×input>batched_tokens不直接判错，因为chunked prefill会调度。
5. perf形状来自用户或bench场景；accuracy输出预算独立。不能因perf.output_len=1000就把GPQA输出也设1000。
6. guide原生generation_kwargs、timeout_seconds等未被所有Tuner角色支持；当前生成器不输出这类未经支持的YAML键。正式198题不能用smoke子集代替。

示例历史截断率仅说明输出预算重要，并不保证8192适合所有模型或消除截断。官网和经验Skill仍需按目标模型核验。
