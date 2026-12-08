# LPC reference files

The `vllm/` subtree contains the source modules and predictor checkpoint used by the FlexCache LPC adapter. The [upstream repository](https://github.com/yangdsh/LPC/tree/3e750fa07e76344f9d6614a1cd01e2107f746e93) records the original experiment. Its [vLLM subtree license](vllm/LICENSE) accompanies the extracted files.

FlexCache modified `vllm/vllm/core/learn_conversation.py` to load the default E5 encoder from `LPC_EMBEDDING_PATH` when supplied and to omit machine paths from successful checkpoint-load messages. The adapter verifies the bundled file against its own SHA-256 pin and accepts the original file at the cited revision when supplied via `LPC_AUTHOR_SOURCE`.

Use the [baseline setup instructions](../../../README.md#lpc) to run the adapter. Cite Dongsheng Yang, Austin Li, Kai Li and Wyatt Lloyd, [*Learned Prefix Caching for Efficient LLM Inference*](https://proceedings.neurips.cc/paper_files/paper/2025/hash/414f642a1ea9350006669774cba9bcd4-Abstract-Conference.html), NeurIPS 2025.
