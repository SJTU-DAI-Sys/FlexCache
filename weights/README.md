# Pretrained 8-Dim Request Classifier Weights

For vLLM 0.34.0, serving uses the token IDs and text produced by the native renderer. The standalone feature extractor follows the updated DeepSeek-V4 tool placement rule and records `reconstructed_v4_tokenization_v2` in its provenance. Tool prompts with an existing system message can have different token counts from the historical training inputs. The released checkpoint retains its original weights and SHA256.


This directory contains the default online request classifier used by FlexCache to classify arriving OpenAI-compatible chat requests into `agent` (`1`) vs. ordinary `request` (`0`) prior to KV cache allocation.

## Model Summary

| Property | Value |
|---|---|
| Architecture | 3-layer MLP (`8 -> 32 -> 16 -> 1`, ReLU, 833 parameters) |
| Decision threshold | `0.5` |
| PyTorch checkpoint | `request_classifier.pt` (7.1 KB) |
| Portable JSON export | `request_classifier.json` (28 KB, includes standardization stats & weights) |
| SHA256 (`request_classifier.pt`) | `4bc89fcfb8be329ac450fd0261c15d2cdd161e3ded1e303112909f4e1020e72e` |

## Input Features (8-Dim)

All 8 features are extracted strictly from arrival-time request structure and tokenized length—no raw prompt text vocabulary is read by the MLP:

1. `has_tools`: Binary indicator for non-empty `tools` schema
2. `n_assistant_messages`: Count of `assistant` role messages in `messages`
3. `log_system_chars`: `log1p` of total `system` message character length
4. `log_message_count`: `log1p` of total message count
5. `log_content_chars`: `log1p` of total message content character length
6. `n_tool_messages`: Count of `tool` role messages in `messages`
7. `tokenized.input_ids`: Rendered prompt token count
8. `tokenized.input_text`: Rendered prompt character length

## Usage

The default serving configuration loads the bundled checkpoint. A custom configuration may specify a checkpoint path relative to its own location. The repository configuration in `configs/flexcache.json` uses the following setting.

```json
{
  "classifier_mode": "mlp",
  "classifier_checkpoint": "../weights/request_classifier.pt"
}
```
