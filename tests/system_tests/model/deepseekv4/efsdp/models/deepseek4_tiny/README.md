# Reduced DeepSeek-V4 config (scratch smoke)

Ships `config.json` only (8 layers, 6 experts, small hidden size, `moe_intermediate_size=1024` for MoonEP VMM alignment).

FSDPTurbo ST uses `TOKENIZER_PATH` (default: `examples/deepseekv4/tokenizer` in the repo). This directory only needs `config.json` for the reduced model.
