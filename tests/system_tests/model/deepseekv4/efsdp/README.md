# DeepSeek-V4 MoonEP eFSDP

One training system test. It does not use MindSpeed-LLM.

`run_efsdp_ckpt.sh` trains tiny DeepSeek-V4 with MoonEP, `ep=2`, `efsdp=1`, `edp=4`. Step 1 checks that `gate_up_proj.grad` is non-zero. The run then saves a DCP checkpoint at step 3, resumes, and compares steps 3–6 loss and `grad_norm` with the continuous baseline.

The stacked-expert `efsdp>1` numerical check lives in `tests/system_tests/model/moonep/test_moonep.py` and is launched by `run_test_moonep.sh` (`MOONEP_EFSDP>1`, or the default second phase).

```bash
export FSDP_TURBO_ROOT=/path/to/FSDPTurbo
export MOONEP_ROOT=/path/to/MoonEP
export CANN_SET_ENV=/path/to/cann/set_env.sh
bash tests/system_tests/model/deepseekv4/efsdp/run_efsdp_ckpt.sh
```

eFSDP=1 expert parameters alias the MoonEP VMM home. An efsdp=1 `MoonEPRuntime` keeps that storage across `to_empty`.
