# Source after CANN set_env.sh: prefer CANN 9.2+ site-packages so pypto 0.3.x wins over
# ascend-toolkit's older pypto (pypto_pro then fails with missing codegen).
# shellcheck shell=bash
_cann_py=""
for _cann_py in \
  "/home/pkg/cann920/cann-9.2.0/python/site-packages" \
  "${ASCEND_TOOLKIT_HOME:-}/python/site-packages" \
  "${ASCEND_HOME:-}/python/site-packages"; do
  if [[ -n "${_cann_py}" && -d "${_cann_py}/pypto" ]]; then
    case ":${PYTHONPATH:-}:" in
      *":${_cann_py}:"*) ;;
      *) export PYTHONPATH="${_cann_py}${PYTHONPATH:+:${PYTHONPATH}}" ;;
    esac
    break
  fi
done
unset _cann_py
