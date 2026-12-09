#!/bin/bash
source /data1/xm/tuner_launch_scripts/env_195.sh >/dev/null 2>&1
python3 -c "import acl; print('ACL_AT:', acl.__file__)"
echo "LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
echo "PYTHONPATH=$PYTHONPATH"
echo "ASCEND_HOME_PATH=$ASCEND_HOME_PATH"
echo "PATH=$PATH" | tr ':' '\n' | grep -i -E "ascend|cann" | head -5
