r"""
Runs an existing report script (unchanged) on a Preliminary Algorithm Study
checkpoint, with the study settings applied (THESIS_alg_study_env).

  python -u THESIS_alg_study_replay.py <script.py> <args...>

The settings are applied at import (top level), so the script's spawned
worker processes -- which import this file as their main module -- get them
too. Scripts that the report script launches itself (python -u x.py ...) are
routed through this wrapper as well; export_side_surface_stl.py is skipped
(no STL files in this study).
"""
import os
import sys
import subprocess
import importlib

import THESIS_alg_study_env as env
env.apply()

SKIP = {'export_side_surface_stl.py'}
_Popen = subprocess.Popen


class _StudyPopen(_Popen):
    def __init__(self, args, *a, **k):
        if (isinstance(args, (list, tuple)) and len(args) >= 3 and args[0] == sys.executable
                and args[1] == '-u' and str(args[2]).endswith('.py')
                and os.path.basename(str(args[2])) != os.path.basename(__file__)):
            script = os.path.basename(str(args[2]))
            if script in SKIP:
                args = [sys.executable, '-u', '-c', f'print("{script}: skipped (no STL in this study)")']
            else:
                args = [sys.executable, '-u', os.path.abspath(__file__)] + list(args[2:])
        super().__init__(args, *a, **k)


subprocess.Popen = _StudyPopen


def main():
    script = sys.argv[1]
    sys.argv = [script] + sys.argv[2:]
    mod = importlib.import_module(os.path.splitext(os.path.basename(script))[0])
    mod.main()


if __name__ == "__main__":
    main()
