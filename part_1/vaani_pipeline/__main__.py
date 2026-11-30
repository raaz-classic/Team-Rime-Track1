import traceback

from .cli import exit_now, main

try:
    code = main()
except SystemExit as e:  # argparse: --help, bad arguments
    code = e.code if isinstance(e.code, int) else (0 if e.code is None else 2)
except BaseException:
    traceback.print_exc()
    code = 1

exit_now(code)
