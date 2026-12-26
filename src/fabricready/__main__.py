"""Lets torchrun start the command line: `torchrun ... -m fabricready check`."""

from fabricready.cli import main

if __name__ == "__main__":
    main(prog_name="fabricready")
