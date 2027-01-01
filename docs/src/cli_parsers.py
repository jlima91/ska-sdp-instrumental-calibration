"""
Argument parsers of the pipeline commands, for the ``argparse`` directive
of sphinx-argparse in ``reference/cli_reference.rst``.
"""

import argparse
import sys
from unittest import mock

from ska_sdp_piper.piper.command.cli_command_parser import CLICommandParser

from ska_sdp_instrumental_calibration.instrumental_calibration import (
    ska_sdp_instrumental_calibration,
)


def _describe_type(action: argparse.Action) -> str:
    """Describe the type of an argument, which sphinx-argparse leaves out."""
    if action.nargs == 0:
        return "flag"
    # argparse keeps the values as strings if no type is given
    name = (action.type or str).__name__
    if action.nargs == "+":
        return f"{name}, one or more"
    if isinstance(action.nargs, int):
        return f"{action.nargs} values, {name}"
    return name


def calibrator_parser() -> argparse.ArgumentParser:
    """
    Build the parser of ``ska-sdp-instrumental-calibration``.

    The pipeline only builds its parser when it is called as a command, so
    it is built here in the same way, from the registered subcommands.
    """
    pipeline = ska_sdp_instrumental_calibration
    # argparse takes the command name in the usage lines from sys.argv
    with mock.patch.object(sys, "argv", ["ska-sdp-instrumental-calibration"]):
        command_parser = CLICommandParser(version=pipeline.version)
        for sub_command in pipeline.sub_command_registry.values():
            command_parser.create_sub_parser(**sub_command)

    # The parser is a private attribute, with no public way to get it
    parser = next(
        value
        for value in vars(command_parser).values()
        if isinstance(value, argparse.ArgumentParser)
    )

    for group in parser._actions:
        if isinstance(group, argparse._SubParsersAction):
            for sub_parser in group.choices.values():
                for action in sub_parser._actions:
                    if action.dest != "help":
                        action.help += f"\n\nType: {_describe_type(action)}"
    return parser
