Command line reference
======================

This page lists the subcommands of ``ska-sdp-instrumental-calibration``, with the arguments
of each one: their types, default values and allowed values. It also lists the
:ref:`utility tools <cli-utility-tools>` installed with the pipeline. The usage lines and argument
lists are generated from the code. An option without a default is not set unless you give it.

For a first run, see the :doc:`Quickstart <../cli_usage>`.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Subcommand
     - Use
   * - :ref:`install-config <cli-install-config>`
     - Write the default config file
   * - :ref:`run <cli-run>`
     - Run the pipeline
   * - :ref:`experimental <cli-experimental>`
     - Run the stages in your own order
   * - :ref:`qa-metric <cli-qa-metric>`
     - Create the QA report of a finished run

Every subcommand accepts ``-h`` or ``--help``. To print the version of the pipeline, run
``ska-sdp-instrumental-calibration --version``.

The target pipelines, ``ska-sdp-instrumental-target-calibration`` and
``ska-sdp-instrumental-target-ionospheric``, have only ``install-config`` and ``run``. They
take the same arguments as below, except that their ``run`` does not have
``--export-intermediate-data``.

.. _cli-install-config:

install-config
--------------

The directory given with ``--config-install-path`` must already exist. To edit the file, see
:doc:`../how_to/stage_config`. For the format of ``--set``, see
:ref:`change-settings-command-line`.

.. argparse::
   :module: cli_parsers
   :func: calibrator_parser
   :prog: ska-sdp-instrumental-calibration
   :path: install-config

.. _cli-run:

run
---

To choose where the pipeline runs, see :doc:`../how_to/running_pipeline`.

Rules between the options:

- ``--dask-scheduler`` takes priority over ``--create-dask-cluster``: if both are given, no
  cluster is created.
- ``--workers-per-node`` and ``--threads-per-worker`` are ignored, with a warning, if the
  pipeline does not create a cluster. If one is not given, it is derived from the CPUs
  available on the node.
- ``--with-report`` has no effect without a dask cluster.
- ``--set`` takes priority over the file given with ``--config``. Repeat it to change more
  than one setting. For its format, see :ref:`change-settings-command-line`.
- ``--stages`` takes priority over the ``pipeline`` section of the config: only the listed
  stages run. For the names, see :doc:`stage_parameters`.
- With ``--sdm-path``, some outputs go to the SDM instead of ``--output``. See
  :doc:`../how_to/sdm_mode`.
- With ``--no-export-intermediate-data``, no QA report can be created for the run. See
  :ref:`turn-output-files-on-or-off`.

.. argparse::
   :module: cli_parsers
   :func: calibrator_parser
   :prog: ska-sdp-instrumental-calibration
   :path: run

.. _cli-experimental:

experimental
------------

Takes the same arguments as :ref:`run <cli-run>`, with the same rules:

.. code-block:: text

   ska-sdp-instrumental-calibration experimental [options] input_ms [input_ms ...]

The order of the stages is set in the config file, so it needs ``--config``. Without it, the
stages run in the default order. See :doc:`../how_to/experimental_pipeline`.

.. _cli-qa-metric:

qa-metric
---------

To create a report step by step, see :doc:`../how_to/create_qa_report`. For the contents of
the report, see :ref:`QA report <qa-report>`.

Rules between the options:

- ``--sdm-path`` takes priority over ``--output``.
- A station fails if its X or Y fit quality is below the threshold, for the phase or for the
  gain amplitude. Failed stations are highlighted in the report, with or without
  ``--fail-on-error``.
- With ``--fail-on-error``, the exit status is also non-zero if a section of a report cannot
  be built. The reports that can be created are still written.

.. argparse::
   :module: cli_parsers
   :func: calibrator_parser
   :prog: ska-sdp-instrumental-calibration
   :path: qa-metric

.. _cli-utility-tools:

Utility tools
-------------

Installing the package also installs these command line tools. Run any of them with
``--help`` to see its options.

.. list-table::
   :header-rows: 1
   :widths: 22 38 40

   * - Command
     - Source
     - Use
   * - ``oskar-to-ska-lsm``
     - ``src/inst_cli_tools/oskar_to_ska_lsm.py``
     - Convert an OSKAR sky model file to an SKA LSM CSV.
   * - ``gleam-to-ska-lsm``
     - ``src/inst_cli_tools/gleam_to_ska_lsm.py``
     - Convert the GLEAM-EGC catalogue to an SKA LSM CSV.
   * - ``ska-lsm-to-sourcedb``
     - ``src/inst_cli_tools/ska_lsm_to_sourcedb.py``
     - Convert an SKA LSM CSV to a sourcedb sky model, as read by DP3.
   * - ``clean-with-gains``
     - ``src/inst_cli_tools/clean-with-gains``
     - Apply a gain table (h5parm) to a measurement set with DP3, and image it with
       WSClean. Requires ``DP3`` and ``wsclean``.
