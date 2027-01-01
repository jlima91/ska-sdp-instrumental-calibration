How to create the QA report
===========================

This guide shows how to create the QA report of a finished run: a web page to check the
bandpass solutions. Use it after a run, before you apply the solutions to other data.

The ``run`` subcommand solves for the gains. The ``qa-metric`` subcommand does not solve
anything or change the solutions: it reads the files that the run exported, and writes the
report next to them. You can create the report again, for example with other thresholds,
without repeating the run.

Related
-------

- :ref:`qa-metric <cli-qa-metric>`: all the options of the subcommand
- :ref:`QA report <qa-report>`: what each section of the report shows
- :doc:`verify_pipeline_outputs`: how to find the run folder, and check that the run
  finished
- :doc:`sdm_mode`
- :doc:`interpret_qa_diagnostics`

Prerequisites
-------------

- The installed version of the pipeline has the ``qa-metric`` subcommand. Versions up to
  2.1.0 do not have it.
- You have a finished run of ``ska-sdp-instrumental-calibration``. The target pipelines
  do not have a QA report.
- The run exported its intermediate files, which the report is built from. ``run`` and
  ``experimental`` do this by default. If the run used ``--no-export-intermediate-data``, no
  report can be created for it. See :ref:`turn-output-files-on-or-off`.

Steps
-----

#. Create the report. Replace ``<run>`` with the name of the run folder:

   .. code-block:: bash

      ska-sdp-instrumental-calibration qa-metric --output output/<run>

   For a run in SDM mode, give the SDM instead. The report is created for its latest INST
   run:

   .. code-block:: bash

      ska-sdp-instrumental-calibration qa-metric --sdm-path /path/to/sdm

   To change what counts as a failed station, or to make the command return an error, see
   the options of :ref:`qa-metric <cli-qa-metric>`.

#. Open ``qa-reports/<MS>/index.html`` in a web browser. There is one report for each
   measurement set, and ``<MS>`` is its name without ``.ms``. The ``qa-reports/`` folder is
   in the run folder, or in ``<sdm>/logs/NN-inst/`` for a run in SDM mode.

   The report has a metadata summary, flagging statistics, bandpass fit quality and cable
   delays, with links to pages of plots.

Verification
------------

The report opens, and lists the stations of your observation. In the bandpass plots, all
stations follow a similar curve, or you know why one doesn't. For what each section of the
report shows, see :ref:`QA report <qa-report>` in :doc:`../reference/pipeline_outputs`.

Troubleshooting
---------------

**The report is missing, or only shows an error**
   Check that ``--output`` is the run folder, not the ``output/`` folder that contains it,
   and that the run did not use ``--no-export-intermediate-data``. Also check that the
   ``export_gain_table`` stage ran. It writes ``run_metadata.json``, which the report needs.
