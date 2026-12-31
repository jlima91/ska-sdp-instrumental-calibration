How to create the QA report
===========================

This guide shows how to create the QA report of a finished run: a web page to check the
bandpass solutions. Use it after a run, before you apply the solutions to other data.

Related
-------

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
- The run exported its intermediate files, which is the default. See
  :ref:`turn-output-files-on-or-off`.

Steps
-----

#. Create the report. Replace ``<run>`` with the name of the run folder:

   .. code-block:: bash

      ska-sdp-instrumental-calibration qa-metric --output output/<run>

   For a run in SDM mode, give the SDM instead. The report is created for its latest INST
   run:

   .. code-block:: bash

      ska-sdp-instrumental-calibration qa-metric --sdm-path /path/to/sdm

   For the other options, such as the accepted fit quality, run ``qa-metric --help``.

#. Open ``qa-reports/<MS>/index.html`` in a web browser. It is in the run folder, or in
   ``<sdm>/logs/NN-inst/`` for a run in SDM mode.

Verification
------------

The report opens, and lists the stations of your observation. In the bandpass plots, all
stations follow a similar curve, or you know why one doesn't.

If you ran the :ref:`test.ms example <test-ms-example>`, compare your report with these
values:

.. list-table::
   :header-rows: 1
   :widths: 40 60
   :width: 100%
   :class: output-files

   * - Item
     - Expected for ``test.ms``
   * - Data
     - 18 stations, 100 channels (50-124 MHz)
   * - Amplitude
     - XX and YY are close to 1, with more scatter at low frequency
   * - Delay
     - Within about 3 nanoseconds for every station

Troubleshooting
---------------

**No report is created**
   Check that ``--output`` is the run folder, not the ``output/`` folder that contains it,
   and that the run did not use ``--no-export-intermediate-data``.
